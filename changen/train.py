import argparse
import gc
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from changen.datasets import load_ground_truth_captions
from changen.metrics import compute_caption_metrics
from changen.models.trihead_vlm import (
    Qwen3VLTriHeadV10Player1,
    apply_random_d4_2d_np,
    extract_fp_component_bank,
    perturb_student_cd_mask_1hw,
)
from changen.paths import resolve_default_path
from changen.precompute import (
    _select_stratified_verification_indices,
    build_or_load_v10_distill_targets,
    build_or_load_v10_split_cache,
    compute_cd_active_flags,
    compute_cd_map_density,
    compute_empirical_tertiles,
    get_biscale_clip_tensor,
    is_no_change_utterance,
    make_v10_distill_arch_tag,
)
from changen.reward import PureContrastiveScorer
from changen.visualization import create_v10_white_eval_strip


def _compute_param_grad_norm(params: List[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float(torch.sum(g * g).item())
    return math.sqrt(sq)


def _configure_wandb_axes() -> None:
    if wandb is None or not hasattr(wandb, "define_metric"):
        return
    wandb.define_metric("opt_step")
    wandb.define_metric("epoch")
    wandb.define_metric("train_step/*", step_metric="opt_step")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("val*", step_metric="epoch")
    wandb.define_metric("1_CD/*", step_metric="epoch")
    wandb.define_metric("4_NLP/*", step_metric="epoch")


def _compute_distinct_2(captions: List[str]) -> float:
    bigrams = [tuple(c.split()[i : i + 2]) for c in captions for i in range(max(0, len(c.split()) - 1))]
    return (len(set(bigrams)) / float(len(bigrams))) if bigrams else 0.0


def _extract_cd_metrics_from_cache(val_cache: Dict[str, Any]) -> Dict[str, float]:
    raw = {k: float(v) for k, v in val_cache.get("cd_3cls_metrics", {}).items()}
    iou_c = raw.get("IoU_change", 100.0)
    f1_c = raw.get("F1_change", 100.0)
    miou_b = raw.get("mIoU_bin", 100.0)
    raw.setdefault("IoU_change", iou_c)
    raw.setdefault("F1", f1_c)
    raw.setdefault("mIoU", miou_b)
    return raw


class V10DistillSFTDataset(Dataset):
    """
    Dataset SFT Option C (*Privileged Binary-GT Teacher / Denoising Imperfect-CD Student + 6 % Certified No-Change*) :
    - Paires positives (`M_GT != 0`, ~94 %) : cible `C*(M_GT)` et entrée `M_CD` prédite avec perturbations structurelles
      légères (`p = 0.15` : coupe sur allongé, omission 1 CC secondaire, liseré `k=3`, 1 vraie CC FP `[80..1800] px`).
    - Paires `no-change` certifiées (`M_GT == 0` et `max P_CD < 0.25`, ~6 %, `0` passe Teacher) : cible `"there is no change ."`
      associée à un masque FP non-vide emprunté SANS REMISE par époque dans les tertiles `low U mid` de `M_CD`.
    """

    def __init__(
        self,
        split_dir: str,
        split_cache: Dict[str, Any],
        distill_payload: Dict[str, Any],
        binary_routing: str = "cd",
        indices_subset: Optional[List[int]] = None,
        perturb_mask: bool = False,
        perturb_prob: float = 0.15,
        no_change_ratio: float = 0.0,
        seed: int = 42,
    ):
        self.dir_a = os.path.join(split_dir, "A")
        self.dir_b = os.path.join(split_dir, "B")
        self.fnames: List[str] = split_cache["fnames"]
        N = len(self.fnames)
        use_gt_m = str(binary_routing).lower().strip() == "gt"
        if not use_gt_m and not bool(split_cache.get("has_pred_cd", False)):
            raise RuntimeError(
                "[ERREUR FATALE V10 SFT] `has_pred_cd=False` dans `split_cache` alors que `binary_routing != 'gt'` "
                "(aucun fallback vers `gt_mask_u8` n'est autorisé pour le Student)."
            )
        self.cd_prob_u8: torch.Tensor = (
            split_cache["gt_mask_u8"] if use_gt_m else split_cache["cd_prob_u8"]
        )                                                                               # [N, 1, 256, 256]
        self.captions: List[str] = distill_payload["distilled_captions"]
        weights: torch.Tensor = distill_payload["distilled_weights"].float()
        self.perturb_mask = bool(perturb_mask) and (not use_gt_m)
        self.perturb_prob = float(perturb_prob)
        self.seed = int(seed)
        self._cur_epoch: int = 0
        self.fp_patches_u8: List[np.ndarray] = (
            extract_fp_component_bank(self.cd_prob_u8, seed=self.seed) if self.perturb_mask else []
        )

        self.nc_indices: List[int] = []
        self.low_donors: List[int] = []
        self.nc_donor_map: Dict[int, Tuple[int, int]] = {}

        pos_indices = (
            sorted(int(i) for i in indices_subset)
            if indices_subset is not None
            else [i for i in range(N) if float(weights[i].item()) > 0.0]
        )
        nc_ratio = float(np.clip(no_change_ratio, 0.0, 0.40))
        if (not use_gt_m) and nc_ratio > 0.0 and pos_indices:
            gt_flags: List[bool] = split_cache["gt_has_change"].tolist()
            max_p_u8: List[int] = self.cd_prob_u8.view(N, -1).max(dim=1).values.tolist()
            cert_nc_pool = [i for i in range(N) if (not gt_flags[i]) and (int(max_p_u8[i]) < 64)]

            pred_dens = compute_cd_map_density(self.cd_prob_u8)
            pred_act = [i for i, d in enumerate(pred_dens) if d > 0.0]
            q1_d, _ = compute_empirical_tertiles(pred_dens, pred_act)
            self.low_donors = [i for i in pred_act if pred_dens[i] <= q1_d + 1e-9]

            n_nc_target = int(round((nc_ratio / max(1.0 - nc_ratio, 1e-6)) * len(pos_indices)))
            n_nc = min(n_nc_target, len(cert_nc_pool), len(self.low_donors))
            if n_nc > 0:
                rng_init = np.random.default_rng(self.seed)
                chosen_nc = rng_init.choice(cert_nc_pool, size=n_nc, replace=False)
                self.nc_indices = sorted(int(i) for i in chosen_nc.tolist())
                self.set_epoch(0)
        self.indices = sorted(pos_indices + self.nc_indices)

        if not self.indices:
            raise RuntimeError("[ERREUR FATALE V10 SFT] Aucune paire active distillée dans `V10DistillSFTDataset`.")

    def set_epoch(self, epoch: int) -> None:
        """Ré-échantillonne SANS REMISE un masque FP distinct (`LOW` <= q_1) pour chaque paire `no-change` à l'époque `epoch`."""
        self._cur_epoch = int(epoch)
        if not self.nc_indices or not self.low_donors:
            self.nc_donor_map = {}
            return
        rng_ep = np.random.default_rng(self.seed + 1009 * int(epoch))
        donors = rng_ep.choice(self.low_donors, size=len(self.nc_indices), replace=False)
        d4_seeds = rng_ep.integers(0, 1 << 30, size=len(self.nc_indices))
        self.nc_donor_map = {
            nc_i: (int(don_i), int(sd_i))
            for nc_i, don_i, sd_i in zip(self.nc_indices, donors.tolist(), d4_seeds.tolist())
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, int]:
        g_idx = self.indices[idx]
        fn = self.fnames[g_idx]
        with Image.open(os.path.join(self.dir_a, fn)) as fa:
            im1 = torch.from_numpy(np.array(fa.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0  # [3, 256, 256]
        with Image.open(os.path.join(self.dir_b, fn)) as fb:
            im2 = torch.from_numpy(np.array(fb.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0  # [3, 256, 256]

        donor_entry = self.nc_donor_map.get(g_idx)
        if donor_entry is not None:
            donor_idx, d4_seed = donor_entry
            don_np = self.cd_prob_u8[donor_idx, 0].numpy()                              # [256, 256] uint8
            don_d4 = apply_random_d4_2d_np(don_np, np.random.default_rng(d4_seed))      # [256, 256] uint8
            m_cd = torch.from_numpy(don_d4).unsqueeze(0).float() / 255.0                # [1, 256, 256]
            cap = "there is no change ."
        else:
            m_cd = self.cd_prob_u8[g_idx].float() / 255.0                               # [1, 256, 256] Pred Binary CD
            cap = self.captions[g_idx]

        if self.perturb_mask:
            pert_rng = np.random.default_rng(self.seed + 100003 * self._cur_epoch + 97 * int(g_idx))
            m_cd = perturb_student_cd_mask_1hw(
                m_cd, struct_prob=self.perturb_prob, fp_patches_u8=self.fp_patches_u8, rng=pert_rng
            )
        return im1, im2, m_cd, cap, g_idx


@torch.no_grad()
def build_or_load_val_distill_holdout(
    p1: Qwen3VLTriHeadV10Player1,
    scorer: PureContrastiveScorer,
    val_dir: str,
    val_cache: Dict[str, Any],
    holdout_cache_path: str,
    num_holdout: int = 500,
    distill_batch_size: int = 8,
    num_txt_candidates: int = 0,
    num_vis_candidates: int = 2,
    sample_temp: float = 0.60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pré-calcule un holdout stratifié `val` de cibles Teacher `C*(M_GT)` avec reprise `.partial` (cache séparé de `train`)."""
    gt_mask_all = val_cache["gt_mask_u8"]                                               # [N, 1, 256, 256] Strict Binary GT
    gt_dens = compute_cd_map_density(gt_mask_all)
    semi_all = val_cache["semi_hard_global_idx"].long()
    raw_flags = val_cache["gt_has_change"].tolist()
    act_pool = [i for i, flg in enumerate(raw_flags) if flg and bool((semi_all[i] >= 0).all().item())]
    chosen = _select_stratified_verification_indices(
        active_indices=act_pool,
        cd_densities=gt_dens,
        num_samples=min(num_holdout, len(act_pool)),
        seed=seed,
    )
    return build_or_load_v10_distill_targets(
        p1=p1,
        scorer=scorer,
        train_dir=val_dir,
        train_cache=val_cache,
        distill_cache_path=holdout_cache_path,
        distill_batch_size=distill_batch_size,
        num_txt_candidates=num_txt_candidates,
        num_vis_candidates=num_vis_candidates,
        sample_temp=sample_temp,
        subset_indices=chosen,
        arch_suffix=f"holdout{num_holdout}",
    )


@torch.no_grad()
def evaluate_holdout_ce_loss(
    p1: Qwen3VLTriHeadV10Player1,
    holdout_loader: DataLoader,
    prompt: Optional[str],
    use_bf16: bool,
) -> float:
    p1.eval()
    dev = p1.device
    autocast_en = (dev.type == "cuda") and use_bf16
    tot_nll = 0.0
    tot_cnt = 0
    for im1, im2, m_cd, caps_tup, _ in holdout_loader:
        b_sz = int(im1.size(0))
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast_en):
            out = p1.compute_sft_loss(
                im1=im1.to(dev),
                im2=im2.to(dev),
                m_cd=m_cd.to(dev),
                target_captions=list(caps_tup),
                prompt=prompt,
            )
        tot_nll += float(out["token_nll"].item()) * b_sz
        tot_cnt += b_sz
    return (tot_nll / float(tot_cnt)) if tot_cnt > 0 else 99.0


@torch.no_grad()
def validate_v10_student(
    p1: Qwen3VLTriHeadV10Player1,
    val_dir: str,
    val_cache: Dict[str, Any],
    captions_map: Dict[str, List[str]],
    scorer: Optional[PureContrastiveScorer] = None,
    holdout_loader: Optional[DataLoader] = None,
    val_batch_size: int = 6,
    val_nlp_ratio: float = 0.5,
    max_new_tokens: int = 64,
    num_beams: int = 3,
    length_penalty: float = 1.0,
    prompt: Optional[str] = None,
    use_bf16: bool = True,
    epoch_idx: int = 0,
    num_val_vis: int = 16,
    build_wandb_media: bool = False,
) -> Dict[str, Any]:
    """
    Évalue le Student V10 1-passe sur `val` (sans hard-gate lorsque `binary_routing == 'none'`) :
    - Critère SFT 0-GT-texte Étage 1 : `val_loss_ce` (`val_ppl`) sur le holdout Teacher `val`.
    - Critère RL 0-GT-texte Étage 2 (si `scorer` actif) : `val_S_sel = Macro_r_disc * min(1, distinct_2 / 0.105)`.
    - Mesure NLP `Change-Only` & `Global-All` vs GT + spécificité `No-Change` de bout en bout.
    """
    p1.eval()
    dev = p1.device
    fnames: List[str] = val_cache["fnames"]
    gt_chg: List[bool] = val_cache["gt_has_change"].tolist()
    if p1.binary_routing != "gt" and not bool(val_cache.get("has_pred_cd", False)):
        raise RuntimeError("[ERREUR FATALE V10 Val] `has_pred_cd=False` dans `val_cache` alors que `binary_routing != 'gt'`.")
    cd_tot_all = val_cache["cd_prob_u8"]                                                # [N, 1, 256, 256] Pred Binary CD
    gt_mask_all = val_cache["gt_mask_u8"]                                               # [N, 1, 256, 256] Strict Binary GT
    pred_cd_flags = compute_cd_active_flags(cd_tot_all)
    student_mask_all = gt_mask_all if (p1.binary_routing == "gt") else cd_tot_all

    if p1.binary_routing == "gt":
        routed_active = gt_chg
        full_pool = list(range(len(fnames)))
    elif p1.binary_routing == "cd":
        routed_active = pred_cd_flags
        full_pool = list(range(len(fnames)))
    else:
        routed_active = [True] * len(fnames)
        full_pool = list(range(len(fnames)))

    if 0.0 < val_nlp_ratio < 1.0:
        step_k = max(1, int(round(1.0 / val_nlp_ratio)))
        sampled_pool = full_pool[::step_k]
    else:
        sampled_pool = full_pool

    eval_indices = [i for i in sampled_pool if routed_active[i]]
    bypassed_indices = [i for i in sampled_pool if not routed_active[i]]

    dir_a = os.path.join(val_dir, "A")
    dir_b = os.path.join(val_dir, "B")

    cd_dens_all = compute_cd_map_density(cd_tot_all)
    q1_val, q2_val = compute_empirical_tertiles(cd_dens_all, [i for i, flg in enumerate(pred_cd_flags) if flg])
    has_clip = (
        (scorer is not None)
        and (("delta_e_cf" in val_cache) or ("delta_e_bi" in val_cache) or ("delta_e_glob" in val_cache))
        and ("semi_hard_global_idx" in val_cache)
    )
    delta_bi = get_biscale_clip_tensor(val_cache) if has_clip else None
    semi_all = val_cache["semi_hard_global_idx"].long() if has_clip else None

    hyps_chg: List[str] = []
    refs_chg: List[List[str]] = []
    hyps_all: List[str] = []
    refs_all: List[List[str]] = []
    static_nc_hits: List[float] = []
    active_false_nc: List[float] = []

    for gi in bypassed_indices:
        fn = fnames[gi]
        stem = os.path.splitext(fn)[0]
        is_chg = bool(gt_chg[gi])
        refs = captions_map.get(fn) or captions_map.get(stem) or (["there is a change ."] if is_chg else ["there is no change ."])
        hyp_nc = "there is no change ."
        hyps_all.append(hyp_nc)
        refs_all.append(refs)
        if not is_chg:
            static_nc_hits.append(1.0)
        else:
            active_false_nc.append(1.0)
            hyps_chg.append(hyp_nc)
            refs_chg.append(refs)

    r_by_bucket: Dict[str, List[float]] = {"low": [], "mid": [], "dense": []}
    w_by_bucket: Dict[str, List[int]] = {"low": [], "mid": [], "dense": []}
    all_r_disc: List[float] = []
    all_margins: List[float] = []
    all_s_pos: List[float] = []

    active_eval_vis = [i for i in eval_indices if gt_chg[i]][: max(0, int(num_val_vis))]
    vis_indices_set = set(active_eval_vis)
    wb_gallery: List[Any] = []
    wb_table_rows: List[List[Any]] = []
    qual_pair: Tuple[str, str] = ("", "")

    autocast_en = dev.type == "cuda" and use_bf16

    for s in tqdm(range(0, len(eval_indices), val_batch_size), desc=f"[Val V10 Ep {epoch_idx:02d}]", leave=False):
        b_g_idx = eval_indices[s : s + val_batch_size]
        im1_l, im2_l, gt_m_l = [], [], []
        need_interp = any(gi in vis_indices_set for gi in b_g_idx) and build_wandb_media

        for gi in b_g_idx:
            fn = fnames[gi]
            with Image.open(os.path.join(dir_a, fn)) as fa:
                im1_l.append(torch.from_numpy(np.array(fa.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0)
            with Image.open(os.path.join(dir_b, fn)) as fb:
                im2_l.append(torch.from_numpy(np.array(fb.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0)
            if need_interp:
                gt_m_l.append(gt_mask_all[gi].float() / 255.0)

        im1_t = torch.stack(im1_l, dim=0).to(dev)
        im2_t = torch.stack(im2_l, dim=0).to(dev)
        idx_t = torch.tensor(b_g_idx, dtype=torch.long)
        m_cd_t = (student_mask_all[idx_t].float() / 255.0).to(dev)                      # [B, 1, 256, 256] Pred Binary CD
        m_tot_t = (student_mask_all[idx_t].float() / 255.0)                             # [B, 1, 256, 256]

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast_en):
            preds = p1.generate_group_captions(
                im1=im1_t,
                im2=im2_t,
                m_cd=m_cd_t,
                group_size=1,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                num_beams=num_beams,
                length_penalty=length_penalty,
                forbid_no_change=(p1.binary_routing == "gt"),
                record_interp=need_interp,
            )
        interp_recs = p1._last_interp_records if need_interp else None

        sc_out = None
        if has_clip and delta_bi is not None and semi_all is not None:
            sc_out = scorer.score_candidates(
                captions_bk=preds,
                num_candidates=1,
                pos_glob=delta_bi[idx_t],
                neg_semi_glob=delta_bi[semi_all[idx_t].clamp(min=0)],
                allow_no_change=True,
            )

        for b_i, gi in enumerate(b_g_idx):
            fn = fnames[gi]
            stem = os.path.splitext(fn)[0]
            hyp = preds[b_i]
            is_chg = bool(gt_chg[gi])
            refs = captions_map.get(fn) or captions_map.get(stem) or (["there is a change ."] if is_chg else ["there is no change ."])

            hyps_all.append(hyp)
            refs_all.append(refs)

            if not is_chg:
                static_nc_hits.append(1.0 if is_no_change_utterance(hyp) else 0.0)
                continue

            active_false_nc.append(1.0 if is_no_change_utterance(hyp) else 0.0)
            hyps_chg.append(hyp)
            refs_chg.append(refs)
            if not qual_pair[0]:
                qual_pair = (hyp, refs[0])

            c_sc = float(cd_dens_all[gi])
            b_k = "low" if c_sc <= q1_val else ("mid" if c_sc <= q2_val else "dense")
            w_by_bucket[b_k].append(len(hyp.split()))

            rd, mg, sp = 0.0, 0.0, 0.0
            if sc_out is not None:
                rd = float(sc_out["r_disc"][b_i, 0].item())
                mg = float(sc_out["margin"][b_i, 0].item())
                sp = float(sc_out["s_pos"][b_i, 0].item())
                r_by_bucket[b_k].append(rd)
                all_r_disc.append(rd)
                all_margins.append(mg)
                all_s_pos.append(sp)

            if need_interp and (gi in vis_indices_set) and (wandb is not None):
                p_tot_2d = m_tot_t[b_i, 0]
                gt_bin_np = gt_m_l[b_i].squeeze().numpy() > 0.5
                cd_bin_np = p_tot_2d.numpy() >= 0.5
                inter = float(np.logical_and(cd_bin_np, gt_bin_np).sum())
                union = float(np.logical_or(cd_bin_np, gt_bin_np).sum())
                iou_p = (inter / union * 100.0) if union > 0 else 100.0
                rec_vis = (
                    interp_recs[b_i]
                    if (interp_recs and b_i < len(interp_recs) and interp_recs[b_i] is not None)
                    else {"arch_mode": "v10_trihead_lccc_3cls", "routed_no_change": True}
                )

                strip_np = create_v10_white_eval_strip(
                    im1=im1_l[b_i],
                    im2=im2_l[b_i],
                    mask_cd_prob=p_tot_2d.unsqueeze(0),
                    mask_gt=gt_m_l[b_i],
                    interp_record=rec_vis,
                    pred_caption=hyp,
                    gt_caption=refs[0],
                    sample_id=stem,
                    iou_cd=iou_p,
                )
                wb_img = wandb.Image(strip_np, caption=f"[Ep {epoch_idx} | {stem}] Pred: {hyp} | GT: {refs[0]}")
                wb_gallery.append(wb_img)
                wb_table_rows.append([
                    int(epoch_idx), stem, b_k, hyp, refs[0], round(rd, 4), round(mg, 4), len(hyp.split()), wb_img,
                ])

    val_loss_ce = (
        evaluate_holdout_ce_loss(p1, holdout_loader, prompt=prompt, use_bf16=use_bf16)
        if holdout_loader is not None
        else 0.0
    )
    nlp_chg = compute_caption_metrics(refs_chg, hyps_chg) if hyps_chg else {}
    nlp_all = compute_caption_metrics(refs_all, hyps_all) if hyps_all else {}
    distinct_2 = float(_compute_distinct_2(hyps_chg)) if hyps_chg else 0.0

    macro_parts = [float(np.mean(v)) for v in r_by_bucket.values() if len(v) > 0]
    r_macro = float(np.mean(macro_parts)) if macro_parts else (float(np.mean(all_r_disc)) if all_r_disc else 0.0)
    div_guard = min(1.0, distinct_2 / 0.105)
    s_sel = float(r_macro * div_guard)

    b4 = float(nlp_chg.get("Bleu_4", 0.0))
    met = float(nlp_chg.get("METEOR", 0.0))
    rgl = float(nlp_chg.get("ROUGE_L", 0.0))
    cid = float(nlp_chg.get("CIDEr", 0.0))
    s_m_star = 0.25 * (b4 + met + rgl + min(cid, 1.0))

    cd_metrics = _extract_cd_metrics_from_cache(val_cache)
    wb_table = None
    if build_wandb_media and (wandb is not None) and wb_table_rows:
        wb_table = wandb.Table(
            columns=["epoch", "id", "bucket", "pred_caption", "gt_caption", "r_disc", "margin", "words", "strip"],
            data=wb_table_rows,
        )

    return {
        "val_loss_ce": val_loss_ce,
        "val_ppl": float(math.exp(min(val_loss_ce, 15.0))),
        "val_S_sel": s_sel,
        "val_R_macro": r_macro,
        "val_r_disc": float(np.mean(all_r_disc)) if all_r_disc else 0.0,
        "val_margin": float(np.mean(all_margins)) if all_margins else 0.0,
        "val_s_dir_clip": float(np.mean(all_s_pos)) if all_s_pos else 0.0,
        "val_distinct_2_chg": distinct_2,
        "val_no_change_spec_pct": (float(np.mean(static_nc_hits)) * 100.0) if static_nc_hits else 100.0,
        "val_active_false_nc_pct": (float(np.mean(active_false_nc)) * 100.0) if active_false_nc else 0.0,
        "val_avg_words": float(np.mean([len(c.split()) for c in hyps_chg])) if hyps_chg else 0.0,
        "val_avg_words_low": float(np.mean(w_by_bucket["low"])) if w_by_bucket["low"] else 0.0,
        "val_avg_words_mid": float(np.mean(w_by_bucket["mid"])) if w_by_bucket["mid"] else 0.0,
        "val_avg_words_dense": float(np.mean(w_by_bucket["dense"])) if w_by_bucket["dense"] else 0.0,
        "val_Bleu_1": float(nlp_chg.get("Bleu_1", 0.0)),
        "val_Bleu_4": b4,
        "val_METEOR": met,
        "val_ROUGE_L": rgl,
        "val_CIDEr": cid,
        "val_S_m*": s_m_star,
        "val_global_METEOR": float(nlp_all.get("METEOR", 0.0)),
        "val_global_CIDEr": float(nlp_all.get("CIDEr", 0.0)),
        "qual_pred": qual_pair[0],
        "qual_gt": qual_pair[1],
        "cd_metrics": cd_metrics,
        "wb_gallery": wb_gallery,
        "wb_table": wb_table,
    }


def _log_val_to_wandb(val_m: Dict[str, Any], epoch_idx: int, opt_step: int, extra: Optional[Dict[str, Any]] = None) -> None:
    if wandb is None or wandb.run is None:
        return
    cd_m = val_m["cd_metrics"]
    payload: Dict[str, Any] = {
        "epoch": epoch_idx,
        "opt_step": opt_step,
        "1_CD/val_IoU_change": cd_m["IoU_change"],
        "1_CD/val_F1": cd_m["F1"],
        "1_CD/val_mIoU_bin": cd_m["mIoU"],
        "1_CD/val_mIoU_3cls": cd_m.get("mIoU_3cls", 0.0),
        "1_CD/val_IoU_road": cd_m.get("IoU_road", 0.0),
        "1_CD/val_IoU_bldg": cd_m.get("IoU_bldg", 0.0),
        "4_NLP/val_loss_ce": val_m["val_loss_ce"],
        "4_NLP/val_ppl": val_m["val_ppl"],
        "4_NLP/val_S_sel": val_m["val_S_sel"],
        "4_NLP/val_no_change_spec_pct": val_m["val_no_change_spec_pct"],
        "4_NLP/val_active_false_nc_pct": val_m["val_active_false_nc_pct"],
        "4_NLP/val_distinct_2_chg": val_m["val_distinct_2_chg"],
        "4_NLP/val_avg_words": val_m["val_avg_words"],
        "4_NLP/val_avg_words_low": val_m["val_avg_words_low"],
        "4_NLP/val_avg_words_mid": val_m["val_avg_words_mid"],
        "4_NLP/val_avg_words_dense": val_m["val_avg_words_dense"],
        "4_NLP/val_Bleu_1": val_m["val_Bleu_1"],
        "4_NLP/val_Bleu_4": val_m["val_Bleu_4"],
        "4_NLP/val_METEOR": val_m["val_METEOR"],
        "4_NLP/val_ROUGE_L": val_m["val_ROUGE_L"],
        "4_NLP/val_CIDEr": val_m["val_CIDEr"],
        "4_NLP/val_global_METEOR": val_m["val_global_METEOR"],
        "4_NLP/val_global_CIDEr": val_m["val_global_CIDEr"],
        "val_loss_ce": val_m["val_loss_ce"],
        "val_METEOR": val_m["val_METEOR"],
        "val_CIDEr": val_m["val_CIDEr"],
    }
    if val_m.get("wb_gallery"):
        payload["val/qualitative_gallery"] = val_m["wb_gallery"]
    if val_m.get("wb_table") is not None:
        payload["val/predictions_table"] = val_m["wb_table"]
    if extra:
        payload.update(extra)
    wandb.log(payload)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "V10 Decoupled Student Trainer: Learns from Teacher pseudo-captions C*(M_GT) "
            "using either M_GT ('--student_mask gt') or pre-trained Binary-CD ('--student_mask cd', "
            "trained separately via `models/lccc_cd.py --mode binary`)."
        )
    )
    ap.add_argument("--train_dir", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/images/train"))
    ap.add_argument("--val_dir", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/images/val"))
    ap.add_argument("--captions_json", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/LevirCCcaptions.json"))
    ap.add_argument("--cache_dir", type=str, default=resolve_default_path("../checkpoints/qwen/v10_cache"))
    ap.add_argument("--save_dir", type=str, default=resolve_default_path("../checkpoints/qwen/v10_optc_ctx_distill_512"))

    # Checkpoint CD binaire pré-entraîné (requis UNIQUEMENT lorsque `--binary_routing != 'gt'`)
    ap.add_argument("--cd_ckpt", type=str, default=None, help="Checkpoint Binary-CD pré-entraîné via `models/lccc_cd.py`.")
    ap.add_argument("--cd_backbone", type=str, default="mit_b2", choices=["mit_b2", "mit_b1"])

    # Distillation asymétrique : Teacher 8B hors-ligne -> Student 2B 1-passe
    ap.add_argument(
        "--teacher_model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Modèle Teacher VLM gelé pour générer C*(M_GT) hors-ligne avant d'être déchargé de la VRAM.",
    )
    ap.add_argument(
        "--qwen_model",
        "--student_model",
        dest="qwen_model",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="Modèle Student VLM 2B entraîné en 1 seule passe sur M_CD.",
    )
    ap.add_argument("--vlm_img_size", type=int, default=512)
    ap.add_argument(
        "--binary_routing",
        "--student_mask",
        dest="binary_routing",
        type=str,
        default="cd",
        choices=["gt", "cd", "none"],
    )
    ap.add_argument("--student_perturb_prob", type=float, default=0.15)
    ap.add_argument("--no_change_ratio", type=float, default=0.06)
    ap.add_argument("--distill_batch_size", type=int, default=8)
    ap.add_argument("--num_txt_candidates", type=int, default=0)
    ap.add_argument("--num_vis_candidates", type=int, default=2)
    ap.add_argument("--distill_temp", type=float, default=0.60)
    ap.add_argument("--val_holdout_samples", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--accum_steps", type=int, default=8)
    ap.add_argument("--lr_lora", type=float, default=8e-5)
    ap.add_argument("--lr_gamma", type=float, default=2e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    # Stage 2 Optionnel : Affinage GRPO par RemoteCLIP InfoNCE pur (ablation)
    ap.add_argument("--grpo_polish_epochs", type=int, default=0)
    ap.add_argument("--clip_arch", type=str, default="ViT-L-14")
    ap.add_argument("--remoteclip_ckpt", type=str, default=None)
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--beta_kl", type=float, default=0.15)
    ap.add_argument("--sample_temp", type=float, default=0.65)
    ap.add_argument("--lr_lora_polish", type=float, default=1.5e-5)

    # Éval & Logs W&B
    ap.add_argument("--val_batch_size", type=int, default=6)
    ap.add_argument("--val_nlp_ratio", type=float, default=0.5)
    ap.add_argument("--max_new_tokens", type=int, default=112)
    ap.add_argument("--num_beams", type=int, default=3)
    ap.add_argument("--length_penalty", type=float, default=1.0)
    ap.add_argument("--num_val_vis", type=int, default=16)
    ap.add_argument("--log_every_steps", type=int, default=15)
    ap.add_argument("--skip_eval_init", action="store_true")
    ap.add_argument("--checkpoint_p1", type=str, default=None)
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--use_4bit", action="store_true")
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_entity", type=str, default="lecene18-sorbonne-universit-")
    ap.add_argument("--wandb_project", type=str, default="2Player-ChangeCaptioning")
    ap.add_argument("--wandb_group", type=str, default="Qwen-v10-OptC-CtxDistill")
    ap.add_argument("--wandb_name", type=str, default="qwen_v10_optc_ctx_distill_512")
    return ap


def run_v10_training() -> None:
    args = build_argparser().parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported() and (not args.no_bf16)
    captions_map = load_ground_truth_captions(args.captions_json) if os.path.isfile(args.captions_json) else {}

    def _get_split_cache(sp_dir: str) -> Dict[str, Any]:
        tag = os.path.basename(os.path.normpath(sp_dir))
        c_p = os.path.join(args.cache_dir, f"{tag}_v10_optc_cache.pt")
        return build_or_load_v10_split_cache(
            split_dir=sp_dir,
            cache_path=c_p,
            compute_clip_rewards=True,
            need_pred_cd=(args.binary_routing != "gt"),
            cd_ckpt=args.cd_ckpt,
            cd_backbone=args.cd_backbone,
            clip_arch=args.clip_arch,
            remoteclip_ckpt=args.remoteclip_ckpt,
            num_workers=args.num_workers,
            device=device,
        )

    # Chargement des caches Teacher M_GT (+ Student M_CD pré-entraîné uniquement si `--student_mask cd`)
    os.makedirs(args.save_dir, exist_ok=True)
    train_cache = _get_split_cache(args.train_dir)
    val_cache = _get_split_cache(args.val_dir)

    t_slug = os.path.basename(str(args.teacher_model).rstrip("/")).lower().replace("-", "_")
    distill_cache_path = os.path.join(args.cache_dir, f"train_v10_optc_{t_slug}_distill.pt")
    holdout_cache_path = os.path.join(args.cache_dir, f"val_v10_optc_{t_slug}_holdout.pt")
    exp_train_tag = make_v10_distill_arch_tag(args.teacher_model, args.num_txt_candidates, args.num_vis_candidates)
    exp_hold_tag = make_v10_distill_arch_tag(
        args.teacher_model, args.num_txt_candidates, args.num_vis_candidates, suffix=f"holdout{args.val_holdout_samples}"
    )

    distill_payload: Optional[Dict[str, Any]] = None
    val_holdout_payload: Optional[Dict[str, Any]] = None
    if os.path.isfile(distill_cache_path):
        c_tr = torch.load(distill_cache_path, map_location="cpu")
        if c_tr.get("arch") == exp_train_tag and c_tr.get("fnames") == train_cache["fnames"]:
            distill_payload = c_tr
    if os.path.isfile(holdout_cache_path):
        c_ho = torch.load(holdout_cache_path, map_location="cpu")
        if c_ho.get("arch") == exp_hold_tag and c_ho.get("fnames") == val_cache["fnames"] and "indices" in c_ho:
            val_holdout_payload = c_ho

    scorer: Optional[PureContrastiveScorer] = None
    if distill_payload is None or val_holdout_payload is None:
        print(
            f"[V10 Asymmetric Distillation] Chargement du Teacher gelé '{args.teacher_model}' pour générer C*(M_GT) "
            f"(sera libéré de la VRAM avant de charger le Student '{args.qwen_model}')."
        )
        teacher_p1 = Qwen3VLTriHeadV10Player1(
            qwen_model_name=args.teacher_model,
            vlm_img_size=args.vlm_img_size,
            binary_routing="gt",
            finetune_llm=False,
            load_in_4bit=args.use_4bit,
            device=device,
        )
        scorer = PureContrastiveScorer(
            clip_arch=args.clip_arch, remoteclip_ckpt=args.remoteclip_ckpt, device=device
        )
        if distill_payload is None:
            distill_payload = build_or_load_v10_distill_targets(
                p1=teacher_p1,
                scorer=scorer,
                train_dir=args.train_dir,
                train_cache=train_cache,
                distill_cache_path=distill_cache_path,
                distill_batch_size=args.distill_batch_size,
                num_txt_candidates=args.num_txt_candidates,
                num_vis_candidates=args.num_vis_candidates,
                sample_temp=args.distill_temp,
            )
        if val_holdout_payload is None:
            val_holdout_payload = build_or_load_val_distill_holdout(
                p1=teacher_p1,
                scorer=scorer,
                val_dir=args.val_dir,
                val_cache=val_cache,
                holdout_cache_path=holdout_cache_path,
                num_holdout=args.val_holdout_samples,
                distill_batch_size=args.distill_batch_size,
                num_txt_candidates=args.num_txt_candidates,
                num_vis_candidates=args.num_vis_candidates,
                sample_temp=args.distill_temp,
                seed=args.seed,
            )
        del teacher_p1
        if args.grpo_polish_epochs <= 0:
            del scorer
            scorer = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif args.grpo_polish_epochs > 0:
        scorer = PureContrastiveScorer(
            clip_arch=args.clip_arch, remoteclip_ckpt=args.remoteclip_ckpt, device=device
        )

    p1 = Qwen3VLTriHeadV10Player1(
        qwen_model_name=args.qwen_model,
        vlm_img_size=args.vlm_img_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        binary_routing=args.binary_routing,
        checkpoint_p1=args.checkpoint_p1,
        finetune_llm=True,
        load_in_4bit=args.use_4bit,
        device=device,
    )
    holdout_ds = V10DistillSFTDataset(
        split_dir=args.val_dir,
        split_cache=val_cache,
        distill_payload=val_holdout_payload,
        binary_routing=args.binary_routing,
        indices_subset=val_holdout_payload["indices"],
        perturb_mask=False,
        no_change_ratio=args.no_change_ratio,
        seed=args.seed,
    )
    holdout_loader = DataLoader(holdout_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers)

    train_ds = V10DistillSFTDataset(
        split_dir=args.train_dir,
        split_cache=train_cache,
        distill_payload=distill_payload,
        binary_routing=args.binary_routing,
        perturb_mask=(args.binary_routing != "gt"),
        perturb_prob=args.student_perturb_prob,
        no_change_ratio=args.no_change_ratio,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    gamma_params = [p1.attn_head_gamma] if p1.attn_head_gamma.requires_grad else []
    lora_params = [p for p in p1.llm.parameters() if p.requires_grad]
    if not gamma_params or not lora_params:
        raise RuntimeError("[ERREUR FATALE V10] Paramètres entraînables `attn_head_gamma` ou `lora` vides.")

    optimizer = torch.optim.AdamW(
        [
            {"params": gamma_params, "lr": args.lr_gamma, "weight_decay": 0.0},
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.weight_decay},
        ]
    )
    total_sft_steps = max(1, math.ceil(len(train_loader) / float(max(1, args.accum_steps))) * max(1, args.epochs))
    warmup_steps = max(1, int(round(float(np.clip(args.warmup_ratio, 0.0, 0.40)) * total_sft_steps))) if args.warmup_ratio > 0.0 else 0
    min_lr_ratio = 4e-6 / max(float(args.lr_lora), 1e-8)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        rem = max(1, total_sft_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(rem)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    n_nc_sft = len(train_ds.nc_indices)
    n_pos_sft = len(train_ds) - n_nc_sft
    n_nc_ho = len(holdout_ds.nc_indices)
    n_pos_ho = len(holdout_ds) - n_nc_ho
    print(
        f"=== Qwen V10 Option-C Asymmetric Distillation | SFT={len(train_ds)} (Active={n_pos_sft}, Cert-NoChg={n_nc_sft} "
        f"[{100.0 * n_nc_sft / max(len(train_ds), 1):.1f}%], FP-Bank={len(train_ds.fp_patches_u8)}) | "
        f"ValHoldout={len(holdout_ds)} (Active={n_pos_ho}, Cert-NoChg={n_nc_ho} "
        f"[{100.0 * n_nc_ho / max(len(holdout_ds), 1):.1f}%]) | "
        f"Routing='{args.binary_routing}' | Batch={args.batch_size}x{args.accum_steps}={args.batch_size * args.accum_steps} | "
        f"Stage1={args.epochs} ep (+Stage2 GRPO={args.grpo_polish_epochs} ep) | Save='{args.save_dir}' ==="
    )

    use_wandb = (wandb is not None) and (not args.no_wandb)
    if use_wandb:
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.wandb_name,
            config={
                **vars(args),
                "sft_dataset_size": len(train_ds),
                "total_sft_opt_steps": total_sft_steps,
                "cd_3cls_val_metrics": val_cache.get("cd_3cls_metrics", {}),
            },
            reinit="finish_previous",
        )
        _configure_wandb_axes()

    best_val_ce = float("inf")
    global_opt_step = 0

    if not args.skip_eval_init:
        init_m = validate_v10_student(
            p1=p1,
            val_dir=args.val_dir,
            val_cache=val_cache,
            captions_map=captions_map,
            scorer=scorer,
            holdout_loader=holdout_loader,
            val_batch_size=args.val_batch_size,
            val_nlp_ratio=args.val_nlp_ratio,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            prompt=args.prompt,
            use_bf16=use_bf16,
            epoch_idx=0,
            num_val_vis=args.num_val_vis,
            build_wandb_media=use_wandb,
        )
        print(
            f"[Baseline Ep 00] ValCE={init_m['val_loss_ce']:.4f} (PPL={init_m['val_ppl']:.2f}) | "
            f"NoChgSpec={init_m['val_no_change_spec_pct']:.1f}% | "
            f"Chg METEOR={init_m['val_METEOR']*100:.2f}% | CIDEr={init_m['val_CIDEr']*100:.2f}%"
        )
        _log_val_to_wandb(init_m, epoch_idx=0, opt_step=0)

    # 3. Étage 1 : Pure Context Distillation SFT (Cross-Entropy standard non pondérée)
    autocast_en = device.type == "cuda" and use_bf16
    best_p = os.path.join(args.save_dir, "best_p1_qwen3_vl_seg.pth")

    for ep in range(1, args.epochs + 1):
        train_ds.set_epoch(ep)
        p1.train()
        optimizer.zero_grad(set_to_none=True)
        ep_losses, ep_ppls = [], []
        win_losses, win_gg, win_gl = [], [], []

        pbar = tqdm(train_loader, desc=f"Époque {ep:02d}/{args.epochs:02d} [V10 Stage-1 Pure CE]")
        for b_idx, (im1, im2, m_cd, caps_tup, _) in enumerate(pbar):
            im1_d = im1.to(device, non_blocking=True)
            im2_d = im2.to(device, non_blocking=True)
            m_cd_d = m_cd.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_en):
                out_sft = p1.compute_sft_loss(
                    im1=im1_d,
                    im2=im2_d,
                    m_cd=m_cd_d,
                    target_captions=list(caps_tup),
                    prompt=args.prompt,
                    label_smoothing=args.label_smoothing,
                )
                loss = out_sft["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"[ERREUR FATALE SFT V10] Perte non finie ({loss.item()}) au batch {b_idx}")

            (loss / float(max(1, args.accum_steps))).backward()

            lv = float(loss.item())
            pv = float(out_sft["ppl"].item())
            ep_losses.append(lv)
            ep_ppls.append(pv)
            win_losses.append(lv)

            if ((b_idx + 1) % args.accum_steps == 0) or ((b_idx + 1) == len(train_loader)):
                gn_g = _compute_param_grad_norm(gamma_params)
                gn_l = _compute_param_grad_norm(lora_params)
                win_gg.append(gn_g)
                win_gl.append(gn_l)

                torch.nn.utils.clip_grad_norm_(gamma_params + lora_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                pbar.set_postfix(ce=f"{lv:.3f}", ppl=f"{pv:.2f}")

                if use_wandb and (global_opt_step % max(1, args.log_every_steps) == 0):
                    g_st = p1.get_gamma_stats()
                    wandb.log({
                        "opt_step": global_opt_step,
                        "train_step/loss_ce": float(np.mean(win_losses)),
                        "train_step/grad_norm_gamma": float(np.mean(win_gg)),
                        "train_step/grad_norm_lora": float(np.mean(win_gl)),
                        "train_step/lr_gamma": float(optimizer.param_groups[0]["lr"]),
                        "train_step/lr_lora": float(optimizer.param_groups[1]["lr"]),
                        "train_step/gamma_bldg_mean": g_st["gamma_bldg_mean"],
                        "train_step/gamma_road_mean": g_st["gamma_road_mean"],
                        "train_step/gamma_ctx_mean": g_st["gamma_ctx_mean"],
                    })
                    win_losses.clear()
                    win_gg.clear()
                    win_gl.clear()

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        st_dict = p1.save_p1_state_dict()
        torch.save(st_dict, os.path.join(args.save_dir, "latest_p1_qwen3_vl_seg.pth"))

        val_m = validate_v10_student(
            p1=p1,
            val_dir=args.val_dir,
            val_cache=val_cache,
            captions_map=captions_map,
            scorer=scorer,
            holdout_loader=holdout_loader,
            val_batch_size=args.val_batch_size,
            val_nlp_ratio=args.val_nlp_ratio,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            prompt=args.prompt,
            use_bf16=use_bf16,
            epoch_idx=ep,
            num_val_vis=args.num_val_vis,
            build_wandb_media=use_wandb,
        )
        g_st = p1.get_gamma_stats()
        print(
            f"  [Qualitatif V10 Ep {ep:02d}] Pred: '{val_m['qual_pred']}'\n"
            f"                         GT  : '{val_m['qual_gt']}'\n"
            f"[Époque {ep:02d}/{args.epochs:02d} — V10 Stage-1 CE] TrainCE={np.mean(ep_losses):.4f} || "
            f"ValCE={val_m['val_loss_ce']:.4f} (PPL={val_m['val_ppl']:.2f}) | "
            f"g(B/R/C)={g_st['gamma_bldg_mean']:.2f}/{g_st['gamma_road_mean']:.2f}/{g_st['gamma_ctx_mean']:.2f} | "
            f"NoChgSpec={val_m['val_no_change_spec_pct']:.1f}% (FalseNC={val_m['val_active_false_nc_pct']:.1f}%) | "
            f"Words(L/M/D)={val_m['val_avg_words_low']:.1f}/{val_m['val_avg_words_mid']:.1f}/{val_m['val_avg_words_dense']:.1f} | "
            f"Chg METEOR={val_m['val_METEOR']*100:.2f}% | CIDEr={val_m['val_CIDEr']*100:.2f}%"
        )
        _log_val_to_wandb(
            val_m,
            epoch_idx=ep,
            opt_step=global_opt_step,
            extra={
                "train/loss_ce": float(np.mean(ep_losses)),
                "train/ppl": float(np.mean(ep_ppls)),
                "train/gamma_bldg_mean": g_st["gamma_bldg_mean"],
                "train/gamma_road_mean": g_st["gamma_road_mean"],
                "train/gamma_ctx_mean": g_st["gamma_ctx_mean"],
            },
        )

        if val_m["val_loss_ce"] < best_val_ce:
            best_val_ce = val_m["val_loss_ce"]
            torch.save(st_dict, best_p)
            print(
                f"  [Best Stage-1 V10 Sauvegardé] val_loss_ce={best_val_ce:.4f} "
                f"(Chg METEOR={val_m['val_METEOR']*100:.2f}%, NoChgSpec={val_m['val_no_change_spec_pct']:.1f}%)"
            )

    # 4. Étage 2 Optionnel : Affinage GRPO par RemoteCLIP InfoNCE pur ancré sur le meilleur Student Étage 1
    if args.grpo_polish_epochs > 0 and scorer is not None:
        if os.path.isfile(best_p):
            p1.load_checkpoint(best_p)
            torch.save(p1.save_p1_state_dict(), os.path.join(args.save_dir, "stage1_best_sft_p1.pth"))

        ref_gamma = p1.attn_head_gamma.detach().clone()
        ref_lora = {k: v.detach().clone() for k, v in p1.llm.named_parameters() if v.requires_grad}

        opt_pol = torch.optim.AdamW(
            [
                {"params": gamma_params, "lr": args.lr_lora_polish * 2.0, "weight_decay": 0.0},
                {"params": lora_params, "lr": args.lr_lora_polish, "weight_decay": args.weight_decay},
            ]
        )
        delta_bi_tr = get_biscale_clip_tensor(train_cache)
        semi_tr = train_cache["semi_hard_global_idx"].long()
        # Sélection MAP pilotée par le détecteur CD binaire prédit (0% classe, 0% masque GT en entrée Student)
        tr_flags = compute_cd_active_flags(train_cache["cd_prob_u8"])
        cd_active_indices = [
            i for i, flg in enumerate(tr_flags)
            if flg and bool((semi_tr[i] >= 0).all().item())
        ]
        polish_ds = V10DistillSFTDataset(
            split_dir=args.train_dir,
            split_cache=train_cache,
            distill_payload=distill_payload,
            binary_routing=args.binary_routing,
            indices_subset=cd_active_indices,
        )
        polish_loader = DataLoader(polish_ds, batch_size=1, shuffle=True, num_workers=args.num_workers)
        G = max(2, int(args.group_size))
        best_s_sel = -1.0

        for p_ep in range(1, args.grpo_polish_epochs + 1):
            ep_idx = args.epochs + p_ep
            opt_pol.zero_grad(set_to_none=True)
            p_rews, p_kls = [], []
            for b_idx, (im1, im2, m_cd, _, g_idx_t) in enumerate(
                tqdm(polish_loader, desc=f"Stage-2 Pure CLIP GRPO {p_ep}/{args.grpo_polish_epochs}")
            ):
                im1_d, im2_d, m_cd_d = im1.to(device), im2.to(device), m_cd.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_en):
                    p1.eval()
                    sampled = p1.generate_group_captions(
                        im1=im1_d, im2=im2_d, m_cd=m_cd_d, group_size=G,
                        prompt=args.prompt, max_new_tokens=args.max_new_tokens,
                        temperature=args.sample_temp, forbid_no_change=True,
                    )
                    cur_g = p1.attn_head_gamma.detach().clone()
                    cur_l = {k: v.detach().clone() for k, v in p1.llm.named_parameters() if v.requires_grad}
                    with torch.no_grad():
                        p1.attn_head_gamma.data.copy_(ref_gamma)
                        for k, p_par in p1.llm.named_parameters():
                            if k in ref_lora:
                                p_par.data.copy_(ref_lora[k])
                        ref_out = p1.evaluate_group_logprobs(
                            im1=im1_d, im2=im2_d, m_cd=m_cd_d, captions_bg=sampled,
                            group_size=G, prompt=args.prompt, compute_base_ref=False, compute_policy=True,
                        )
                        ref_lps = [t.detach() for t in ref_out["policy_token_logprobs"]]
                        p1.attn_head_gamma.data.copy_(cur_g)
                        for k, p_par in p1.llm.named_parameters():
                            if k in cur_l:
                                p_par.data.copy_(cur_l[k])

                    p1.train()
                    pol_out = p1.evaluate_group_logprobs(
                        im1=im1_d, im2=im2_d, m_cd=m_cd_d, captions_bg=sampled,
                        group_size=G, prompt=args.prompt, compute_base_ref=False, compute_policy=True,
                    )

                sc_g = scorer.score_candidates(
                    captions_bk=sampled,
                    num_candidates=G,
                    pos_glob=delta_bi_tr[g_idx_t],
                    neg_semi_glob=delta_bi_tr[semi_tr[g_idx_t]],
                )
                rew = sc_g["rewards"]
                mu_r = rew.mean(dim=-1, keepdim=True)
                std_r = rew.std(dim=-1, unbiased=False, keepdim=True)
                adv = torch.where(
                    std_r > 0.015,
                    ((rew - mu_r) / torch.clamp(std_r, min=0.06)).clamp(-2.0, 2.0),
                    torch.zeros_like(rew),
                ).detach()

                losses_g, kls_g = [], []
                for g_i in range(G):
                    lp_p = pol_out["policy_token_logprobs"][g_i]
                    lp_r = ref_lps[g_i]
                    ld = (lp_r - lp_p).clamp(-6.0, 6.0)
                    kl_t = torch.exp(ld) - ld - 1.0
                    losses_g.append((-adv[0, g_i] * lp_p + args.beta_kl * kl_t).mean())
                    kls_g.append(kl_t.detach().mean())

                loss_pol = torch.stack(losses_g).mean()
                (loss_pol / float(max(1, args.accum_steps))).backward()
                p_rews.append(float(rew.mean().item()))
                p_kls.append(float(torch.stack(kls_g).mean().item()))

                if ((b_idx + 1) % args.accum_steps == 0) or ((b_idx + 1) == len(polish_loader)):
                    torch.nn.utils.clip_grad_norm_(gamma_params + lora_params, max_norm=1.0)
                    opt_pol.step()
                    opt_pol.zero_grad(set_to_none=True)
                    global_opt_step += 1

            st_pol = p1.save_p1_state_dict()
            torch.save(st_pol, os.path.join(args.save_dir, "latest_p1_qwen3_vl_seg.pth"))
            val_m = validate_v10_student(
                p1=p1, val_dir=args.val_dir, val_cache=val_cache, captions_map=captions_map,
                scorer=scorer, holdout_loader=holdout_loader, val_batch_size=args.val_batch_size,
                val_nlp_ratio=args.val_nlp_ratio, max_new_tokens=args.max_new_tokens,
                prompt=args.prompt, use_bf16=use_bf16, epoch_idx=ep_idx,
                num_val_vis=args.num_val_vis, build_wandb_media=use_wandb,
            )
            print(
                f"[Stage-2 CLIP GRPO Ep {ep_idx}] TrainR={np.mean(p_rews):.3f} | KL={np.mean(p_kls):.3f} || "
                f"S_sel={val_m['val_S_sel']:.4f} | Chg METEOR={val_m['val_METEOR']*100:.2f}% | NoChgSpec={val_m['val_no_change_spec_pct']:.1f}%"
            )
            _log_val_to_wandb(val_m, epoch_idx=ep_idx, opt_step=global_opt_step)
            if val_m["val_S_sel"] > best_s_sel:
                best_s_sel = val_m["val_S_sel"]
                torch.save(st_pol, best_p)
                print(f"  [Best Stage-2 V10 Sauvegardé] val_S_sel={best_s_sel:.4f}")

    if use_wandb and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    run_v10_training()
