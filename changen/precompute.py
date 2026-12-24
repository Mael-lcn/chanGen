import gc
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from changen.metrics import compute_caption_metrics
from changen.models.binary_cd import (
    DEFAULT_LCCC_BINARY_CD_CKPT_NAME,
    encode_levir_mci_binary_mask,
    load_lccc_cd_binary_strict,
    predict_lccc_cd_binary_prob,
)
from changen.models.trihead_vlm import (
    Qwen3VLTriHeadV10Player1,
    apply_fgvp_soft_bokeh_bchw,
    extract_3cls_map_conditioning_batch,
    filter_pure_border_slivers_np,
)
from changen.remoteclip import CLIP_MEAN, CLIP_STD, _encode_clip_batch, load_remoteclip_strict
from changen.reward import PureContrastiveScorer
from changen.visualization import (
    create_v10_distill_verification_strip,
    create_v10_verification_overview_panel,
)


TEACHER_SYNTHESIS_SYS_PROMPT: str = Qwen3VLTriHeadV10Player1.TEACHER_SYSTEM_PROMPT_EN

TEACHER_TEXT_ONLY_SYS_PROMPT: str = (
    "You are an Earth observation writer unifying localized satellite change descriptions into concise, natural "
    "lowercase English with plain unhyphenated words."
)


def get_biscale_clip_tensor(split_cache: Dict[str, Any]) -> torch.Tensor:
    """Retourne le vecteur directionnel Bi-Scale naturel `delta_e_bi = Norm(Delta_e_glob + Delta_e_roi)` `[N, 768]`."""
    if "delta_e_bi" in split_cache:
        return split_cache["delta_e_bi"].float()
    return split_cache["delta_e_glob"].float()


def _masked_row_zscore(x: torch.Tensor, mask_b: torch.Tensor, cnt_f: torch.Tensor) -> torch.Tensor:
    """Standardisation `Z-score` vectorisée par ligne `[B, K]` sur le sous-ensemble actif `mask_b` (`0` sync CPU)."""
    xf = x.float()                                                                      # [B, K]
    mf = mask_b.to(xf.dtype)                                                            # [B, K]
    mu = (xf * mf).sum(dim=-1, keepdim=True) / cnt_f                                    # [B, 1]
    var = (((xf - mu) * mf) ** 2).sum(dim=-1, keepdim=True) / cnt_f                     # [B, 1]
    sd = var.sqrt()                                                                     # [B, 1]
    z = (xf - mu) / (sd + 1e-5)                                                         # [B, K]
    return torch.where((cnt_f > 1.5) & (sd > 1e-6), z, torch.zeros_like(xf))            # [B, K]


def compute_counterfactual_consensus_selection(
    pmi_cf: torch.Tensor,                       # [B, K] Delta_L / sqrt(T_k)
    clip_margin: torch.Tensor,                  # [B, K] marge directionnelle Counterfactual RemoteCLIP
    valid_mask: torch.Tensor,                   # [B, K] bool ou float (> 0 si valide)
    s_mbr: Optional[torch.Tensor] = None,       # [B, K] consensus cosinus inter-candidats (MBR)
    mbr_weight: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Consensus vectorisé `[B, K]` sans seuil manuel par standardisation intra-groupe (`Z-score`) :
      J(b, k) = z_PMI_bal(b, k) + z_CLIP_bi(b, k) + 0.5 * z_MBR(b, k),   k*_b = argmax_k J(b, k)
    """
    val_b = valid_mask > 0.0                                                            # [B, K] bool
    n_v = val_b.sum(dim=-1, keepdim=True)                                               # [B, 1] long
    cnt_f = n_v.clamp(min=1).to(torch.float32)                                          # [B, 1] float32

    z_tot = _masked_row_zscore(pmi_cf, val_b, cnt_f) + _masked_row_zscore(clip_margin, val_b, cnt_f)  # [B, K]
    if s_mbr is not None and mbr_weight > 0.0:
        z_tot = z_tot + float(mbr_weight) * _masked_row_zscore(s_mbr, val_b, cnt_f)     # [B, K]

    j_valid = torch.where(val_b, z_tot, torch.full_like(z_tot, -1e9))                   # [B, K]
    j_scores = torch.where(n_v == 0, clip_margin.float(), j_valid)                      # [B, K]
    best_idx = j_scores.argmax(dim=-1)                                                  # [B]
    return best_idx, j_scores


def _clean_binary_masks_from_u8(cd_prob_u8: torch.Tensor) -> List[np.ndarray]:
    """Extrait les masques binaires `P_tot > 0.5` filtrés (`>= 3 m^2 = 12 px` et bord `5.0 m = 10 px / > 10 %`)."""
    if cd_prob_u8.dim() == 4 and cd_prob_u8.size(1) >= 2:
        p_tot_np = (cd_prob_u8[:, 0].float() + cd_prob_u8[:, 1].float()).clamp(0.0, 255.0).cpu().numpy() / 255.0
    else:
        p_tot_np = (cd_prob_u8[:, 0] if cd_prob_u8.dim() == 4 else cd_prob_u8).float().cpu().numpy() / 255.0
    return [filter_pure_border_slivers_np(p_tot_np[i] > 0.5) for i in range(p_tot_np.shape[0])]


def compute_cd_active_flags(cd_prob_u8: torch.Tensor) -> List[bool]:
    """Routage binaire sur `P_tot > 0.5` après filtrage `< 3 m^2` et bord `(5.0 m = 10 px, rho_int <= 10 %)`."""
    return [bool(m.any()) for m in _clean_binary_masks_from_u8(cd_prob_u8)]


def compute_cd_map_density(cd_prob_u8: torch.Tensor) -> np.ndarray:
    """Proportion spatiale `[N]` de pixels actifs après filtrage `< 3 m^2` et bord `(5.0 m = 10 px, rho_int <= 10 %)`."""
    return np.asarray([float(m.mean()) for m in _clean_binary_masks_from_u8(cd_prob_u8)], dtype=np.float32)


def compute_empirical_tertiles(densities: np.ndarray, active_indices: List[int]) -> Tuple[float, float]:
    """Calcule les tertiles empiriques `(Q_{1/3}, Q_{2/3})` sur les paires actives (zéro seuil fixe arbitraire)."""
    if len(active_indices) < 3:
        return 0.0, 1.0
    act_vals = np.asarray([densities[i] for i in active_indices], dtype=np.float64)
    q1, q2 = np.quantile(act_vals, [1.0 / 3.0, 2.0 / 3.0])
    return float(q1), float(q2)


def compute_semi_hard_negative_indices(
    delta_e_glob: torch.Tensor,     # [N, D_clip]
    active_mask: torch.Tensor,      # [N] bool
    num_neg: int = 32,
    q_low: float = 0.75,
    q_high: float = 0.92,
) -> torch.Tensor:
    """Extrait les `num_neg` voisins semi-hard dans `[Q_75, Q_92]` (exclut les jumeaux `> Q_92`) sur les paires actives."""
    N = int(delta_e_glob.size(0))
    chg_idx = active_mask.nonzero(as_tuple=True)[0]
    N_chg = int(chg_idx.numel())
    K_neg = min(int(num_neg), max(1, N_chg - 2))
    semi_hard_global_idx = torch.full((N, K_neg), -1, dtype=torch.int32)
    if N_chg < 4:
        return semi_hard_global_idx

    g_chg = torch.nn.functional.normalize(delta_e_glob[chg_idx].float(), dim=-1, eps=1e-6)
    sim_mat = g_chg @ g_chg.T                                                           # [N_chg, N_chg]
    sim_mat.fill_diagonal_(-2.0)

    q_lo = torch.quantile(sim_mat, q_low, dim=-1, keepdim=True)
    q_hi = torch.quantile(sim_mat, q_high, dim=-1, keepdim=True)
    in_band_cpu = ((sim_mat >= q_lo) & (sim_mat <= q_hi)).cpu()
    sim_cpu = sim_mat.cpu()
    chg_idx_cpu = chg_idx.cpu().to(torch.int32)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)
    for loc_i in range(N_chg):
        cand_loc = in_band_cpu[loc_i].nonzero(as_tuple=True)[0]
        if cand_loc.numel() < K_neg:
            below_twins = (sim_cpu[loc_i] <= float(q_hi[loc_i, 0].cpu())) & (sim_cpu[loc_i] > -1.5)
            cand_loc = below_twins.nonzero(as_tuple=True)[0]
        if cand_loc.numel() >= K_neg:
            perm = torch.randperm(cand_loc.numel(), generator=gen)[:K_neg]
            chosen_loc = cand_loc[perm]
        else:
            reps = (K_neg + max(cand_loc.numel(), 1) - 1) // max(cand_loc.numel(), 1)
            chosen_loc = cand_loc.repeat(reps)[:K_neg]
        semi_hard_global_idx[int(chg_idx_cpu[loc_i])] = chg_idx_cpu[chosen_loc]
    return semi_hard_global_idx


def _build_localized_group_proto_plan(
    g_descs: List[str],
    diff_parts: Optional[List[str]],
    diff_fallback: str = "a surface change occurred",
) -> str:
    """
    Injecte la localisation analytique `D4 3 x 3` sur chaque description bi-temporelle locale `Delta_S_g` :
    - Chaque groupe `g` forme une unité propre `"{Loc_g}, {delta_s_g}."` (compatible 1 ou plusieurs phrases libres).
    """
    g_cnt = len(g_descs)
    d_list = diff_parts if (diff_parts and len(diff_parts) == g_cnt) else [diff_fallback] * g_cnt
    sentences: List[str] = []
    for gd, dz in zip(g_descs, d_list):
        d_s = dz.strip().rstrip(" .;:") or diff_fallback
        clause = f"{gd}, {d_s}."
        sentences.append(clause[0].upper() + clause[1:])
    return " ".join(sentences)


def build_full_synthesis_prompt(proto: str) -> str:
    return (
        "Unify the localized change descriptions below into concise, natural lowercase English using plain "
        "unhyphenated words and smooth transitions. Keep all changed permanent features from the descriptions below "
        "as main subjects while preserving their visual attributes, preserve every changed area's spatial location "
        "(grouping similar changes across areas into a shared clause while stating all of their locations), and use "
        "the full views to refine generic terms into specific functional categories from the surrounding neighborhood "
        "and reflect any continuity such as an extension.\n\n"
        f"{proto}"
    )


def build_fgvp_synthesis_prompt(proto: str) -> str:
    return (
        "Unify the localized change descriptions below into concise, natural lowercase English using plain "
        "unhyphenated words and smooth transitions. Keep all changed permanent features from the descriptions below "
        "as main subjects, preserve every changed area's spatial location (grouping similar changes across areas into "
        "a shared clause while stating all of their locations), and use the sharp regions to keep visual attributes "
        "accurate.\n\n"
        f"{proto}"
    )


def build_text_only_synthesis_prompt(proto: str) -> str:
    return (
        "Unify the localized change descriptions below into concise, natural lowercase English using plain "
        "unhyphenated words and smooth transitions. Keep all changed permanent features from the descriptions below "
        "as main subjects and preserve every changed area's spatial location, grouping similar changes across areas "
        "into a shared clause while stating all of their locations.\n\n"
        f"{proto}"
    )


def is_no_change_utterance(caption: str) -> bool:
    """Test canonique minimal pour les statistiques d'évaluation du routage (`trainer.py`)."""
    return caption.strip().lower().rstrip(" .") == "there is no change"


@torch.no_grad()
def run_decomposed_distillation_batch(
    p1: Qwen3VLTriHeadV10Player1,
    scorer: PureContrastiveScorer,
    im1_b: torch.Tensor,                                # [B, 3, 256, 256] in [0, 1] on device
    im2_b: torch.Tensor,                                # [B, 3, 256, 256] in [0, 1] on device
    pos_glob_b: torch.Tensor,                           # [B, 768] `delta_e_bi = Norm(delta_e_glob + delta_e_roi)`
    neg_semi_glob_b: torch.Tensor,                      # [B, M, 768] semi-hard neighbors in `delta_e_bi` space
    m_cd_b: Optional[torch.Tensor] = None,              # [B, 2, 256, 256] `(P_road, P_bldg)` (or `[B, 1, 256, 256]`)
    num_txt_candidates: int = 0,
    num_vis_candidates: int = 2,
    sample_temp: float = 0.60,
    forbid_no_change: bool = True,
    **unused_kwargs,
) -> List[Dict[str, Any]]:
    """
    Distillation `Class-Free` à 3 Modalités Déterministes (`T = 0`, `12-28` mots, `{proto}` en fin de prompt) + Consensus `MBR` :
    1. Sous-images rectangulaires homothétiques `FGVP` (`sharp=5px (2.5m)`, `min=128px x2`) -> `(S0_g, S1_g)`.
    2. Assemblage séquentiel `[PROTO-PLAN]` avec localisation analytique symétrique `3 x 3` (`511` configurations, `0` liste).
    3. Pool déterministe `K = 3` (`T = 0`) :
       - `C0 [VIS_FULL_G0]` : `(I1 brute 512, I2 brute 512) + {proto}` (continuité globale / extension de route ou rangée).
       - `C1 [VIS_FGVP_G0]` : `(I1 Global-FGVP 512, I2 Global-FGVP 512) + {proto}` (`0 %` distraction par les voisins invariants).
       - `C2 [TXT_ONLY_G0]` : `{proto}` seul sans image (`0 %` ré-injection visuelle, pure fusion linguistique fidèle).
    4. Sélection sans seuil : `J(C_k) = z(PMI_bal(C_k)) + z(margin_BiCLIP(C_k)) + 0.5 * z(s_MBR(C_k))`.
    """
    B = im1_b.size(0)
    K_req = max(1, int(num_txt_candidates) + int(num_vis_candidates))
    if m_cd_b is None:
        raise ValueError("[ERREUR FATALE V10] `m_cd_b` requis pour extraire les groupes de changement.")

    cond_list = extract_3cls_map_conditioning_batch(m_cd_b)
    diff_parts_nested = p1.generate_bitemporal_group_diff_descriptions(
        im1_b, im2_b, cond_list, max_side=512, max_new_tokens=96
    )

    def _format_joined_sub_obs(parts: List[str], g_descs: List[str]) -> str:
        if len(parts) == 1:
            return f"{parts[0].rstrip(' .')} ({g_descs[0]}) ."
        return "; ".join(f"{pt.rstrip(' .')} ({gd})" for gd, pt in zip(g_descs, parts)) + " ."

    diff_raw_list = [" ; ".join(p.rstrip(" .") for p in p_l) + " ." for p_l in diff_parts_nested]
    diff_loc_list = [_format_joined_sub_obs(p_l, c["cluster_grid_descs"]) for p_l, c in zip(diff_parts_nested, cond_list)]
    proto_list = [
        _build_localized_group_proto_plan(c["cluster_grid_descs"], d_l)
        for c, d_l in zip(cond_list, diff_parts_nested)
    ]

    cands_nested: List[List[str]] = [[] for _ in range(B)]
    sources_k: List[str] = []
    merge_tok = 112

    full_prompts = [build_full_synthesis_prompt(pr) for pr in proto_list]
    if K_req == 1:
        c0_out = p1.generate_teacher_bitemporal_candidates(
            im1=im1_b, im2=im2_b, synthesis_prompts=full_prompts, system_prompt=TEACHER_SYNTHESIS_SYS_PROMPT,
            m_cd=None, num_candidates=1, sample_temp=0.0, max_new_tokens=merge_tok,
        )
        for b in range(B):
            cands_nested[b].append(c0_out[b][0])
        sources_k.append("VIS_FULL_G0")
    else:
        glob_masks = torch.stack([c_inf["fg_clean_mask"] for c_inf in cond_list], dim=0).to(im1_b.device)  # [B, 1, H, W]
        im1_fgvp = apply_fgvp_soft_bokeh_bchw(im1_b, glob_masks)                        # [B, 3, H, W]
        im2_fgvp = apply_fgvp_soft_bokeh_bchw(im2_b, glob_masks)                        # [B, 3, H, W]
        fgvp_prompts = [build_fgvp_synthesis_prompt(pr) for pr in proto_list]

        if 2 * B <= 8:
            joint_vis = p1.generate_teacher_bitemporal_candidates(
                im1=torch.cat([im1_b, im1_fgvp], dim=0),
                im2=torch.cat([im2_b, im2_fgvp], dim=0),
                synthesis_prompts=full_prompts + fgvp_prompts,
                system_prompt=TEACHER_SYNTHESIS_SYS_PROMPT,
                m_cd=None,
                num_candidates=1,
                sample_temp=0.0,
                max_new_tokens=merge_tok,
            )
            c0_out, c1_out = joint_vis[:B], joint_vis[B:]
        else:
            c0_out = p1.generate_teacher_bitemporal_candidates(
                im1=im1_b, im2=im2_b, synthesis_prompts=full_prompts, system_prompt=TEACHER_SYNTHESIS_SYS_PROMPT,
                m_cd=None, num_candidates=1, sample_temp=0.0, max_new_tokens=merge_tok,
            )
            c1_out = p1.generate_teacher_bitemporal_candidates(
                im1=im1_fgvp, im2=im2_fgvp, synthesis_prompts=fgvp_prompts, system_prompt=TEACHER_SYNTHESIS_SYS_PROMPT,
                m_cd=None, num_candidates=1, sample_temp=0.0, max_new_tokens=merge_tok,
            )

        for b in range(B):
            cands_nested[b].append(c0_out[b][0])
            cands_nested[b].append(c1_out[b][0])
        sources_k.extend(["VIS_FULL_G0", "VIS_FGVP_G0"])

        if int(num_txt_candidates) > 0 and K_req > len(sources_k):
            txt_prompts = [build_text_only_synthesis_prompt(pr) for pr in proto_list]
            c2_out = p1.generate_teacher_text_only_candidates(
                synthesis_prompts=txt_prompts,
                system_prompt=TEACHER_TEXT_ONLY_SYS_PROMPT,
                num_candidates=1,
                sample_temp=0.0,
                max_new_tokens=merge_tok,
            )
            for b in range(B):
                cands_nested[b].append(c2_out[b][0])
            sources_k.append("TXT_ONLY_G0")

        n_extra = K_req - len(sources_k)
        if n_extra > 0:
            extra_out = p1.generate_teacher_bitemporal_candidates(
                im1=im1_b, im2=im2_b, synthesis_prompts=full_prompts, system_prompt=TEACHER_SYNTHESIS_SYS_PROMPT,
                m_cd=None, num_candidates=n_extra + 1, sample_temp=max(0.50, float(sample_temp)), max_new_tokens=merge_tok,
            )
            for b in range(B):
                cands_nested[b].extend(extra_out[b][1 : 1 + n_extra])
            sources_k.extend([f"VIS_FULL_T{sample_temp:.2f}"] * n_extra)

    K = len(sources_k)
    flat_cands: List[str] = [c for sub in cands_nested for c in sub]                    # len = B * K

    sc = scorer.score_candidates(
        captions_bk=flat_cands,
        num_candidates=K,
        pos_glob=pos_glob_b,
        neg_semi_glob=neg_semi_glob_b,
        allow_no_change=(not forbid_no_change),
    )
    pmi_out = (
        p1.score_candidates_causal_pmi(im1=im1_b, im2=im2_b, m_cd=None, candidates_nested=cands_nested)
        if K > 1
        else {
            "pmi_bal": torch.zeros((B, 1), device=im1_b.device),
            "ll_focus": torch.zeros((B, 1), device=im1_b.device),
            "ll_null": torch.zeros((B, 1), device=im1_b.device),
        }
    )
    pmi_bal_t = pmi_out["pmi_bal"].to(sc["margin"].device)                              # [B, K]
    ll_foc_t = pmi_out["ll_focus"].to(sc["margin"].device)                              # [B, K]
    ll_null_t = pmi_out["ll_null"].to(sc["margin"].device)                              # [B, K]
    s_mbr_t = sc.get("s_mbr", torch.ones_like(sc["margin"])).to(sc["margin"].device)    # [B, K]
    valid_m = torch.ones_like(sc["margin"], dtype=torch.bool)
    best_idx_t, j_scores_t = compute_counterfactual_consensus_selection(
        pmi_cf=pmi_bal_t, clip_margin=sc["margin"], valid_mask=valid_m, s_mbr=s_mbr_t
    )

    records: List[Dict[str, Any]] = []
    for b in range(B):
        b_win = int(best_idx_t[b].item())
        c_inf = cond_list[b]
        g_descs_b = list(c_inf.get("cluster_grid_descs", ["in the center"]))
        g_secs_b = list(c_inf.get("cluster_grid_sectors", [[] for _ in g_descs_b]))
        g_weights_b = list(c_inf.get("cluster_weights", [1.0 / max(len(g_descs_b), 1)] * len(g_descs_b)))
        r_boxes_b = [list(bx) for bx in c_inf.get("subimg_rect_boxes_yx", [c_inf["crop_box_yx"]])]
        proto_b = proto_list[b]

        groups_trace_b: List[Dict[str, Any]] = []
        for g_idx in range(len(g_descs_b)):
            d_g = diff_parts_nested[b][g_idx] if g_idx < len(diff_parts_nested[b]) else ""
            groups_trace_b.append({
                "group_id": f"G{g_idx + 1}",
                "weight": round(float(g_weights_b[g_idx]) if g_idx < len(g_weights_b) else 1.0, 4),
                "locus_3x3": g_descs_b[g_idx],
                "sectors_3x3": list(g_secs_b[g_idx]) if g_idx < len(g_secs_b) else [],
                "rect_box_yx": r_boxes_b[g_idx] if g_idx < len(r_boxes_b) else list(c_inf["crop_box_yx"]),
                "delta_s": d_g,
            })

        cand_items: List[Dict[str, Any]] = []
        for k in range(K):
            cap_k = cands_nested[b][k]
            cand_items.append({
                "caption": cap_k,
                "word_count": len(cap_k.split()),
                "source": sources_k[k],
                "j_consensus": float(j_scores_t[b, k].item()),
                "pmi_cf": float(pmi_bal_t[b, k].item()),
                "ll_cf": float(ll_foc_t[b, k].item()),
                "ll_null": float(ll_null_t[b, k].item()),
                "r_disc": float(sc["r_disc"][b, k].item()),
                "margin": float(sc["margin"][b, k].item()),
                "s_pos": float(sc["s_pos"][b, k].item()),
                "s_mbr": float(s_mbr_t[b, k].item()),
            })

        records.append({
            "selected_caption": cands_nested[b][b_win],
            "selected_source": sources_k[b_win],
            "selected_weight": 1.0,
            "best_idx": b_win,
            "num_groups": len(g_descs_b),
            "proto_plan": proto_b,
            "groups_trace": groups_trace_b,
            "is_multi_change": bool(c_inf.get("is_multi_change", False)),
            "n_raw_comps": int(c_inf.get("n_raw_comps", 1)),
            "diff_raw_caption": diff_raw_list[b],
            "diff_loc_caption": diff_loc_list[b],
            "diff_sub_parts": list(diff_parts_nested[b]),
            "s1_caption": diff_raw_list[b],
            "s2_caption": diff_loc_list[b],
            "subimg_rect_boxes_yx": r_boxes_b,
            "subimg_square_boxes_yx": [list(bx) for bx in c_inf.get("subimg_square_boxes_yx", [c_inf["crop_box_yx"]])],
            "crop_box_yx": list(c_inf["crop_box_yx"]),
            "secondary_crop_box_yx": (
                list(c_inf["secondary_crop_box_yx"]) if c_inf.get("secondary_crop_box_yx") is not None else None
            ),
            "cluster_crop_boxes_yx": [list(bx) for bx in c_inf.get("cluster_crop_boxes_yx", [c_inf["crop_box_yx"]])],
            "cluster_boxes_1000": [list(bx) for bx in c_inf.get("cluster_boxes_1000", [c_inf["crop_box_1000"]])],
            "cluster_grid_descs": g_descs_b,
            "cluster_weights": g_weights_b,
            "crop_box_1000": list(c_inf["crop_box_1000"]),
            "union_box_1000": list(c_inf["union_box_1000"]),
            "focal_region_desc": c_inf["focal_region_desc"],
            "has_bldg_map": c_inf["has_bldg"],
            "has_road_map": c_inf["has_road"],
            "candidates": cand_items,
        })
    return records


def _load_rgb_pair_batch(
    dir_a: str,
    dir_b: str,
    fnames: List[str],
    batch_indices: List[int],
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Charge un micro-batch de paires RGB `(A, B)` `[B, 3, 256, 256]` dans `[0, 1]` sur CPU + `device`."""
    im1_l: List[torch.Tensor] = []
    im2_l: List[torch.Tensor] = []
    for gi in batch_indices:
        fn = fnames[gi]
        with Image.open(os.path.join(dir_a, fn)) as fa:
            im1_l.append(torch.from_numpy(np.array(fa.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0)
        with Image.open(os.path.join(dir_b, fn)) as fb:
            im2_l.append(torch.from_numpy(np.array(fb.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0)
    return im1_l, im2_l, torch.stack(im1_l, dim=0).to(device), torch.stack(im2_l, dim=0).to(device)


class _SplitRGBPairDataset(Dataset):
    """Chargement parallèle pré-fetché des paires `(A, B)` `[3, 256, 256]` pour l'extraction rapide des caches."""

    def __init__(self, split_dir: str, fnames: List[str]):
        self.dir_a = os.path.join(split_dir, "A")
        self.dir_b = os.path.join(split_dir, "B")
        self.fnames = fnames

    def __len__(self) -> int:
        return len(self.fnames)

    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor, torch.Tensor]:
        fn = self.fnames[idx]
        with Image.open(os.path.join(self.dir_a, fn)) as fa:
            im1 = torch.from_numpy(np.array(fa.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0
        with Image.open(os.path.join(self.dir_b, fn)) as fb:
            im2 = torch.from_numpy(np.array(fb.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0
        return idx, im1, im2


GT_TEACHER_BORDER_TAG: str = "min3m2_b5m10pct"
GT_TEACHER_CLIP_TAG: str = "fgvp_gtbin_v10"
PRED_BINARY_CD_ARCH_TAG: str = "lccc_cd_binary_0cls_0text"


@torch.no_grad()
def build_or_load_gt_teacher_cache(
    split_dir: str,
    cache_path: str,
    compute_clip_rewards: bool = True,
    clip_arch: str = "ViT-L-14",
    remoteclip_ckpt: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Cache 100 % Teacher GT (`0` modèle CD chargé ni entraîné) pour `verify_cstar.py` et la génération offline de `C*` :
    - `gt_mask_u8` : `[N, 1, 256, 256]` `uint8` (`{0, 255}`, masque binaire GT nettoyé `>= 3 m^2` et bord `5.0 m = 10 px / > 10 %`).
    - `delta_e_bi` : `[N, 768]` `float16` (`Bi-Scale RemoteCLIP` directionnel calculé sur `gt_mask_u8`).
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)

    existing: Optional[Dict[str, Any]] = None
    if os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        has_gt_bin = (
            ("gt_mask_u8" in cached)
            and ("gt_has_change" in cached)
            and (cached.get("border_rule") == GT_TEACHER_BORDER_TAG)
        )
        has_gt_clip = (
            (cached.get("clip_mode") == GT_TEACHER_CLIP_TAG)
            and ("delta_e_bi" in cached)
            and ("semi_hard_global_idx" in cached)
        )
        if has_gt_bin and ((not compute_clip_rewards) or has_gt_clip):
            print(
                f"[V10 GT-Teacher Cache HIT] '{cache_path}' prêt ({len(cached['fnames'])} paires | GT-CLIP={has_gt_clip})."
            )
            return cached
        existing = cached

    dir_a = os.path.join(split_dir, "A")
    dir_l = os.path.join(split_dir, "label")
    fnames = sorted(fn for fn in os.listdir(dir_a) if fn.endswith(".png"))
    N = len(fnames)
    if N == 0:
        raise RuntimeError(f"[ERREUR FATALE V10 Cache] Aucune image dans '{dir_a}'")
    split_tag = os.path.basename(os.path.normpath(split_dir))

    if (
        existing is not None
        and existing.get("fnames") == fnames
        and existing.get("border_rule") == GT_TEACHER_BORDER_TAG
        and ("gt_mask_u8" in existing)
        and ("gt_has_change" in existing)
    ):
        gt_mask_u8 = existing["gt_mask_u8"]
        gt_has_change = existing["gt_has_change"]
    else:
        gt_mask_u8 = torch.zeros((N, 1, 256, 256), dtype=torch.uint8)
        gt_has_change = torch.zeros(N, dtype=torch.bool)
        for idx_i, fn in enumerate(fnames):
            with Image.open(os.path.join(dir_l, fn)) as fl:
                gt_clean = encode_levir_mci_binary_mask(np.array(fl, copy=True), filter_border=True) > 0
            gt_has_change[idx_i] = bool(gt_clean.any())
            gt_mask_u8[idx_i, 0] = torch.from_numpy(gt_clean.astype(np.uint8) * 255)

    has_existing_cd = (
        existing is not None
        and existing.get("fnames") == fnames
        and existing.get("cd_arch") == PRED_BINARY_CD_ARCH_TAG
        and bool(existing.get("has_pred_cd", False))
        and ("cd_prob_u8" in existing)
    )
    payload: Dict[str, Any] = {
        "cd_arch": PRED_BINARY_CD_ARCH_TAG if has_existing_cd else "gt_only_teacher",
        "border_rule": GT_TEACHER_BORDER_TAG,
        "has_pred_cd": bool(has_existing_cd),
        "fnames": fnames,
        "gt_mask_u8": gt_mask_u8,
        "cd_prob_u8": existing["cd_prob_u8"] if has_existing_cd else gt_mask_u8.clone(),
        "gt_has_change": gt_has_change,
        "cd_3cls_metrics": dict(existing["cd_3cls_metrics"]) if has_existing_cd else {
            "mIoU_bin": 100.0,
            "mIoU_3cls": 100.0,
            "IoU_bg": 100.0,
            "IoU_change": 100.0,
            "IoU_road": 0.0,
            "IoU_bldg": 100.0,
            "F1_change": 100.0,
            "routing_acc_pct": 100.0,
            "routing_no_change_spec_pct": 100.0,
            "routing_change_recall_pct": 100.0,
        },
    }

    if compute_clip_rewards:
        if (
            existing is not None
            and existing.get("fnames") == fnames
            and existing.get("clip_mode") == GT_TEACHER_CLIP_TAG
            and ("delta_e_bi" in existing)
            and ("semi_hard_global_idx" in existing)
        ):
            payload["clip_mode"] = GT_TEACHER_CLIP_TAG
            payload["delta_e_glob"] = existing["delta_e_glob"]
            payload["delta_e_roi"] = existing["delta_e_roi"]
            payload["delta_e_bi"] = existing["delta_e_bi"]
            payload["semi_hard_global_idx"] = existing["semi_hard_global_idx"]
        else:
            clip_model, _ = load_remoteclip_strict(
                clip_arch=clip_arch, remoteclip_ckpt=remoteclip_ckpt, device=dev
            )
            mean_t = torch.tensor(CLIP_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(CLIP_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            eff_nw = int(num_workers) if (dev.type == "cuda" and N >= 16) else 0
            loader = DataLoader(
                _SplitRGBPairDataset(split_dir, fnames),
                batch_size=batch_size,
                shuffle=False,
                num_workers=eff_nw,
                pin_memory=(dev.type == "cuda"),
            )
            d_glob_list: List[torch.Tensor] = []
            d_roi_list: List[torch.Tensor] = []
            d_bi_list: List[torch.Tensor] = []

            for idx_b, p1_b, p2_b in tqdm(loader, desc=f"[RemoteCLIP GT-Binary Bi-Scale ({split_tag})]"):
                t1 = p1_b.to(dev, non_blocking=True)                                    # [B, 3, 256, 256]
                t2 = p2_b.to(dev, non_blocking=True)                                    # [B, 3, 256, 256]
                m_gt_f = (gt_mask_u8[idx_b].float() / 255.0).to(dev, non_blocking=True) # [B, 1, 256, 256]

                cond_b = extract_3cls_map_conditioning_batch(m_gt_f)
                glob_masks = torch.stack([c_inf["fg_clean_mask"] for c_inf in cond_b], dim=0).to(dev)
                t1_fgvp_glob = apply_fgvp_soft_bokeh_bchw(t1, glob_masks)
                t2_fgvp_glob = apply_fgvp_soft_bokeh_bchw(t2, glob_masks)

                t1_rep_l, t2_rep_l, fmask_rep_l = [], [], []
                crop_meta: List[Tuple[int, int, Tuple[int, int, int, int], float]] = []
                prim_weight = torch.ones((t1.size(0), 1), device=dev, dtype=torch.float32)
                for bi, c_inf in enumerate(cond_b):
                    crops_g = c_inf["cluster_crop_boxes_yx"]
                    fmasks_g = c_inf["cluster_crop_focus_masks"]
                    masses_g = c_inf["cluster_roi_masses"]
                    G_c = len(crops_g)
                    t1_rep_l.append(t1[bi : bi + 1].expand(G_c, -1, -1, -1))
                    t2_rep_l.append(t2[bi : bi + 1].expand(G_c, -1, -1, -1))
                    fmask_rep_l.extend(fmasks_g)
                    prim_weight[bi, 0] = float(masses_g[0]) ** 0.5
                    for g_k, (box_k, m_k) in enumerate(zip(crops_g, masses_g)):
                        crop_meta.append((bi, g_k, box_k, float(m_k) ** 0.5))

                m_all_c = torch.stack(fmask_rep_l, dim=0).to(dev)                       # [G_tot, 1, 256, 256]
                fg1_all = apply_fgvp_soft_bokeh_bchw(torch.cat(t1_rep_l, dim=0), m_all_c)  # [G_tot, 3, 256, 256]
                fg2_all = apply_fgvp_soft_bokeh_bchw(torch.cat(t2_rep_l, dim=0), m_all_c)  # [G_tot, 3, 256, 256]

                r1_l, r2_l, er1_l, er2_l = [], [], [], []
                extra_owner: List[int] = []
                extra_weight: List[float] = []
                for idx_c, (bi, g_k, (y0, x0, y1, x1), w_sqrt) in enumerate(crop_meta):
                    p1_224 = F.interpolate(
                        fg1_all[idx_c : idx_c + 1, :, y0:y1, x0:x1],
                        size=(224, 224),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                    p2_224 = F.interpolate(
                        fg2_all[idx_c : idx_c + 1, :, y0:y1, x0:x1],
                        size=(224, 224),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                    if g_k == 0:
                        r1_l.append(p1_224)
                        r2_l.append(p2_224)
                    else:
                        extra_owner.append(bi)
                        extra_weight.append(w_sqrt)
                        er1_l.append(p1_224)
                        er2_l.append(p2_224)
                r1_t = torch.cat(r1_l, dim=0)
                r2_t = torch.cat(r2_l, dim=0)

                e1_g = _encode_clip_batch(clip_model, t1_fgvp_glob, mean_t, std_t)
                e2_g = _encode_clip_batch(clip_model, t2_fgvp_glob, mean_t, std_t)
                e1_r = _encode_clip_batch(clip_model, r1_t, mean_t, std_t)
                e2_r = _encode_clip_batch(clip_model, r2_t, mean_t, std_t)

                d_glob = F.normalize(e2_g - e1_g, dim=-1, eps=1e-6)
                d_roi_prim = F.normalize(e2_r - e1_r, dim=-1, eps=1e-6)
                if extra_owner:
                    er1_t = torch.cat(er1_l, dim=0)
                    er2_t = torch.cat(er2_l, dim=0)
                    ee1_r = _encode_clip_batch(clip_model, er1_t, mean_t, std_t)
                    ee2_r = _encode_clip_batch(clip_model, er2_t, mean_t, std_t)
                    d_roi_ext = F.normalize(ee2_r - ee1_r, dim=-1, eps=1e-6)
                    w_ext_t = torch.tensor(extra_weight, device=dev, dtype=d_roi_prim.dtype).unsqueeze(1)
                    own_t = torch.tensor(extra_owner, device=dev, dtype=torch.long)
                    d_acc = prim_weight.to(d_roi_prim.dtype) * d_roi_prim
                    d_acc.index_add_(0, own_t, w_ext_t * d_roi_ext)
                    d_roi = F.normalize(d_acc, dim=-1, eps=1e-6)
                else:
                    d_roi = d_roi_prim
                d_bi = F.normalize(d_glob + d_roi, dim=-1, eps=1e-6)

                d_glob_list.append(d_glob.cpu())
                d_roi_list.append(d_roi.cpu())
                d_bi_list.append(d_bi.cpu())

            delta_e_glob = torch.cat(d_glob_list, dim=0)
            delta_e_roi = torch.cat(d_roi_list, dim=0)
            delta_e_bi = torch.cat(d_bi_list, dim=0)
            payload["clip_mode"] = GT_TEACHER_CLIP_TAG
            payload["delta_e_glob"] = delta_e_glob.to(torch.float16)
            payload["delta_e_roi"] = delta_e_roi.to(torch.float16)
            payload["delta_e_bi"] = delta_e_bi.to(torch.float16)
            payload["semi_hard_global_idx"] = compute_semi_hard_negative_indices(delta_e_bi, gt_has_change, num_neg=32)
            del clip_model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    torch.save(payload, cache_path)
    return payload


@torch.no_grad()
def attach_or_load_pred_cd_cache(
    split_dir: str,
    base_cache: Dict[str, Any],
    cache_path: str,
    cd_ckpt: Optional[str] = None,
    cd_backbone: str = "mit_b2",
    batch_size: int = 32,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Attache les cartes de probabilité binaires prédites `cd_prob_u8` `[N, 1, 256, 256]` pour l'entraînement/inférence
    Student (`--binary_routing cd`), en chargeant STRICTEMENT un checkpoint binaire pré-entraîné par `models/lccc_cd.py`
    (ZÉRO entraînement implicite caché).
    """
    if (
        base_cache.get("cd_arch") == PRED_BINARY_CD_ARCH_TAG
        and bool(base_cache.get("has_pred_cd", False))
        and ("cd_prob_u8" in base_cache)
    ):
        return base_cache

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_cd_ckpt = cd_ckpt or os.path.join(
        os.path.dirname(os.path.abspath(cache_path)), DEFAULT_LCCC_BINARY_CD_CKPT_NAME
    )
    cd_model = load_lccc_cd_binary_strict(ckpt_path=resolved_cd_ckpt, backbone_name=cd_backbone, device=dev)

    fnames: List[str] = base_cache["fnames"]
    N = len(fnames)
    split_tag = os.path.basename(os.path.normpath(split_dir))
    gt_mask_u8: torch.Tensor = base_cache["gt_mask_u8"]
    gt_has_change: torch.Tensor = base_cache["gt_has_change"]

    eff_nw = int(num_workers) if (dev.type == "cuda" and N >= 16) else 0
    loader = DataLoader(
        _SplitRGBPairDataset(split_dir, fnames),
        batch_size=batch_size,
        shuffle=False,
        num_workers=eff_nw,
        pin_memory=(dev.type == "cuda"),
    )
    cd_tot_u8 = torch.empty((N, 1, 256, 256), dtype=torch.uint8)
    conf_bin = np.zeros((2, 2), dtype=np.int64)
    for idx_b, im1_b, im2_b in tqdm(loader, desc=f"[Binary-CD Pred Cache ({split_tag})]"):
        p_chg = predict_lccc_cd_binary_prob(
            cd_model, im1_b.to(dev, non_blocking=True), im2_b.to(dev, non_blocking=True)
        ).cpu()                                                                         # [B, 1, 256, 256]
        cd_tot_u8[idx_b] = (p_chg * 255.0).round().to(torch.uint8)
        pr_b = (p_chg[:, 0].numpy() > 0.5).astype(np.int64).reshape(-1)
        gt_b = (gt_mask_u8[idx_b, 0].numpy() > 127).astype(np.int64).reshape(-1)
        conf_bin += np.bincount(2 * gt_b + pr_b, minlength=4).reshape(2, 2)

    del cd_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    tn, fp, fn_c, tp = float(conf_bin[0, 0]), float(conf_bin[0, 1]), float(conf_bin[1, 0]), float(conf_bin[1, 1])
    iou_bg = (tn / max(tn + fp + fn_c, 1.0)) * 100.0
    iou_chg = (tp / max(tp + fp + fn_c, 1.0)) * 100.0
    miou_bin = 0.5 * (iou_bg + iou_chg)
    prec_c = (tp / max(tp + fp, 1.0)) * 100.0
    rec_c = (tp / max(tp + fn_c, 1.0)) * 100.0
    f1_c = (2.0 * prec_c * rec_c / max(prec_c + rec_c, 1e-6)) if (prec_c + rec_c) > 0 else 0.0

    pred_active = compute_cd_active_flags(cd_tot_u8)
    gt_list = gt_has_change.tolist()
    tp_r = sum(1 for p, g in zip(pred_active, gt_list) if p and g)
    tn_r = sum(1 for p, g in zip(pred_active, gt_list) if (not p) and (not g))
    fp_r = sum(1 for p, g in zip(pred_active, gt_list) if p and (not g))
    fn_r = sum(1 for p, g in zip(pred_active, gt_list) if (not p) and g)

    cd_bin_metrics = {
        "mIoU_bin": miou_bin,
        "mIoU_3cls": miou_bin,
        "IoU_bg": iou_bg,
        "IoU_change": iou_chg,
        "IoU_road": 0.0,
        "IoU_bldg": iou_chg,
        "F1_change": f1_c,
        "routing_acc_pct": float(tp_r + tn_r) * 100.0 / float(max(N, 1)),
        "routing_no_change_spec_pct": float(tn_r) * 100.0 / float(max(tn_r + fp_r, 1)),
        "routing_change_recall_pct": float(tp_r) * 100.0 / float(max(tp_r + fn_r, 1)),
    }
    print(
        f"[Binary-CD ({split_tag})] IoU_chg={iou_chg:.2f}% | mIoU_bin={miou_bin:.2f}% | F1={f1_c:.2f}% | "
        f"Routing Acc={cd_bin_metrics['routing_acc_pct']:.1f}% "
        f"(NoChg Spec={cd_bin_metrics['routing_no_change_spec_pct']:.1f}%, Chg Rec={cd_bin_metrics['routing_change_recall_pct']:.1f}%)"
    )

    updated = dict(base_cache)
    updated.update({
        "cd_arch": PRED_BINARY_CD_ARCH_TAG,
        "has_pred_cd": True,
        "cd_prob_u8": cd_tot_u8,
        "cd_3cls_metrics": cd_bin_metrics,
    })
    torch.save(updated, cache_path)
    return updated


def build_or_load_v10_split_cache(
    split_dir: str,
    cache_path: str,
    compute_clip_rewards: bool = True,
    need_pred_cd: bool = False,
    cd_ckpt: Optional[str] = None,
    cd_backbone: str = "mit_b2",
    clip_arch: str = "ViT-L-14",
    remoteclip_ckpt: Optional[str] = None,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
    **unused_kwargs,
) -> Dict[str, Any]:
    """Composition découplée : cache Teacher `M_GT` (`build_or_load_gt_teacher_cache`) + optionnellement Student `M_CD`."""
    payload = build_or_load_gt_teacher_cache(
        split_dir=split_dir,
        cache_path=cache_path,
        compute_clip_rewards=compute_clip_rewards,
        clip_arch=clip_arch,
        remoteclip_ckpt=remoteclip_ckpt,
        num_workers=num_workers,
        device=device,
    )
    if need_pred_cd:
        payload = attach_or_load_pred_cd_cache(
            split_dir=split_dir,
            base_cache=payload,
            cache_path=cache_path,
            cd_ckpt=cd_ckpt,
            cd_backbone=cd_backbone,
            num_workers=num_workers,
            device=device,
        )
    return payload


def _select_stratified_verification_indices(
    active_indices: List[int],
    cd_densities: np.ndarray,
    num_samples: int = 100,
    seed: int = 42,
) -> List[int]:
    if len(active_indices) <= num_samples:
        return list(active_indices)
    rng = np.random.RandomState(seed)
    q1, q2 = compute_empirical_tertiles(cd_densities, active_indices)
    low_l = [i for i in active_indices if cd_densities[i] <= q1]
    mid_l = [i for i in active_indices if q1 < cd_densities[i] <= q2]
    den_l = [i for i in active_indices if cd_densities[i] > q2]
    for lst in (low_l, mid_l, den_l):
        rng.shuffle(lst)

    q_base = num_samples // 3
    targets = [q_base, num_samples - 2 * q_base, q_base]
    chosen, leftovers = [], []
    for b_lst, tgt in zip((low_l, mid_l, den_l), targets):
        chosen.extend(b_lst[:tgt])
        leftovers.extend(b_lst[tgt:])
    if len(chosen) < num_samples and leftovers:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: num_samples - len(chosen)])
    return sorted(chosen[:num_samples])


def _audit_single_caption_stream(texts: List[str], buckets: List[str]) -> Dict[str, Any]:
    """Mesure la richesse sémantique, la fluidité, l'abstraction multi-échelle et l'absence de fuites négatives sur `S1`/`S2`."""
    n = max(len(texts), 1)
    lens = [len(t.split()) for t in texts]
    bigrams = [tuple(t.split()[i : i + 2]) for t in texts for i in range(max(0, len(t.split()) - 1))]
    d2 = len(set(bigrams)) / float(max(len(bigrams), 1))

    neg_leak = sum(
        1 for t in texts
        if re.search(r"\b(there are no|there is no|no completed|no paved|no visible|without any)\b", t)
    ) * 100.0 / n
    meta_fluff = sum(
        1 for t in texts
        if re.search(r"^(this is an? |the image shows |in this aerial )", t)
    ) * 100.0 / n
    spatial_pct = sum(
        1 for t in texts
        if re.search(r"\b(top|upper|bottom|lower|left|right|center|central|corner|corners|along|alongside|beside|bordering|lining|across)\b", t)
    ) * 100.0 / n
    ensemble_re = re.compile(r"\b(neighborhood|neighborhoods|rows?|cluster|clusters|subdivision|grid|block|blocks|complex|network)\b")
    ens_all = sum(1 for t in texts if ensemble_re.search(t)) * 100.0 / n
    den_txts = [t for t, b in zip(texts, buckets) if b == "dense"]
    low_txts = [t for t, b in zip(texts, buckets) if b == "low"]
    ens_dense = (sum(1 for t in den_txts if ensemble_re.search(t)) * 100.0 / len(den_txts)) if den_txts else 0.0
    ens_low = (sum(1 for t in low_txts if ensemble_re.search(t)) * 100.0 / len(low_txts)) if low_txts else 0.0
    cutoff_pct = sum(
        1 for t in texts
        if re.search(r"\b(with|and|or|in|on|of|to|the|a|an|including|through|from|near|by)\s+\.$", t)
    ) * 100.0 / n

    return {
        "avg_words": float(np.mean(lens)) if lens else 0.0,
        "distinct_2": float(d2),
        "spatial_pct": float(spatial_pct),
        "ensemble_all_pct": float(ens_all),
        "ensemble_low_pct": float(ens_low),
        "ensemble_dense_pct": float(ens_dense),
        "negation_leak_pct": float(neg_leak),
        "meta_preamble_pct": float(meta_fluff),
        "cutoff_pct": float(cutoff_pct),
    }


def _compute_verification_summary_stats(
    records_with_meta: List[Dict[str, Any]],
    split_name: str,
    cd_3cls_metrics: Optional[Dict[str, float]] = None,
    gt_refs_map: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    n = max(len(records_with_meta), 1)
    caps = [r["selected_caption"] for r in records_with_meta]
    s1_txts = [r.get("s1_caption") or r.get("t0_global", "") for r in records_with_meta]
    s2_txts = [r.get("s2_caption") or r.get("t1_global", "") for r in records_with_meta]
    b_list = [r.get("density_bucket", "mid") for r in records_with_meta]
    s1_audit = _audit_single_caption_stream(s1_txts, b_list)
    s2_audit = _audit_single_caption_stream(s2_txts, b_list)

    words_by_bucket: Dict[str, List[int]] = {"low": [], "mid": [], "dense": []}
    for r in records_with_meta:
        b_k = r.get("density_bucket", "mid")
        if b_k in words_by_bucket:
            words_by_bucket[b_k].append(len(r["selected_caption"].split()))

    w_lens = [len(c.split()) for c in caps]
    bigrams = [tuple(c.split()[i : i + 2]) for c in caps for i in range(max(0, len(c.split()) - 1))]
    distinct_2 = len(set(bigrams)) / float(max(len(bigrams), 1))

    sp_top = sum(1 for c in caps if re.search(r"\b(top|upper)\b", c)) * 100.0 / n
    sp_bot = sum(1 for c in caps if re.search(r"\b(bottom|lower)\b", c)) * 100.0 / n
    sp_lr = sum(1 for c in caps if re.search(r"\b(left|right)\b", c)) * 100.0 / n
    sp_wide = sum(1 for c in caps if re.search(r"\b(across|entire|throughout|diagonally|multiple|half|quarter)\b", c)) * 100.0 / n
    sp_rel = sum(1 for c in caps if re.search(r"\b(next|along|alongside|beside|adjacent|near|between|around|flanked)\b", c)) * 100.0 / n
    sp_center_only = sum(
        1 for c in caps
        if re.search(r"\b(in the center|at the center|in the middle|through the center)\b", c)
        and not re.search(r"\b(top|upper|bottom|lower|left|right|across|entire|diagonally)\b", c)
    ) * 100.0 / n
    sp_any_global = sum(
        1 for c in caps
        if re.search(r"\b(top|upper|bottom|lower|left|right|center|middle|corner|corners|across|entire|throughout|diagonally|half|quarter)\b", c)
    ) * 100.0 / n

    t0_rep = sum(1 for c in caps if re.search(r"\b(replac|cleared|over|where|previously|forest|woods|trees|vegetation|grass|bare|dirt|unpaved)\b", c)) * 100.0 / n
    struct_pct = sum(1 for c in caps if re.search(r"\bstructures?\b", c)) * 100.0 / n
    walls_pct = sum(1 for c in caps if re.search(r"\b(walls?|facades?|sidings?)\b", c)) * 100.0 / n
    became_pct = sum(1 for c in caps if re.search(r"\bbecame\b", c)) * 100.0 / n
    road_mention_pct = sum(1 for c in caps if re.search(r"\b(roads?|lanes?|streets?|paved|avenue|highway|parking)\b", c)) * 100.0 / n

    txt_wins = sum(1 for r in records_with_meta if str(r.get("selected_source", "")).startswith("TXT")) * 100.0 / n
    full_wins = sum(1 for r in records_with_meta if str(r.get("selected_source", "")).startswith("VIS_FULL")) * 100.0 / n
    fgvp_wins = sum(1 for r in records_with_meta if str(r.get("selected_source", "")) == "VIS_FGVP_G0") * 100.0 / n
    vis_wins = 100.0 - txt_wins
    multi_pct = sum(1 for r in records_with_meta if bool(r.get("is_multi_change", False))) * 100.0 / n
    win_cands = [r["candidates"][r["best_idx"]] for r in records_with_meta if r.get("candidates")]

    stats: Dict[str, Any] = {
        "split_name": split_name,
        "num_samples": len(records_with_meta),
        "num_change_samples": len(records_with_meta),
        "num_no_change_samples": 0,
        "multi_change_pct": float(multi_pct),
        "cd_3cls_metrics": cd_3cls_metrics or {},
        "no_change_specificity_pct": float((cd_3cls_metrics or {}).get("routing_no_change_spec_pct", 100.0)),
        "change_false_no_change_pct": float(100.0 - (cd_3cls_metrics or {}).get("routing_change_recall_pct", 100.0)),
        "txt_win_pct": float(txt_wins),
        "vis_win_pct": float(vis_wins),
        "full_win_pct": float(full_wins),
        "fgvp_win_pct": float(fgvp_wins),
        "macro_win_pct": float(full_wins),
        "salient_win_pct": float(fgvp_wins),
        "direct_focus_win_pct": float(txt_wins),
        "mean_pmi_cf": float(np.mean([c.get("pmi_cf", 0.0) for c in win_cands])) if win_cands else 0.0,
        "mean_margin": float(np.mean([c.get("margin", 0.0) for c in win_cands])) if win_cands else 0.0,
        "mean_s_pos": float(np.mean([c.get("s_pos", 0.0) for c in win_cands])) if win_cands else 0.0,
        "mean_s_mbr": float(np.mean([c.get("s_mbr", 1.0) for c in win_cands])) if win_cands else 1.0,
        "kept_pct": 100.0,
        "mean_weight": 1.0,
        "unique_captions": len(set(caps)),
        "distinct_2": float(distinct_2),
        "structure_word_pct": float(struct_pct),
        "walls_word_pct": float(walls_pct),
        "became_word_pct": float(became_pct),
        "road_mention_pct": float(road_mention_pct),
        "t0_replacement_mention_pct": float(t0_rep),
        "avg_words_all": float(np.mean(w_lens)) if w_lens else 0.0,
        "avg_words_low": float(np.mean(words_by_bucket["low"])) if words_by_bucket["low"] else 0.0,
        "avg_words_mid": float(np.mean(words_by_bucket["mid"])) if words_by_bucket["mid"] else 0.0,
        "avg_words_dense": float(np.mean(words_by_bucket["dense"])) if words_by_bucket["dense"] else 0.0,
        "spatial_mention_pct": {
            "any_global": float(sp_any_global),
            "top_upper": float(sp_top),
            "bottom_lower": float(sp_bot),
            "left_right": float(sp_lr),
            "neighbor_rel": float(sp_rel),
            "scene_wide": float(sp_wide),
            "center_only": float(sp_center_only),
        },
        "s1_audit": s1_audit,
        "s2_audit": s2_audit,
    }

    if gt_refs_map:
        hyps, refs, full_hyps, fgvp_hyps, txt_hyps, oracle_hyps = [], [], [], [], [], []
        for r in records_with_meta:
            rf = gt_refs_map.get(r["fname"]) or gt_refs_map.get(r["sample_id"])
            if rf:
                hyps.append(r["selected_caption"])
                refs.append(rf)
                cands_r = r.get("candidates", [])
                c_full = next(
                    (c["caption"] for c in cands_r if c.get("source") in ("VIS_FULL_G0", "VIS_MACRO_G0")),
                    cands_r[0]["caption"] if cands_r else r["selected_caption"],
                )
                c_fgvp = next((c["caption"] for c in cands_r if c.get("source") in ("VIS_FGVP_G0", "VIS_SALIENT_G0")), c_full)
                c_txt = next((c["caption"] for c in cands_r if str(c.get("source", "")).startswith("TXT")), c_full)
                full_hyps.append(c_full)
                fgvp_hyps.append(c_fgvp)
                txt_hyps.append(c_txt)
                if len(cands_r) > 1:
                    best_m = -1.0
                    best_c = r["selected_caption"]
                    for c_it in cands_r:
                        m_one = float(compute_caption_metrics([rf], [c_it["caption"]]).get("METEOR", 0.0))
                        if m_one > best_m:
                            best_m = m_one
                            best_c = c_it["caption"]
                    oracle_hyps.append(best_c)
                else:
                    oracle_hyps.append(r["selected_caption"])
        if len(hyps) >= 5:
            nlp_m = compute_caption_metrics(refs, hyps)
            for mk in ("Bleu_1", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"):
                if mk in nlp_m:
                    stats[mk] = float(nlp_m[mk])
            stats["full_METEOR"] = float(compute_caption_metrics(refs, full_hyps).get("METEOR", 0.0))
            stats["fgvp_METEOR"] = float(compute_caption_metrics(refs, fgvp_hyps).get("METEOR", 0.0))
            stats["txt_METEOR"] = float(compute_caption_metrics(refs, txt_hyps).get("METEOR", 0.0))
            stats["vis_t0_METEOR"] = stats["full_METEOR"]
            stats["macro_METEOR"] = stats["full_METEOR"]
            stats["direct_METEOR"] = stats["txt_METEOR"]
            stats["oracle_METEOR"] = float(compute_caption_metrics(refs, oracle_hyps).get("METEOR", 0.0))
    return stats


@torch.no_grad()
def run_100_sample_visual_verification(
    p1: Qwen3VLTriHeadV10Player1,
    scorer: PureContrastiveScorer,
    split_dir: str,
    split_cache: Dict[str, Any],
    verify_out_dir: str,
    captions_map: Optional[Dict[str, List[str]]] = None,
    num_samples: int = 100,
    distill_batch_size: int = 8,
    num_txt_candidates: int = 0,
    num_vis_candidates: int = 3,
    sample_temp: float = 0.60,
    seed: int = 42,
    **unused_kwargs,
) -> Dict[str, Any]:
    os.makedirs(verify_out_dir, exist_ok=True)
    for sub in ("low", "mid", "dense"):
        sub_p = os.path.join(verify_out_dir, "visualizations", sub)
        os.makedirs(sub_p, exist_ok=True)
        for old_fn in os.listdir(sub_p):
            if old_fn.endswith(".png"):
                os.remove(os.path.join(sub_p, old_fn))

    fnames: List[str] = split_cache["fnames"]
    gt_mask_u8 = split_cache["gt_mask_u8"]                                              # [N, 1, 256, 256] Privileged Binary GT
    has_pred_cd = bool(split_cache.get("has_pred_cd", False))
    cd_tot_u8 = split_cache["cd_prob_u8"] if has_pred_cd else gt_mask_u8                # [N, 1, 256, 256] Pred Binary CD (vis only)
    gt_dens_arr = compute_cd_map_density(gt_mask_u8)
    semi_all = split_cache["semi_hard_global_idx"].long()
    semi_ok = (semi_all >= 0).all(dim=-1).tolist()

    # Option C : le Teacher utilise toujours le masque binaire GT pour créer/auditer `C*` (`0 %` classe, `0 %` bruit CD)
    active_pool = [i for i, (flg, sk) in enumerate(zip(split_cache["gt_has_change"].tolist(), semi_ok)) if flg and sk]

    q1_d, q2_d = compute_empirical_tertiles(gt_dens_arr, active_pool)
    chosen_idx = _select_stratified_verification_indices(
        active_indices=active_pool, cd_densities=gt_dens_arr, num_samples=num_samples, seed=seed
    )
    split_name = os.path.basename(os.path.normpath(split_dir))
    t_name = os.path.basename(str(getattr(p1, "qwen_model_name", "Qwen3-VL-8B-Instruct"))).lower()
    print(
        f"\n=== [V10 Option-C Teacher ({t_name} | 3B Bi-Temp Groups -> 3x3 Locus -> 3-Angle T=0 Trio + MBR) Verify] "
        f"{len(chosen_idx)} paires sur '{split_name}' ==="
    )

    dir_a, dir_b = os.path.join(split_dir, "A"), os.path.join(split_dir, "B")
    dev = p1.device
    delta_bi = get_biscale_clip_tensor(split_cache)

    all_records: List[Dict[str, Any]] = []
    for s in tqdm(range(0, len(chosen_idx), distill_batch_size), desc="[V10 Option-C Binary M_GT Teacher Verify 100]"):
        batch_g_idx = chosen_idx[s : s + distill_batch_size]
        im1_l, im2_l, im1_t, im2_t = _load_rgb_pair_batch(dir_a, dir_b, fnames, batch_g_idx, dev)
        idx_t = torch.tensor(batch_g_idx, dtype=torch.long)
        m_gt_cpu = gt_mask_u8[idx_t].float() / 255.0                                    # [B, 1, 256, 256] Binary GT
        m_gt_dev = m_gt_cpu.to(dev)
        m_pred_cpu = cd_tot_u8[idx_t].float() / 255.0                                   # [B, 1, 256, 256] Pred Binary CD

        batch_recs = run_decomposed_distillation_batch(
            p1=p1,
            scorer=scorer,
            im1_b=im1_t,
            im2_b=im2_t,
            pos_glob_b=delta_bi[idx_t],
            neg_semi_glob_b=delta_bi[semi_all[idx_t].clamp(min=0)],
            m_cd_b=m_gt_dev,
            num_txt_candidates=num_txt_candidates,
            num_vis_candidates=num_vis_candidates,
            sample_temp=sample_temp,
            forbid_no_change=True,
        )

        for b_loc, rec in enumerate(batch_recs):
            gi = batch_g_idx[b_loc]
            fn = fnames[gi]
            stem = os.path.splitext(fn)[0]
            cd_d = float(gt_dens_arr[gi])
            b_dir = "low" if cd_d <= q1_d else ("mid" if cd_d <= q2_d else "dense")

            rec["density_bucket"] = b_dir
            rec["cd_density"] = cd_d
            rec["teacher_uses_gt_mask"] = True
            rec["has_pred_cd"] = has_pred_cd

            gt_refs = (captions_map.get(fn) or captions_map.get(stem) or [""]) if captions_map else [""]
            gt_ref_0 = gt_refs[0] if gt_refs else ""

            strip_np = create_v10_distill_verification_strip(
                im1=im1_l[b_loc],
                im2=im2_l[b_loc],
                mask_cd_prob=m_gt_cpu[b_loc],
                mask_gt=(m_pred_cpu[b_loc] if has_pred_cd else m_gt_cpu[b_loc]),
                distill_record=rec,
                gt_caption=gt_ref_0,
                sample_id=stem,
            )
            out_png = os.path.join(verify_out_dir, "visualizations", b_dir, f"{stem}.png")
            Image.fromarray(strip_np).save(out_png)

            rec.update({"global_idx": int(gi), "fname": fn, "sample_id": stem, "gt_reference_only": gt_ref_0, "plot_path": out_png})
            all_records.append(rec)

    summary_stats = _compute_verification_summary_stats(
        all_records,
        split_name=split_name,
        cd_3cls_metrics=split_cache.get("cd_3cls_metrics", {}),
        gt_refs_map=captions_map,
    )
    overview_np = create_v10_verification_overview_panel(summary_stats)
    overview_path = os.path.join(verify_out_dir, "verification_overview.png")
    Image.fromarray(overview_np).save(overview_path)

    report_path = os.path.join(verify_out_dir, "verification_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_stats, "samples": all_records}, f, indent=2, ensure_ascii=False)

    cd_m = summary_stats.get("cd_3cls_metrics", {})
    sp_m = summary_stats["spatial_mention_pct"]
    s1_a = summary_stats["s1_audit"]
    s2_a = summary_stats["s2_audit"]
    summary_lines = [
        "==========================================================================================",
        f"  V10 OPTION-C (PRIVILEGED BINARY M_GT TEACHER / DENOISING BINARY-CD STUDENT) — n={len(all_records)}",
        "==========================================================================================",
        f"  Overview Infographic : {overview_path}",
        f"  Visual Strips        : {os.path.join(verify_out_dir, 'visualizations')} (low / mid / dense tertiles)",
        f"  Binary-CD (0% Cls)   : mIoU={cd_m.get('mIoU_bin', cd_m.get('mIoU_3cls', 100.0)):.2f}% | ChangeIoU={cd_m.get('IoU_change', 100.0):.1f}% | F1={cd_m.get('F1_change', 100.0):.1f}% | BgIoU={cd_m.get('IoU_bg', 100.0):.1f}% | HasPredCD={has_pred_cd}",
        f"  Binary Routing (0-th): Acc={cd_m.get('routing_acc_pct', 100.0):.1f}% | No-Change Spec={cd_m.get('routing_no_change_spec_pct', 100.0):.1f}% | Change Recall={cd_m.get('routing_change_recall_pct', 100.0):.1f}%",
        f"  Delta_g (Raw Crop)   : Words={s1_a['avg_words']:.1f}w | Dist-2={s1_a['distinct_2']:.4f} | CropLocLeak={s1_a['spatial_pct']:.0f}% | Ensemble(Low/Dense)={s1_a['ensemble_low_pct']:.0f}%/{s1_a['ensemble_dense_pct']:.0f}% | NegLeak={s1_a['negation_leak_pct']:.0f}% | Cutoff={s1_a['cutoff_pct']:.0f}%",
        f"  Delta_g + 3x3 Locus  : Words={s2_a['avg_words']:.1f}w | Dist-2={s2_a['distinct_2']:.4f} | Spatial={s2_a['spatial_pct']:.0f}% | Ensemble(Low/Dense)={s2_a['ensemble_low_pct']:.0f}%/{s2_a['ensemble_dense_pct']:.0f}%",
        f"  Merge Trio (T=0)     : Full_512={summary_stats.get('full_win_pct', 0.0):.1f}% | FGVP_512={summary_stats.get('fgvp_win_pct', 0.0):.1f}% | Txt_Only={summary_stats.get('txt_win_pct', 0.0):.1f}% | PMI_bal={summary_stats.get('mean_pmi_cf', 0.0):+.3f} | CLIP={summary_stats['mean_margin']:+.4f} | MBR={summary_stats.get('mean_s_mbr', 1.0):.3f}",
        f"  Active Diversity     : Unique={summary_stats['unique_captions']}/{summary_stats['num_samples']} | Distinct-2={summary_stats['distinct_2']:.4f} | Road={summary_stats['road_mention_pct']:.1f}% | 'structure'={summary_stats['structure_word_pct']:.1f}% | 'walls'={summary_stats.get('walls_word_pct', 0.0):.1f}% | 'became'={summary_stats.get('became_word_pct', 0.0):.1f}%",
        f"  Adaptive Word Length : All={summary_stats['avg_words_all']:.1f}w | Low={summary_stats['avg_words_low']:.1f}w | Mid={summary_stats['avg_words_mid']:.1f}w | Dense={summary_stats['avg_words_dense']:.1f}w",
        f"  Spatial Retention    : AnyGlobal={sp_m.get('any_global', 0.0):.1f}% | Top={sp_m['top_upper']:.1f}% | Bot={sp_m['bottom_lower']:.1f}% | L/R={sp_m['left_right']:.1f}% | Wide={sp_m['scene_wide']:.1f}% | Rel={sp_m['neighbor_rel']:.1f}%",
    ]
    if "METEOR" in summary_stats:
        summary_lines.append(
            f"  Teacher Change-Only  : METEOR={summary_stats['METEOR']*100:.2f}% | CIDEr={summary_stats.get('CIDEr',0)*100:.2f}% | Bleu_4={summary_stats.get('Bleu_4',0)*100:.2f}% | ROUGE_L={summary_stats.get('ROUGE_L',0)*100:.2f}%"
        )
        summary_lines.append(
            f"  Selector Audit (0%GT): J_mbr={summary_stats['METEOR']*100:.2f}% | Full_512={summary_stats.get('full_METEOR',0)*100:.2f}% | FGVP_512={summary_stats.get('fgvp_METEOR',0)*100:.2f}% | Txt_Only={summary_stats.get('txt_METEOR',0)*100:.2f}% | Oracle_K={summary_stats.get('oracle_METEOR',0)*100:.2f}%"
        )
    summary_lines.append("==========================================================================================")
    summary_txt = "\n".join(summary_lines)
    with open(os.path.join(verify_out_dir, "verification_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_txt + "\n")
    print(summary_txt)
    return {"summary": summary_stats, "overview_path": overview_path, "report_path": report_path}


def make_v10_distill_arch_tag(
    teacher_model_name: str,
    num_txt_candidates: int = 0,
    num_vis_candidates: int = 2,
    suffix: str = "",
) -> str:
    t_slug = os.path.basename(str(teacher_model_name).rstrip("/")).lower().replace("-", "_")
    base = f"v10_optc_d4s32m_sig32_perm_{t_slug}_{num_txt_candidates}txt_{num_vis_candidates}vis"
    return f"{base}_{suffix}" if suffix else base


@torch.no_grad()
def build_or_load_v10_distill_targets(
    p1: Qwen3VLTriHeadV10Player1,
    scorer: PureContrastiveScorer,
    train_dir: str,
    train_cache: Dict[str, Any],
    distill_cache_path: str,
    distill_batch_size: int = 8,
    num_txt_candidates: int = 0,
    num_vis_candidates: int = 2,
    sample_temp: float = 0.60,
    checkpoint_every: int = 240,
    subset_indices: Optional[List[int]] = None,
    arch_suffix: str = "",
    **unused_kwargs,
) -> Dict[str, Any]:
    """
    Option C (*Privileged Binary-GT Asymmetric Teacher*) :
    Crée les cibles texte propres `C*` EXCLUSIVEMENT avec le Teacher (`Qwen3-VL-8B-Instruct` par défaut) et
    le masque binaire GT `gt_mask_u8` (`0 %` classe, `0 %` texte humain GT), avec sauvegarde incrémentale `.partial`.
    """
    fnames: List[str] = train_cache["fnames"]
    t_model_str = str(getattr(p1, "qwen_model_name", "Qwen/Qwen3-VL-8B-Instruct"))
    arch_tag = make_v10_distill_arch_tag(t_model_str, num_txt_candidates, num_vis_candidates, suffix=arch_suffix)
    if os.path.isfile(distill_cache_path):
        cached = torch.load(distill_cache_path, map_location="cpu")
        if cached.get("arch") == arch_tag and cached.get("fnames") == fnames:
            n_act = int((cached["distilled_weights"] > 0).sum().item())
            print(f"[V10 Option-C GT-Binary Distill HIT] '{distill_cache_path}' ({n_act} cibles actives) -> prêt.")
            return cached

    os.makedirs(os.path.dirname(os.path.abspath(distill_cache_path)), exist_ok=True)
    partial_path = distill_cache_path + ".partial"
    N = len(fnames)
    gt_mask_all = train_cache["gt_mask_u8"]                                             # [N, 1, 256, 256] Strict Binary GT
    semi_all = train_cache["semi_hard_global_idx"].long()

    if subset_indices is not None:
        target_indices = [int(i) for i in subset_indices]
    else:
        raw_flags = train_cache["gt_has_change"].tolist()
        target_indices = [i for i, flg in enumerate(raw_flags) if flg and bool((semi_all[i] >= 0).all().item())]

    captions_all: List[str] = ["there is no change ."] * N
    weights_all = torch.zeros(N, dtype=torch.float32)
    done_set = set()

    if os.path.isfile(partial_path):
        part = torch.load(partial_path, map_location="cpu")
        if part.get("arch") == arch_tag and part.get("fnames") == fnames:
            captions_all = list(part["distilled_captions"])
            weights_all = part["distilled_weights"].clone()
            done_set = set(int(x) for x in part.get("done_indices", []))
            print(f"[V10 Option-C Distill Resume] Reprise ({len(done_set)}/{len(target_indices)}).")

    todo_indices = [i for i in target_indices if i not in done_set]
    dir_a, dir_b = os.path.join(train_dir, "A"), os.path.join(train_dir, "B")
    dev = p1.device
    delta_bi = get_biscale_clip_tensor(train_cache)

    processed = 0
    for s in tqdm(range(0, len(todo_indices), distill_batch_size), desc="[V10 Option-C Binary M_GT Teacher Distill]"):
        batch_g_idx = todo_indices[s : s + distill_batch_size]
        _, _, im1_t, im2_t = _load_rgb_pair_batch(dir_a, dir_b, fnames, batch_g_idx, dev)
        idx_t = torch.tensor(batch_g_idx, dtype=torch.long)
        m_gt_t = (gt_mask_all[idx_t].float() / 255.0).to(dev)                           # [B, 1, 256, 256] Binary GT

        recs = run_decomposed_distillation_batch(
            p1=p1,
            scorer=scorer,
            im1_b=im1_t,
            im2_b=im2_t,
            pos_glob_b=delta_bi[idx_t],
            neg_semi_glob_b=delta_bi[semi_all[idx_t].clamp(min=0)],
            m_cd_b=m_gt_t,
            num_txt_candidates=num_txt_candidates,
            num_vis_candidates=num_vis_candidates,
            sample_temp=sample_temp,
            forbid_no_change=True,
        )
        for b_loc, rec in enumerate(recs):
            gi = batch_g_idx[b_loc]
            captions_all[gi] = rec["selected_caption"]
            weights_all[gi] = 1.0
            done_set.add(int(gi))

        processed += len(batch_g_idx)
        if processed >= checkpoint_every:
            torch.save(
                {
                    "arch": arch_tag,
                    "fnames": fnames,
                    "distilled_captions": captions_all,
                    "distilled_weights": weights_all,
                    "done_indices": sorted(done_set),
                },
                partial_path,
            )
            processed = 0

    final_payload: Dict[str, Any] = {
        "arch": arch_tag,
        "fnames": fnames,
        "indices": target_indices,
        "distilled_captions": captions_all,
        "distilled_weights": weights_all,
    }
    torch.save(final_payload, distill_cache_path)
    if os.path.isfile(partial_path):
        os.remove(partial_path)
    return final_payload
