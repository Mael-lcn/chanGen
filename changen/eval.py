import argparse
from datetime import datetime
import json
import logging
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import sys
from typing import Any, Dict, List, Optional
import warnings

warnings.filterwarnings("ignore", message=".*processor_kwargs.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from changen.datasets import LEVIRMCIEvalDataset, load_ground_truth_captions
from changen.metrics import compute_caption_metrics, compute_cd_metrics
from changen.models.trihead_vlm import Qwen3VLTriHeadModel
from changen.paths import resolve_default_path
from changen.precompute import (
    build_or_load_v10_split_cache,
    compute_cd_active_flags,
    is_no_change_utterance,
)
from changen.visualization import create_v10_white_eval_strip


def compute_subset_metrics(
    subset_name: str,
    preds_bin: List[np.ndarray],
    gts_bin: List[np.ndarray],
    hypotheses: List[str],
    references: List[List[str]],
    cider_idf_refs: Optional[List[List[str]]] = None,
) -> Dict[str, Any]:
    n_samples = len(preds_bin)
    if n_samples == 0:
        return {"count": 0}

    cd_m = compute_cd_metrics(preds_bin, gts_bin)
    nlp = compute_caption_metrics(references, hypotheses, cider_idf_refs=cider_idf_refs) if hypotheses else {}

    pred_change_ratios = [float(p.mean()) for p in preds_bin]
    gt_change_ratios = [float(g.mean()) for g in gts_bin]

    no_chg_exact = 0
    for h in hypotheses:
        h_clean = h.lower().strip()
        if (
            "no change" in h_clean
            or "nothing has changed" in h_clean
            or "no difference" in h_clean
            or "remain unchanged" in h_clean
            or "remains unchanged" in h_clean
            or "same as before" in h_clean
            or "seem identical" in h_clean
            or h_clean.startswith("there is no ")
        ):
            no_chg_exact += 1
    no_change_acc = (no_chg_exact / max(len(hypotheses), 1)) * 100.0

    cd_dict = {
        "mIoU": round(cd_m["mIoU"] * 100, 2),
        "IoU_change": round(cd_m["IoU_change"] * 100, 2),
        "IoU_no_change": round(cd_m["IoU_no_change"] * 100, 2),
        "F1": round(cd_m["F1"] * 100, 2),
        "Precision": round(cd_m["Precision"] * 100, 2),
        "Recall": round(cd_m["Recall"] * 100, 2),
        "OA": round(cd_m["OA"] * 100, 2),
        "pred_mask_density_pct": round(float(np.mean(pred_change_ratios)) * 100, 3),
        "gt_mask_density_pct": round(float(np.mean(gt_change_ratios)) * 100, 3),
    }
    return {
        "subset": subset_name,
        "count": n_samples,
        "cd_p1": cd_dict,
        "nlp": {
            "Bleu_1": round(nlp.get("Bleu_1", 0.0) * 100, 2),
            "Bleu_2": round(nlp.get("Bleu_2", 0.0) * 100, 2),
            "Bleu_3": round(nlp.get("Bleu_3", 0.0) * 100, 2),
            "Bleu_4": round(nlp.get("Bleu_4", 0.0) * 100, 2),
            "METEOR": round(nlp.get("METEOR", 0.0) * 100, 2),
            "ROUGE_L": round(nlp.get("ROUGE_L", 0.0) * 100, 2),
            "CIDEr": round(nlp.get("CIDEr", 0.0) * 100, 2),
            "S_m_star": round(nlp.get("S_m*", 0.0) * 100, 2),
            "no_change_utterance_rate_pct": round(no_change_acc, 2),
        },
    }


def format_ascii_report(global_m: Dict[str, Any], chg_m: Dict[str, Any], nochg_m: Dict[str, Any], meta: Dict[str, Any]) -> str:
    def row(label: str, g_val: Any, c_val: Any, nc_val: Any, fmt: str = "{:.2f}%") -> str:
        def _f(v: Any) -> str:
            if v is None or v == "N/A":
                return "N/A"
            return fmt.format(v) if isinstance(v, (int, float)) else str(v)

        return f"  {label:<28} | {_f(g_val):>16} | {_f(c_val):>16} | {_f(nc_val):>16}"

    lines = [
        "=" * 96,
        "   RAPPORT D'ÉVALUATION : CHANGEN (BINARY-CD + TRI-HEAD QWEN3-VL 0-GT-TEXT DISTILLATION)",
        "=" * 96,
        f"  Date                 : {meta['timestamp']}",
        f"  Dataset              : {meta['data_folder']} ({meta['total_samples']} paires)",
        f"  Checkpoint Student   : {meta['checkpoint_p1']}",
        f"  Modèle VLM           : {meta['qwen_model']} (Routing='{meta['binary_routing']}', Beams={meta['num_beams']})",
        f"  Dossier Output       : {meta['output_dir']}",
        "-" * 96,
        f"  {'Métrique':<28} | {'Global (All)':>16} | {'Change-Only':>16} | {'No-Change':>16}",
        f"  {'Nombre de paires':<28} | {global_m.get('count', 0):>16} | {chg_m.get('count', 0):>16} | {nochg_m.get('count', 0):>16}",
        "-" * 96,
        "[TÂCHE 1 : BINARY CHANGE DETECTION (0% CLASSE, 0% TEXTE)]",
        row("  mIoU Global", global_m["cd_p1"]["mIoU"], chg_m.get("cd_p1", {}).get("mIoU"), nochg_m.get("cd_p1", {}).get("mIoU")),
        row("  IoU (Changement)", global_m["cd_p1"]["IoU_change"], chg_m.get("cd_p1", {}).get("IoU_change"), "N/A"),
        row("  IoU (Fond Statique)", global_m["cd_p1"]["IoU_no_change"], chg_m.get("cd_p1", {}).get("IoU_no_change"), nochg_m.get("cd_p1", {}).get("IoU_no_change")),
        row("  F1-Score (Changement)", global_m["cd_p1"]["F1"], chg_m.get("cd_p1", {}).get("F1"), "N/A"),
        row("  Précision (Changement)", global_m["cd_p1"]["Precision"], chg_m.get("cd_p1", {}).get("Precision"), "N/A"),
        row("  Rappel / Recall (Chg)", global_m["cd_p1"]["Recall"], chg_m.get("cd_p1", {}).get("Recall"), "N/A"),
        row("  Overall Accuracy (OA)", global_m["cd_p1"]["OA"], chg_m.get("cd_p1", {}).get("OA"), nochg_m.get("cd_p1", {}).get("OA")),
        row("  Densité Masque Prédit", global_m["cd_p1"]["pred_mask_density_pct"], chg_m.get("cd_p1", {}).get("pred_mask_density_pct"), nochg_m.get("cd_p1", {}).get("pred_mask_density_pct")),
        "-" * 96,
        "[TÂCHE 2 : CHANGE CAPTIONING — QWEN3-VL TRI-HEAD STUDENT]",
        row("  BLEU-1", global_m["nlp"]["Bleu_1"], chg_m.get("nlp", {}).get("Bleu_1"), nochg_m.get("nlp", {}).get("Bleu_1")),
        row("  BLEU-2", global_m["nlp"]["Bleu_2"], chg_m.get("nlp", {}).get("Bleu_2"), nochg_m.get("nlp", {}).get("Bleu_2")),
        row("  BLEU-3", global_m["nlp"]["Bleu_3"], chg_m.get("nlp", {}).get("Bleu_3"), nochg_m.get("nlp", {}).get("Bleu_3")),
        row("  BLEU-4", global_m["nlp"]["Bleu_4"], chg_m.get("nlp", {}).get("Bleu_4"), nochg_m.get("nlp", {}).get("Bleu_4")),
        row("  METEOR", global_m["nlp"]["METEOR"], chg_m.get("nlp", {}).get("METEOR"), nochg_m.get("nlp", {}).get("METEOR")),
        row("  ROUGE-L", global_m["nlp"]["ROUGE_L"], chg_m.get("nlp", {}).get("ROUGE_L"), nochg_m.get("nlp", {}).get("ROUGE_L")),
        row("  CIDEr-D", global_m["nlp"]["CIDEr"], chg_m.get("nlp", {}).get("CIDEr"), nochg_m.get("nlp", {}).get("CIDEr")),
        row("  S_m* (Moyenne Officielle)", global_m["nlp"]["S_m_star"], chg_m.get("nlp", {}).get("S_m_star"), nochg_m.get("nlp", {}).get("S_m_star")),
        row("  Taux réponse 'no change'", global_m["nlp"]["no_change_utterance_rate_pct"], chg_m.get("nlp", {}).get("no_change_utterance_rate_pct"), nochg_m.get("nlp", {}).get("no_change_utterance_rate_pct")),
        "=" * 96,
    ]
    return "\n".join(lines)


def _build_subset_wandb_payload(eval_results: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    chg = eval_results["change_only"]
    nc = eval_results["no_change"]
    glob = eval_results["global"]

    if int(chg.get("count", 0)) > 0:
        cd_c = chg["cd_p1"]
        nlp_c = chg["nlp"]
        payload.update({
            "1_CD_ChangeOnly/eval_mIoU": float(cd_c["mIoU"]) / 100.0,
            "1_CD_ChangeOnly/eval_IoU_change": float(cd_c["IoU_change"]) / 100.0,
            "1_CD_ChangeOnly/eval_F1": float(cd_c["F1"]) / 100.0,
            "1_CD_ChangeOnly/eval_Precision": float(cd_c["Precision"]) / 100.0,
            "1_CD_ChangeOnly/eval_Recall": float(cd_c["Recall"]) / 100.0,
            "4_NLP_ChangeOnly/eval_Bleu_1": float(nlp_c["Bleu_1"]) / 100.0,
            "4_NLP_ChangeOnly/eval_Bleu_2": float(nlp_c["Bleu_2"]) / 100.0,
            "4_NLP_ChangeOnly/eval_Bleu_3": float(nlp_c["Bleu_3"]) / 100.0,
            "4_NLP_ChangeOnly/eval_Bleu_4": float(nlp_c["Bleu_4"]) / 100.0,
            "4_NLP_ChangeOnly/eval_METEOR": float(nlp_c["METEOR"]) / 100.0,
            "4_NLP_ChangeOnly/eval_ROUGE_L": float(nlp_c["ROUGE_L"]) / 100.0,
            "4_NLP_ChangeOnly/eval_CIDEr": float(nlp_c["CIDEr"]) / 100.0,
            "4_NLP_ChangeOnly/eval_S_m*": float(nlp_c["S_m_star"]) / 100.0,
            "4_NLP_ChangeOnly/eval_no_change_utterance_pct": float(nlp_c["no_change_utterance_rate_pct"]),
        })

    if int(nc.get("count", 0)) > 0:
        nlp_nc = nc["nlp"]
        payload.update({
            "4_NLP_NoChange/eval_Bleu_4": float(nlp_nc["Bleu_4"]) / 100.0,
            "4_NLP_NoChange/eval_METEOR": float(nlp_nc["METEOR"]) / 100.0,
            "4_NLP_NoChange/eval_ROUGE_L": float(nlp_nc["ROUGE_L"]) / 100.0,
            "4_NLP_NoChange/eval_CIDEr": float(nlp_nc["CIDEr"]) / 100.0,
            "4_NLP_NoChange/eval_S_m*": float(nlp_nc["S_m_star"]) / 100.0,
            "4_NLP_NoChange/eval_no_change_recall_pct": float(nlp_nc["no_change_utterance_rate_pct"]),
        })

    payload["4_NLP/eval_Bleu_1"] = float(glob["nlp"]["Bleu_1"]) / 100.0
    payload["4_NLP/eval_no_change_utterance_pct"] = float(glob["nlp"]["no_change_utterance_rate_pct"])
    return payload


def _run_and_extract_semantic_wandb_payload(
    predictions_json: str,
    images_dir: str,
    semantic_out_dir: str,
    clip_arch: str = "ViT-L-14",
    remoteclip_ckpt: Optional[str] = None,
    with_wandb_images: bool = True,
) -> Dict[str, Any]:
    from changen import semantic_analysis as acs

    os.makedirs(semantic_out_dir, exist_ok=True)
    sem_argv = [
        "semantic_analysis.py",
        "--predictions_json", predictions_json,
        "--images_dir", images_dir,
        "--output_dir", semantic_out_dir,
        "--clip_model", clip_arch,
    ]
    if remoteclip_ckpt:
        sem_argv.extend(["--remoteclip_ckpt", remoteclip_ckpt])

    saved_argv = list(sys.argv)
    try:
        sys.argv = sem_argv
        acs.main()
    finally:
        sys.argv = saved_argv

    tag = os.path.basename(os.path.dirname(os.path.abspath(predictions_json)))
    report_path = os.path.join(semantic_out_dir, f"semantic_analysis_{tag}.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"[ERREUR FATALE Semantics] Rapport sémantique introuvable : '{report_path}'")

    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    rc = rep["axe1_2_remoteclip"]
    g = rc["grounding"]
    sp = rc["spread"]
    tx = rep["axe3_taxonomy_and_richness"]
    pr = tx["pred"]
    gt_m = tx["gt_levir_mean5"]
    nc_aud = rep["axe4_no_change_audit"]
    rp_rec = g["retrieval_pred"]["recalls_pct"]

    wb_sem: Dict[str, Any] = {
        "5_Semantics_Grounding/s_dir_pred_mean": float(g["s_dir_pred_mean"]),
        "5_Semantics_Grounding/s_dir_mismatch_0gt": float(g["s_dir_mismatch_mean"]),
        "5_Semantics_Grounding/s_dir_margin_0gt": float(g["s_dir_margin_0gt"]),
        "5_Semantics_Grounding/s_dir_gt_mean": float(g["s_dir_gt_mean"]),
        "5_Semantics_Grounding/win_rate_vs_gt_pct": float(g["win_rate_vs_gt_pct"]),
        "5_Semantics_Grounding/temporal_dir_acc_pred_pct": float(g["temporal_dir_acc_pred_pct"]),
        "5_Semantics_Grounding/temporal_dir_acc_gt_pct": float(g["temporal_dir_acc_gt_pct"]),
        "5_Semantics_Grounding/retrieval_R@1_pct": float(rp_rec["R@1"]),
        "5_Semantics_Grounding/retrieval_R@5_pct": float(rp_rec["R@5"]),
        "5_Semantics_Grounding/retrieval_R@10_pct": float(rp_rec["R@10"]),
        "5_Semantics_Grounding/retrieval_median_rank": float(g["retrieval_pred"]["median_rank"]),
        "5_Semantics_Spread/nn1_pred_mean": float(sp["nn1_pred_mean"]),
        "5_Semantics_Spread/allpairs_pred_mean": float(sp["allpairs_pred_mean"]),
        "5_Semantics_Spread/vendi_pred": float(sp["vendi_pred"]),
        "5_Semantics_Spread/vendi_gt": float(sp["vendi_gt"]),
        "5_Semantics_Spread/vendi_ratio": float(sp["vendi_ratio"]),
        "5_Semantics_Spread/uniformity_pred": float(sp["uniformity_pred"]),
        "5_Semantics_Spread/fed_vs_gt": float(sp["fed_vs_gt"]),
        "5_Semantics_Spread/elbow_k_pred": float(sp["elbow_pred"]["k_elbow"]),
        "5_Semantics_Richness/avg_words_pred": float(pr["avg_words"]),
        "5_Semantics_Richness/avg_words_gt": float(gt_m["avg_words"]),
        "5_Semantics_Richness/vocab_size_pred": float(pr["vocab_size"]),
        "5_Semantics_Richness/distinct_1_pred": float(pr["distinct_1"]),
        "5_Semantics_Richness/distinct_2_pred": float(pr["distinct_2"]),
        "5_Semantics_Richness/unique_active_pct": float(pr["unique_active_pct"]),
        "5_Semantics_Richness/num_distinct_fine_classes_L2": float(pr["num_distinct_fine_classes"]),
        "5_Semantics_Richness/taxonomy_L1_jsd2": float(tx["taxonomy_l1_jsd2"]),
        "5_Semantics_Richness/attr_change_verbs_pct": float(pr["attributes_pct"]["change_verbs"]),
        "5_Semantics_Richness/attr_colors_pct": float(pr["attributes_pct"]["colors"]),
        "5_Semantics_Richness/attr_shapes_pct": float(pr["attributes_pct"]["shapes"]),
        "5_Semantics_Richness/attr_quantities_pct": float(pr["attributes_pct"]["quantities"]),
        "5_Semantics_Richness/attr_spatial_pct": float(pr["attributes_pct"]["spatial"]),
    }

    if g.get("s_dir_by_change_size"):
        for sz_key in ("small", "medium", "large"):
            if sz_key in g["s_dir_by_change_size"]:
                wb_sem[f"5_Semantics_Grounding/s_dir_size_{sz_key}"] = float(
                    g["s_dir_by_change_size"][sz_key]["s_dir_pred"]
                )

    if int(nc_aud.get("count", 0)) > 0:
        wb_sem.update({
            "5_Semantics_NoChangeAudit/no_change_recall_pct": float(nc_aud["no_change_recall_pct"]),
            "5_Semantics_NoChangeAudit/false_alarm_rate_pct": float(nc_aud["false_alarm_rate_pct"]),
            "5_Semantics_NoChangeAudit/seasonal_hallucination_pct": float(nc_aud["likely_seasonal_hallucination_pct"]),
            "5_Semantics_NoChangeAudit/possible_unannotated_change_pct": float(nc_aud["possible_unannotated_change_pct"]),
        })

    if with_wandb_images and (wandb is not None) and hasattr(wandb, "Image"):
        for wb_key, fig_path in (
            ("semantics/fig1_visual_grounding", rc["fig1_visual_grounding_png"]),
            ("semantics/fig2_latent_spread", rc["fig2_latent_spread_png"]),
            ("semantics/fig3_taxonomy_and_richness", tx["fig3_taxonomy_and_richness_png"]),
        ):
            if not os.path.exists(fig_path):
                raise FileNotFoundError(f"[ERREUR FATALE Semantics] Figure PNG manquante : '{fig_path}'")
            wb_sem[wb_key] = wandb.Image(fig_path)

    return wb_sem


def build_eval_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Évaluation Complète ChanGen : Global + Change-Only + No-Change + Planches Blanches + Audit Sémantique"
    )
    ap.add_argument("--data_folder", default=resolve_default_path("../datasets/LEVIR-MCI/images/val"))
    ap.add_argument("--captions_json", default=resolve_default_path("../datasets/LEVIR-MCI/LevirCCcaptions.json"))
    ap.add_argument(
        "--checkpoint_p1",
        default=resolve_default_path("../checkpoints/qwen/v10_optc_ctx_distill_512/best_p1_qwen3_vl_seg.pth"),
    )
    ap.add_argument("--qwen_model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--vlm_img_size", type=int, default=512)
    ap.add_argument(
        "--binary_routing",
        "--student_mask",
        dest="binary_routing",
        default="cd",
        choices=["cd", "gt", "none"],
    )
    ap.add_argument("--cache_dir", default=resolve_default_path("../checkpoints/qwen/v10_cache"))
    ap.add_argument("--cd_ckpt", default=None)
    ap.add_argument("--cd_backbone", default="mit_b2", choices=["mit_b2", "mit_b1"])
    ap.add_argument("--output_dir", default=resolve_default_path("../output"))
    ap.add_argument("--output_json", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--num_beams", type=int, default=3)
    ap.add_argument("--length_penalty", type=float, default=1.0)
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--num_vis", type=int, default=16)
    ap.add_argument("--max_vis", type=int, default=-1)
    ap.add_argument("--no_visualizations", action="store_true", default=False)
    ap.add_argument("--use_4bit", action="store_true", default=False)
    ap.add_argument("--clip_arch", default="ViT-L-14")
    ap.add_argument("--remoteclip_ckpt", default=None)
    ap.add_argument("--skip_semantics", action="store_true", default=False)
    ap.add_argument("--no_wandb", action="store_true", default=False)
    ap.add_argument("--wandb_entity", default="lecene18-sorbonne-universit-")
    ap.add_argument("--wandb_project", default="2Player-ChangeCaptioning")
    ap.add_argument("--wandb_group", default="Qwen-v10-OptC-CtxDistill")
    ap.add_argument("--wandb_name", default=None)
    return ap


def run_evaluation() -> Dict[str, Any]:
    args = build_eval_argparser().parse_args()
    binary_routing = str(args.binary_routing).lower().strip()
    if not args.checkpoint_p1 or not os.path.exists(str(args.checkpoint_p1)):
        raise FileNotFoundError(
            f"[ERREUR FATALE ChanGen Eval] Checkpoint introuvable : '{args.checkpoint_p1}' (aucun fallback caché)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    split_tag = os.path.basename(os.path.normpath(args.data_folder))
    wandb_name = args.wandb_name or f"eval_changen_{split_tag}_{binary_routing}"

    split_cache_path = os.path.join(args.cache_dir, f"{split_tag}_v10_optc_cache.pt")
    split_cache = build_or_load_v10_split_cache(
        split_dir=args.data_folder,
        cache_path=split_cache_path,
        compute_clip_rewards=False,
        need_pred_cd=(binary_routing != "gt"),
        cd_ckpt=args.cd_ckpt if args.cd_ckpt else None,
        cd_backbone=args.cd_backbone,
        device=device,
    )
    if binary_routing != "gt" and not bool(split_cache.get("has_pred_cd", False)):
        raise RuntimeError(
            "[ERREUR FATALE ChanGen Eval] `has_pred_cd=False` dans `split_cache` alors que `binary_routing != 'gt'`."
        )

    vis_chg_low_dir = os.path.join(output_dir, "visualizations", "change", "low")
    vis_chg_mid_dir = os.path.join(output_dir, "visualizations", "change", "mid")
    vis_chg_dense_dir = os.path.join(output_dir, "visualizations", "change", "dense")
    vis_nochg_dir = os.path.join(output_dir, "visualizations", "no_change")
    if not args.no_visualizations:
        for d_vis in (vis_chg_low_dir, vis_chg_mid_dir, vis_chg_dense_dir, vis_nochg_dir):
            os.makedirs(d_vis, exist_ok=True)

    p1 = Qwen3VLTriHeadModel(
        qwen_model_name=args.qwen_model,
        vlm_img_size=args.vlm_img_size,
        binary_routing=binary_routing,
        checkpoint_p1=args.checkpoint_p1,
        use_llm=True,
        finetune_llm=True,
        load_in_4bit=args.use_4bit,
        device=device,
    ).eval()

    n_tot = len(split_cache["fnames"])
    n_eff = min(n_tot, args.max_samples) if (args.max_samples > 0) else n_tot
    cd_pred_u8 = split_cache["cd_prob_u8"][:n_eff]                                      # [N_eff, 1, 256, 256]
    gt_mask_u8 = split_cache["gt_mask_u8"][:n_eff]                                      # [N_eff, 1, 256, 256]
    active_mask_u8 = gt_mask_u8 if (binary_routing == "gt") else cd_pred_u8
    gt_flags = split_cache["gt_has_change"][:n_eff].tolist()

    cd_m_cache = split_cache.get("cd_3cls_metrics", {})
    print(
        f"[Évaluation ChanGen ({split_tag})] {n_eff} paires | VLM={args.vlm_img_size}px | "
        f"Bin IoU_chg={cd_m_cache.get('IoU_change', 0.0):.2f}% | F1={cd_m_cache.get('F1_change', 0.0):.2f}% | "
        f"Routing='{binary_routing}' | Beams={args.num_beams}."
    )

    captions_map = load_ground_truth_captions(args.captions_json)
    dataset: Any = LEVIRMCIEvalDataset(args.data_folder)
    if args.max_samples > 0 and args.max_samples < len(dataset):
        dataset = Subset(dataset, list(range(args.max_samples)))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    use_wb = (wandb is not None) and (not args.no_wandb)
    if use_wb:
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            group=args.wandb_group,
            name=wandb_name,
            config=vars(args),
        )

    all_hypotheses, all_references = [], []
    all_preds_bin, all_gts_bin = [], []
    chg_hypotheses, chg_references = [], []
    chg_preds_bin, chg_gts_bin = [], []
    nochg_hypotheses, nochg_references = [], []
    nochg_preds_bin, nochg_gts_bin = [], []
    gallery_strips_all, gallery_strips_chg, gallery_strips_nochg = [], [], []
    table_vis = (
        wandb.Table(columns=["ID", "Subset", "Pred Caption", "GT Caption", "IoU CD (%)", "Diagnostic Strip"])
        if use_wb
        else None
    )

    predictions_records: List[Dict[str, Any]] = []
    saved_vis_count = 0
    total_samples = 0
    cursor = 0
    device_type = "cuda" if device.type == "cuda" else "cpu"
    bf16_enabled = (device.type == "cuda") and torch.cuda.is_bf16_supported()

    with torch.no_grad():
        for im1, im2, gt_mask, im_paths in tqdm(loader, desc="Inférence ChanGen"):
            im1 = im1.to(device)
            im2 = im2.to(device)
            gt_mask = gt_mask.to(device)
            B = im1.size(0)

            s_cur, e_cur = cursor, cursor + B
            cursor = e_cur
            if e_cur > active_mask_u8.size(0):
                raise RuntimeError(
                    f"[ERREUR FATALE ChanGen Eval] Dépassement du cache Binary-CD ({e_cur} > {active_mask_u8.size(0)})"
                )
            m_cd = (active_mask_u8[s_cur:e_cur].float() / 255.0).to(device)             # [B, 1, 256, 256]

            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=bf16_enabled):
                if binary_routing == "none":
                    out = p1(
                        im1=im1,
                        im2=im2,
                        m_cd=m_cd,
                        generate_caption=True,
                        prompt=args.prompt,
                        max_new_tokens=112,
                        temperature=args.temperature,
                        num_beams=args.num_beams,
                        length_penalty=args.length_penalty,
                    )
                    captions_pred = out["captions"]
                    change_mask = out["change_mask"]
                    p_fg = out["change_prob"]
                    interp_batch = out.get("v8_interp", None)
                else:
                    batch_active = (
                        gt_flags[s_cur:e_cur]
                        if binary_routing == "gt"
                        else compute_cd_active_flags(cd_pred_u8[s_cur:e_cur])
                    )
                    base_out = p1(im1=im1, im2=im2, m_cd=m_cd, generate_caption=False)
                    change_mask = base_out["change_mask"]
                    p_fg = base_out["change_prob"]
                    captions_pred = ["there is no change ."] * B
                    interp_batch = [
                        {"arch_mode": "v10_trihead_lccc_3cls", "routed_no_change": True} for _ in range(B)
                    ]
                    act_loc = [idx_l for idx_l, flg in enumerate(batch_active) if flg]
                    if act_loc:
                        idx_t = torch.tensor(act_loc, device=device, dtype=torch.long)
                        caps_act = p1.generate_group_captions(
                            im1=im1[idx_t],
                            im2=im2[idx_t],
                            m_cd=m_cd[idx_t],
                            group_size=1,
                            prompt=args.prompt,
                            max_new_tokens=112,
                            temperature=args.temperature,
                            num_beams=args.num_beams,
                            length_penalty=args.length_penalty,
                            forbid_no_change=(binary_routing == "gt"),
                            record_interp=True,
                        )
                        act_recs = p1._last_interp_records or ([None] * len(act_loc))
                        for pos_k, orig_i in enumerate(act_loc):
                            captions_pred[orig_i] = caps_act[pos_k]
                            if pos_k < len(act_recs) and act_recs[pos_k] is not None:
                                rec_i = dict(act_recs[pos_k])
                                if is_no_change_utterance(caps_act[pos_k]):
                                    rec_i["routed_no_change"] = True
                                interp_batch[orig_i] = rec_i

            for i in range(B):
                stem = os.path.splitext(os.path.basename(im_paths[i]))[0]
                refs = captions_map.get(stem, ["there is no change ."])
                hyp = captions_pred[i]

                pred_bin = (change_mask[i, 0] > 0.5).cpu().numpy().astype(bool)
                gt_bin = (gt_mask[i, 0] > 0.5).cpu().numpy().astype(bool)
                if pred_bin.shape != (256, 256):
                    pred_bin = (
                        F.interpolate(change_mask[i : i + 1].float(), size=(256, 256), mode="nearest")[0, 0]
                        .cpu()
                        .numpy()
                        > 0.5
                    )
                if gt_bin.shape != (256, 256):
                    gt_bin = (
                        F.interpolate(gt_mask[i : i + 1].float(), size=(256, 256), mode="nearest")[0, 0]
                        .cpu()
                        .numpy()
                        > 0.5
                    )

                pred_density = float(pred_bin.mean())
                if pred_bin.any():
                    cc_map, n_cc = ndimage.label(pred_bin)
                    cc_sizes = np.bincount(cc_map.ravel())[1:]
                    pred_largest_cc = float(cc_sizes.max()) / float(pred_bin.size) if n_cc > 0 else 0.0
                else:
                    pred_largest_cc = 0.0

                is_change = bool(gt_bin.sum() > 0)
                subset_tag = "change" if is_change else "no_change"

                all_preds_bin.append(pred_bin)
                all_gts_bin.append(gt_bin)
                all_hypotheses.append(hyp)
                all_references.append(refs)

                if is_change:
                    chg_preds_bin.append(pred_bin)
                    chg_gts_bin.append(gt_bin)
                    chg_hypotheses.append(hyp)
                    chg_references.append(refs)
                else:
                    nochg_preds_bin.append(pred_bin)
                    nochg_gts_bin.append(gt_bin)
                    nochg_hypotheses.append(hyp)
                    nochg_references.append(refs)

                inter_cd = np.logical_and(pred_bin, gt_bin).sum()
                union_cd = np.logical_or(pred_bin, gt_bin).sum()
                sample_iou = (
                    (inter_cd / max(union_cd, 1)) * 100.0
                    if union_cd > 0
                    else (100.0 if pred_bin.sum() == 0 else 0.0)
                )

                need_disk_save = (not args.no_visualizations) and (args.max_vis < 0 or saved_vis_count < args.max_vis)
                need_wb_save = use_wb and (
                    len(gallery_strips_all) < args.num_vis
                    or (is_change and len(gallery_strips_chg) < args.num_vis)
                    or (not is_change and len(gallery_strips_nochg) < args.num_vis)
                )

                vis_rel_path = None
                if need_disk_save or need_wb_save:
                    rec_i = interp_batch[i] if (interp_batch is not None and i < len(interp_batch)) else None
                    strip_np = create_v10_white_eval_strip(
                        im1=im1[i],
                        im2=im2[i],
                        mask_cd_prob=p_fg[i],
                        mask_gt=gt_mask[i],
                        interp_record=rec_i,
                        pred_caption=hyp,
                        gt_caption=refs[0],
                        sample_id=stem,
                        iou_cd=sample_iou,
                    )

                    if need_disk_save:
                        if is_change:
                            target_sub_dir = (
                                vis_chg_low_dir
                                if pred_density < 0.03
                                else (vis_chg_mid_dir if pred_density < 0.12 else vis_chg_dense_dir)
                            )
                        else:
                            target_sub_dir = vis_nochg_dir
                        png_path = os.path.join(target_sub_dir, f"{stem}_iou{int(sample_iou):03d}.png")
                        Image.fromarray(strip_np).save(png_path)
                        vis_rel_path = os.path.relpath(png_path, output_dir)
                        saved_vis_count += 1

                    if need_wb_save:
                        wb_img = wandb.Image(
                            strip_np,
                            caption=f"[{subset_tag.upper()}] {stem} | IoU CD: {sample_iou:.1f}%\nPred: {hyp}\nGT: {refs[0]}",
                        )
                        if len(gallery_strips_all) < args.num_vis:
                            gallery_strips_all.append(wb_img)
                            if table_vis is not None:
                                table_vis.add_data(stem, subset_tag, hyp, refs[0], round(sample_iou, 2), wb_img)
                        if is_change and len(gallery_strips_chg) < args.num_vis:
                            gallery_strips_chg.append(wb_img)
                        elif (not is_change) and len(gallery_strips_nochg) < args.num_vis:
                            gallery_strips_nochg.append(wb_img)

                predictions_records.append({
                    "id": stem,
                    "subset": subset_tag,
                    "pred_caption": hyp,
                    "gt_captions": refs,
                    "iou_p1_pct": round(sample_iou, 2),
                    "pred_mask_density_pct": round(pred_density * 100, 3),
                    "pred_largest_cc_pct": round(pred_largest_cc * 100, 3),
                    "gt_mask_density_pct": round(float(gt_bin.mean()) * 100, 3),
                    "visualization_path": vis_rel_path,
                })
                total_samples += 1

    global_metrics = compute_subset_metrics("global_all", all_preds_bin, all_gts_bin, all_hypotheses, all_references)
    chg_metrics = compute_subset_metrics(
        "change_only", chg_preds_bin, chg_gts_bin, chg_hypotheses, chg_references, cider_idf_refs=all_references
    )
    nochg_metrics = compute_subset_metrics(
        "no_change_only", nochg_preds_bin, nochg_gts_bin, nochg_hypotheses, nochg_references, cider_idf_refs=all_references
    )

    meta_info = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_folder": args.data_folder,
        "total_samples": total_samples,
        "change_samples": chg_metrics.get("count", 0),
        "no_change_samples": nochg_metrics.get("count", 0),
        "saved_visualizations": saved_vis_count,
        "checkpoint_p1": str(args.checkpoint_p1),
        "qwen_model": args.qwen_model,
        "binary_routing": binary_routing,
        "num_beams": args.num_beams,
        "output_dir": output_dir,
    }

    report_text = format_ascii_report(global_metrics, chg_metrics, nochg_metrics, meta_info)
    print("\n" + report_text)

    results_payload = {
        "metadata": meta_info,
        "global": global_metrics,
        "change_only": chg_metrics,
        "no_change": nochg_metrics,
    }
    json_results_path = args.output_json if args.output_json else os.path.join(output_dir, "eval_results.json")
    os.makedirs(os.path.dirname(os.path.abspath(json_results_path)), exist_ok=True)
    with open(json_results_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    preds_json_path = os.path.join(output_dir, "predictions.json")
    with open(preds_json_path, "w", encoding="utf-8") as f:
        json.dump(predictions_records, f, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "summary_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    extra_wb_payload = _build_subset_wandb_payload(results_payload)
    extra_wb_payload.update({f"1_CD/{k}": float(v) for k, v in cd_m_cache.items()})
    if not args.skip_semantics:
        sem_out_dir = os.path.join(output_dir, "semantic_analysis")
        sem_payload = _run_and_extract_semantic_wandb_payload(
            predictions_json=preds_json_path,
            images_dir=args.data_folder,
            semantic_out_dir=sem_out_dir,
            clip_arch=args.clip_arch,
            remoteclip_ckpt=args.remoteclip_ckpt,
            with_wandb_images=use_wb,
        )
        extra_wb_payload.update(sem_payload)

    if use_wb and wandb.run is not None:
        wb_log: Dict[str, Any] = {
            "1_CD/eval_mIoU": global_metrics["cd_p1"]["mIoU"] / 100.0,
            "1_CD/eval_IoU_change": global_metrics["cd_p1"]["IoU_change"] / 100.0,
            "1_CD/eval_F1": global_metrics["cd_p1"]["F1"] / 100.0,
            "4_NLP/eval_Bleu_4": global_metrics["nlp"]["Bleu_4"] / 100.0,
            "4_NLP/eval_METEOR": global_metrics["nlp"]["METEOR"] / 100.0,
            "4_NLP/eval_ROUGE_L": global_metrics["nlp"]["ROUGE_L"] / 100.0,
            "4_NLP/eval_CIDEr": global_metrics["nlp"]["CIDEr"] / 100.0,
            "4_NLP/eval_S_m*": global_metrics["nlp"]["S_m_star"] / 100.0,
            "eval/qualitative_gallery_all": gallery_strips_all,
            "eval/qualitative_gallery_change": gallery_strips_chg,
            "eval/qualitative_gallery_no_change": gallery_strips_nochg,
            **extra_wb_payload,
        }
        if table_vis is not None:
            wb_log["eval/predictions_table"] = table_vis
        wandb.log(wb_log)
        wandb.finish()

    return results_payload


if __name__ == "__main__":
    run_evaluation()
