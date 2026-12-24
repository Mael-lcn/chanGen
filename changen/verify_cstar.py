import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import sys
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from changen.datasets import load_ground_truth_captions
from changen.models.trihead_vlm import FGVP_BLUR_SIGMA, Qwen3VLTriHeadV10Player1
from changen.paths import resolve_default_path
from changen.precompute import build_or_load_gt_teacher_cache, run_100_sample_visual_verification
from changen.reward import PureContrastiveScorer


def build_verify_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "V10 Standalone C* Validator: Audits Teacher pseudo-captions C*(M_GT) on LEVIR-MCI "
            f"(Qwen3-VL-8B-Instruct, 100% binary GT mask with >=3m^2 & 5m/>10% border cut, 3B Bi-Temp Rect-FGVP buf=2.5m sig={FGVP_BLUR_SIGMA:.1f}, "
            "D4 3x3 spatial prose injection, Full/FGVP/Txt T=0 merge trio — ZERO predicted CD model loaded or trained)."
        )
    )
    ap.add_argument(
        "--data_dir",
        "--val_dir",
        "--data_folder",
        dest="data_dir",
        type=str,
        default=resolve_default_path("../datasets/LEVIR-MCI/images/val"),
    )
    ap.add_argument("--captions_json", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/LevirCCcaptions.json"))
    ap.add_argument("--cache_dir", type=str, default=resolve_default_path("../checkpoints/qwen/v10_cache"))
    ap.add_argument(
        "--output_dir",
        "--verify_out_dir",
        dest="output_dir",
        type=str,
        default=resolve_default_path("../output/qwen/RL/v10_cstar_8b_3b_verify_100"),
    )
    ap.add_argument("--num_samples", "--verify_samples", dest="num_samples", type=int, default=100)
    ap.add_argument(
        "--teacher_model",
        "--qwen_model",
        dest="qwen_model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
    )
    ap.add_argument("--vlm_img_size", type=int, default=512)
    ap.add_argument("--distill_batch_size", type=int, default=8)
    ap.add_argument("--num_txt_candidates", type=int, default=0)
    ap.add_argument("--num_vis_candidates", type=int, default=2)
    ap.add_argument("--distill_temp", type=float, default=0.60)
    ap.add_argument("--clip_arch", type=str, default="ViT-L-14")
    ap.add_argument("--remoteclip_ckpt", type=str, default=None)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--use_4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def run_cstar_verification(args: argparse.Namespace) -> Dict[str, Any]:
    """Exécute la validation visuelle & quantitative de `C*(M_GT)` en 100 % standalone (`0` modèle CD)."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    captions_map = load_ground_truth_captions(args.captions_json) if os.path.isfile(args.captions_json) else {}

    target_dir = os.path.normpath(args.data_dir)
    tag = os.path.basename(target_dir)
    cache_path = os.path.join(args.cache_dir, f"{tag}_v10_optc_cache.pt")

    gt_cache = build_or_load_gt_teacher_cache(
        split_dir=target_dir,
        cache_path=cache_path,
        compute_clip_rewards=True,
        clip_arch=args.clip_arch,
        remoteclip_ckpt=args.remoteclip_ckpt,
        num_workers=args.num_workers,
        device=device,
    )
    p1 = Qwen3VLTriHeadV10Player1(
        qwen_model_name=args.qwen_model,
        vlm_img_size=args.vlm_img_size,
        binary_routing="gt",
        finetune_llm=False,
        load_in_4bit=args.use_4bit,
        device=device,
    )
    scorer = PureContrastiveScorer(
        clip_arch=args.clip_arch,
        remoteclip_ckpt=args.remoteclip_ckpt,
        device=device,
    )
    return run_100_sample_visual_verification(
        p1=p1,
        scorer=scorer,
        split_dir=target_dir,
        split_cache=gt_cache,
        verify_out_dir=args.output_dir,
        captions_map=captions_map,
        num_samples=args.num_samples,
        distill_batch_size=args.distill_batch_size,
        num_txt_candidates=args.num_txt_candidates,
        num_vis_candidates=args.num_vis_candidates,
        sample_temp=args.distill_temp,
        seed=args.seed,
    )


if __name__ == "__main__":
    run_cstar_verification(build_verify_argparser().parse_args())
