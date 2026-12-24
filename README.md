# ChanGen — Asymmetric Zero-GT-Text Context Distillation for Remote Sensing Change Captioning

Official standalone repository for **ChanGen**: decoupled binary change detection and asymmetric zero-human-text context distillation on bi-temporal overhead satellite imagery (`LEVIR-MCI`, $0.5\text{ m/px}$, $0\%$ human captions and $0\%$ semantic class labels used during training or model selection).

---

## Architecture Overview

1. **Stage 0 — Standalone Binary Change Detector (`changen.models.binary_cd`)**
   - Siamese `SegFormer-MiT-B2` (`ImageNet-1K` initialization, $0\%$ semantic class labels, $0\%$ text) trained with calibrated `CE + Hybrid-Dice` ($0.75\text{ Batch} + 0.25\text{ ActiveSample}$) and morphological post-processing (structural hysteresis $\tau_{\text{high}}=0.50, \tau_{\text{low}}=0.25$, connected-component opening $\ge 3\text{ m}^2$, $5\text{ m}$ / $10\%$ border filter).
2. **Stage 1 — Privileged Binary-GT Offline Teacher (`changen.precompute`, `changen.verify_cstar`)**
   - Frozen `Qwen/Qwen3-VL-8B-Instruct` conditioned strictly on binary masks $M_{\text{GT}} \in \{0, 1\}^{H \times W}$:
     - Transitive $32\text{ m}$ spatial grouping into homothetic rectangular `FGVP` bi-temporal sub-images ($2.5\text{ m}$ sharp buffer, Gaussian bokeh $\sigma=5.0$).
     - Analytical $D_4$-symmetric $3 \times 3$ spatial locus templates injected in Python.
     - Deterministic $T=0$ visual merge ($K=2$: `VIS_FULL_G0` + `VIS_FGVP_G0`) selected without human text by counterfactual causal PMI and Bi-Scale `RemoteCLIP` margin.
3. **Stage 2 — 1-Pass Tri-Head Denoising Student (`changen.train`, `changen.eval`)**
   - `Qwen/Qwen3-VL-2B-Instruct` (`LoRA` + `Tri-Head` split-attention gains $\gamma$) conditioned on predicted binary masks $\hat{M}_{\text{CD}}$, trained with structural mask perturbations ($p=0.15$), $6\%$ certified static pairs with `LOW`-tertile transplanted FP masks, $5\%$ linear warmup + cosine decay, label smoothing $\varepsilon=0.05$, and deterministic `Beam Search` (`num_beams=3`) at inference.

---

## Repository Structure

```text
chanGen/
├── resources/
│   └── rs_taxonomy.json           # Hierarchical Remote Sensing L1/L2 taxonomy for semantic audit
└── changen/
    ├── models/
    │   ├── binary_cd.py           # Stage-0 Siamese SegFormer-MiT-B2 Binary Change Detector
    │   └── trihead_vlm.py         # Qwen3-VL Tri-Head Model (8B Teacher & 2B Student + D4 3x3 locus)
    ├── precompute.py              # Binary M_GT / M_CD caches, Bi-Scale RemoteCLIP & C* distillation
    ├── reward.py                  # Bi-Scale RemoteCLIP InfoNCE & MBR selector (0% human text)
    ├── datasets.py                # Bi-temporal LEVIR-MCI RGB/binary mask loader
    ├── metrics.py                 # BLEU-1..4, METEOR, ROUGE-L, CIDEr, S_m* & binary CD metrics
    ├── semantic_analysis.py       # 4-axis RemoteCLIP grounding, Vendi diversity & L1/L2 taxonomy audit
    ├── visualization.py           # White-template evaluation boards & Teacher C* verification strips
    ├── verify_cstar.py            # Standalone C*(M_GT) Teacher verification CLI
    ├── train.py                   # Stage-2 Student SFT (+ optional GRPO RL polish) trainer CLI
    └── eval.py                    # End-to-end Student evaluation CLI
```

---

## Quickstart Commands

### 1. Stage 0 — Train or Evaluate Binary Change Detector
```bash
# Train standalone Binary-CD (MiT-B2)
python -m changen.models.binary_cd \
  --train_dir ../datasets/LEVIR-MCI/images/train \
  --val_dir ../datasets/LEVIR-MCI/images/val \
  --cache_dir ../checkpoints/qwen/v10_cache \
  --epochs 30 --batch_size 16

# Evaluate & export diagnostic boards
python -m changen.models.binary_cd \
  --eval_only \
  --val_dir ../datasets/LEVIR-MCI/images/val \
  --cache_dir ../checkpoints/qwen/v10_cache \
  --vis_dir ../output/qwen/RL/binary_cd_val_vis
```

### 2. Stage 1 — Audit Offline Teacher Pseudo-Captions $C^*(M_{\text{GT}})$
```bash
python -m changen.verify_cstar \
  --data_dir ../datasets/LEVIR-MCI/images/val \
  --cache_dir ../checkpoints/qwen/v10_cache \
  --output_dir ../output/qwen/RL/cstar_8b_2vis_verify_300 \
  --num_samples 300 \
  --num_vis_candidates 2 \
  --num_txt_candidates 0
```

### 3. Stage 2 — Train 1-Pass Tri-Head Student (`2B`)
```bash
python -m changen.train \
  --train_dir ../datasets/LEVIR-MCI/images/train \
  --val_dir ../datasets/LEVIR-MCI/images/val \
  --cache_dir ../checkpoints/qwen/v10_cache \
  --save_dir ../checkpoints/qwen/changen_ctx_distill_512 \
  --binary_routing cd \
  --num_vis_candidates 2 \
  --num_txt_candidates 0 \
  --epochs 4 --batch_size 2 --accum_steps 8 \
  --warmup_ratio 0.05 --label_smoothing 0.05 --num_beams 3
```

### 4. Evaluate Student & Generate White-Template Visual Boards
```bash
python -m changen.eval \
  --data_folder ../datasets/LEVIR-MCI/images/val \
  --cache_dir ../checkpoints/qwen/v10_cache \
  --checkpoint_p1 ../checkpoints/qwen/changen_ctx_distill_512/best_p1_qwen3_vl_seg.pth \
  --binary_routing cd \
  --num_beams 3 \
  --output_dir ../output/qwen/RL/changen_ctx_distill_512_val
```
