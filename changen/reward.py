import gc
import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from changen.remoteclip import load_remoteclip_strict


class PureContrastiveScorer:
    """
    Critique Contrastif `Natural Bi-Scale (Global + Cluster ROI) RemoteCLIP ViT-L/14` pour sélection Best-of-K & GRPO :
    - InfoNCE directionnelle sur `Delta_e_bi = Normalize(Delta_e_glob + Delta_e_roi)` calculé sur les vraies images
      `(I_1, I_2)` (zéro collage pixelique OOD) face à `-Delta_e_bi` et aux 32 voisins semi-hard `[Q_75, Q_92]`.
    """

    def __init__(
        self,
        clip_arch: str = "ViT-L-14",
        remoteclip_ckpt: Optional[str] = None,
        device: torch.device = torch.device("cpu"),
        **unused_kwargs,
    ):
        self.device = device
        clip_model, tokenizer = load_remoteclip_strict(
            clip_arch=clip_arch, remoteclip_ckpt=remoteclip_ckpt, device=torch.device("cpu")
        )
        if hasattr(clip_model, "visual"):
            clip_model.visual = None
        gc.collect()
        clip_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.clip_text_model = clip_model.to(device=device, dtype=clip_dtype).eval()
        self.clip_tokenizer = tokenizer

    @torch.no_grad()
    def encode_texts(self, captions: List[str]) -> torch.Tensor:
        toks = self.clip_tokenizer(captions).to(self.device)                            # [N_txt, 77]
        w_dtype = next(self.clip_text_model.parameters()).dtype
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(toks.is_cuda and w_dtype == torch.bfloat16)):
            feats = self.clip_text_model.encode_text(toks)                              # [N_txt, D_clip]
        return F.normalize(feats.float(), dim=-1, eps=1e-6)                             # [N_txt, D_clip]

    @torch.no_grad()
    def score_candidates(
        self,
        captions_bk: List[str],                         # len = B * K
        num_candidates: int,                            # K
        pos_glob: torch.Tensor,                         # [B, D_clip]
        neg_semi_glob: torch.Tensor,                    # [B, M, D_clip]
        allow_no_change: bool = False,
    ) -> Dict[str, Any]:
        B = pos_glob.size(0)
        K = int(num_candidates)
        if len(captions_bk) != B * K:
            raise ValueError(f"Attendu B*K={B * K} captions, reçu {len(captions_bk)}")

        dev = self.device
        e_txt = self.encode_texts(captions_bk).view(B, K, -1)                           # [B, K, D]
        pg = F.normalize(pos_glob.to(dev).float(), dim=-1, eps=1e-6).unsqueeze(1)       # [B, 1, D]
        ng = F.normalize(neg_semi_glob.to(dev).float(), dim=-1, eps=1e-6)               # [B, M, D]

        s_pos = (e_txt * pg).sum(dim=-1)                                                # [B, K]
        s_semi = torch.bmm(e_txt, ng.transpose(1, 2))                                   # [B, K, M]

        tau = 0.05
        M = max(int(s_semi.size(-1)), 1)
        lse_semi = torch.logsumexp(s_semi / tau, dim=-1) - math.log(float(M))           # [B, K]
        b_comp = tau * torch.logsumexp(torch.stack([-s_pos / tau, lse_semi], dim=-1), dim=-1)  # [B, K]
        margin = s_pos - b_comp                                                         # [B, K]
        r_disc = torch.sigmoid(margin / tau)                                            # [B, K]
        rewards = r_disc                                                                # [B, K]
        best_idx = rewards.argmax(dim=-1)                                               # [B]
        ar = torch.arange(B, device=dev)
        best_weight = rewards[ar, best_idx].clamp(0.0, 1.0)                             # [B]

        if K > 1:
            sim_kk = torch.bmm(e_txt, e_txt.transpose(1, 2))                            # [B, K, K]
            off_diag = 1.0 - torch.eye(K, device=dev, dtype=sim_kk.dtype).unsqueeze(0)  # [1, K, K]
            s_mbr = (sim_kk * off_diag).sum(dim=-1) / float(K - 1)                      # [B, K]
        else:
            s_mbr = torch.ones((B, 1), device=dev, dtype=torch.float32)                 # [B, 1]

        return {
            "rewards": rewards,             # [B, K]
            "r_disc": r_disc,               # [B, K]
            "margin": margin,               # [B, K]
            "s_pos": s_pos,                 # [B, K]
            "s_mbr": s_mbr,                 # [B, K]
            "best_idx": best_idx,           # [B]
            "best_weight": best_weight,     # [B]
        }
