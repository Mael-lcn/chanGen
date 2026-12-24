import argparse
from functools import partial
import json
import math
import os
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from changen.paths import resolve_default_path

DEFAULT_LCCC_BINARY_CD_CKPT_NAME = "lccc_cd_mit_b2_binary_0cls_0text.pt"


def resolve_mit_pretrained_path(backbone_name: str = "mit_b2") -> str:
    fname = f"{backbone_name}.pth"
    candidates = [
        resolve_default_path(os.path.join("..", "checkpoints", "pretrained", fname)),
        os.path.join(REPO_ROOT, "..", "checkpoints", "pretrained", fname),
        os.path.join(REPO_ROOT, "..", "prat", "Lccc", "Lccc", "model", "pretrained", fname),
        os.path.join(REPO_ROOT, "..", "Lccc", "Lccc", "model", "pretrained", fname),
        os.path.join(REPO_ROOT, "pretrained", fname),
    ]
    for cand in candidates:
        norm = os.path.abspath(cand)
        if os.path.isfile(norm):
            return norm
    raise FileNotFoundError(
        f"[ERREUR FATALE Binary-CD] Poids ImageNet-1K `{fname}` introuvables. "
        f"Placez `{fname}` dans `../checkpoints/pretrained/{fname}` ou passez `--pretrained_backbone <chemin>`."
    )


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


class DWConv(nn.Module):
    def __init__(self, dim: int = 768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, C = x.shape                                                               # [B, H*W, C]
        x = x.transpose(1, 2).view(B, C, H, W)                                          # [B, C, H, W]
        x = self.dwconv(x)                                                              # [B, C, H, W]
        return x.flatten(2).transpose(1, 2)                                             # [B, H*W, C]


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (m.kernel_size[0] * m.kernel_size[1] * m.out_channels) // m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)                                                                 # [B, H*W, C_hid]
        x = self.dwconv(x, H, W)                                                        # [B, H*W, C_hid]
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)                                                                 # [B, H*W, C_out]
        return self.drop(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: int = 1,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} non divisible par num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or (head_dim ** -0.5)

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        self.apply(Mlp._init_weights)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape                                                               # [B, N, C]
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [B, H_h, N, d]
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)                                 # [B, C, H, W]
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)                         # [B, N_sr, C]
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]                                                             # [B, H_h, N_kv, d]

        attn = (q @ k.transpose(-2, -1)) * self.scale                                   # [B, H_h, N, N_kv]
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)                               # [B, N, C]
        return self.proj_drop(self.proj(out))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        sr_ratio: int = 1,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.apply(Mlp._init_weights)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))                          # [B, H*W, C]
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))                           # [B, H*W, C]
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 7, stride: int = 4, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        p_sz = (patch_size, patch_size)
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=p_sz,
            stride=stride,
            padding=(p_sz[0] // 2, p_sz[1] // 2),
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(Mlp._init_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)                                                                # [B, C, H_p, W_p]
        _, _, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))                                     # [B, H_p*W_p, C]
        return x, H, W


class MixVisionTransformer(nn.Module):
    """Backbone SegFormer MiT en PyTorch pur (0 dépendance `mmcv`/`mmseg`, compatible `strict=True` avec `mit_b*.pth`)."""

    def __init__(
        self,
        img_size: int = 224,
        in_chans: int = 3,
        embed_dims: Tuple[int, int, int, int] = (64, 128, 320, 512),
        num_heads: Tuple[int, int, int, int] = (1, 2, 5, 8),
        mlp_ratios: Tuple[int, int, int, int] = (4, 4, 4, 4),
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        depths: Tuple[int, int, int, int] = (3, 4, 6, 3),
        sr_ratios: Tuple[int, int, int, int] = (8, 4, 2, 1),
    ):
        super().__init__()
        self.depths = depths
        self.embed_dims = embed_dims

        self.patch_embed1 = OverlapPatchEmbed(img_size, patch_size=7, stride=4, in_chans=in_chans, embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1], embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(img_size // 16, patch_size=3, stride=2, in_chans=embed_dims[2], embed_dim=embed_dims[3])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.block1 = nn.ModuleList([
            Block(embed_dims[0], num_heads[0], mlp_ratios[0], qkv_bias, None, drop_rate, attn_drop_rate, dpr[cur + i], nn.GELU, norm_layer, sr_ratios[0])
            for i in range(depths[0])
        ])
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList([
            Block(embed_dims[1], num_heads[1], mlp_ratios[1], qkv_bias, None, drop_rate, attn_drop_rate, dpr[cur + i], nn.GELU, norm_layer, sr_ratios[1])
            for i in range(depths[1])
        ])
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList([
            Block(embed_dims[2], num_heads[2], mlp_ratios[2], qkv_bias, None, drop_rate, attn_drop_rate, dpr[cur + i], nn.GELU, norm_layer, sr_ratios[2])
            for i in range(depths[2])
        ])
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList([
            Block(embed_dims[3], num_heads[3], mlp_ratios[3], qkv_bias, None, drop_rate, attn_drop_rate, dpr[cur + i], nn.GELU, norm_layer, sr_ratios[3])
            for i in range(depths[3])
        ])
        self.norm4 = norm_layer(embed_dims[3])
        self.apply(Mlp._init_weights)

    def forward_stages(self, x: torch.Tensor) -> List[torch.Tensor]:
        B = x.shape[0]
        outs: List[torch.Tensor] = []

        x1, H1, W1 = self.patch_embed1(x)
        for blk in self.block1:
            x1 = blk(x1, H1, W1)
        s1 = self.norm1(x1).reshape(B, H1, W1, -1).permute(0, 3, 1, 2).contiguous()     # [B, 64, 64, 64]
        outs.append(s1)

        x2, H2, W2 = self.patch_embed2(s1)
        for blk in self.block2:
            x2 = blk(x2, H2, W2)
        s2 = self.norm2(x2).reshape(B, H2, W2, -1).permute(0, 3, 1, 2).contiguous()     # [B, 128, 32, 32]
        outs.append(s2)

        x3, H3, W3 = self.patch_embed3(s2)
        for blk in self.block3:
            x3 = blk(x3, H3, W3)
        s3 = self.norm3(x3).reshape(B, H3, W3, -1).permute(0, 3, 1, 2).contiguous()     # [B, 320, 16, 16]
        outs.append(s3)

        x4, H4, W4 = self.patch_embed4(s3)
        for blk in self.block4:
            x4 = blk(x4, H4, W4)
        s4 = self.norm4(x4).reshape(B, H4, W4, -1).permute(0, 3, 1, 2).contiguous()     # [B, 512, 8, 8]
        outs.append(s4)
        return outs


def build_mit_backbone(arch: str = "mit_b2", pretrained_path: Optional[str] = None) -> MixVisionTransformer:
    arch_low = arch.lower().strip()
    if arch_low == "mit_b2":
        backbone = MixVisionTransformer(embed_dims=(64, 128, 320, 512), depths=(3, 4, 6, 3))
    elif arch_low == "mit_b1":
        backbone = MixVisionTransformer(embed_dims=(64, 128, 320, 512), depths=(2, 2, 2, 2))
    else:
        raise ValueError(f"[ERREUR FATALE LCCC-CD] Backbone MiT non supporté : '{arch}' (attendu 'mit_b2' ou 'mit_b1')")

    if pretrained_path is not None:
        if not os.path.isfile(pretrained_path):
            raise FileNotFoundError(
                f"[ERREUR FATALE LCCC-CD] Poids ImageNet-1K 0%-texte introuvables : '{pretrained_path}'"
            )
        raw_sd = torch.load(pretrained_path, map_location="cpu")
        clean_sd = {k: v for k, v in raw_sd.items() if not k.startswith("head.")}
        backbone.load_state_dict(clean_sd, strict=True)
    return backbone


class MultiScaleAttentionSuppressionCD(nn.Module):
    """Module RSE (Reciprocal Suppression & Enhancement) filtrant le bruit saisonnier/radiométrique."""

    def __init__(
        self,
        t1_channels: Tuple[int, int, int, int] = (64, 128, 320, 512),
        t2_channels: int = 512,
        proj_dim: int = 256,
        init_alpha: float = 0.1,
    ):
        super().__init__()
        self.proj_dim = proj_dim
        self.t1_projs = nn.ModuleList([nn.Conv2d(c, proj_dim, kernel_size=1) for c in t1_channels])
        self.t2_proj = nn.Conv2d(t2_channels, proj_dim, kernel_size=1)
        self.query_transform = nn.Linear(proj_dim, proj_dim)
        self.key_transform = nn.Linear(proj_dim, proj_dim)
        self.t1_out_projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(proj_dim, c, kernel_size=1), nn.ReLU(inplace=True), nn.Dropout(p=0.1))
            for c in t1_channels
        ])
        self.t2_out_proj = nn.Sequential(
            nn.Conv2d(proj_dim, t2_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def _attention(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        q_p = self.query_transform(q)                                                   # [B, L_q, D]
        k_p = self.key_transform(k)                                                     # [B, L_k, D]
        return F.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / math.sqrt(self.proj_dim), dim=-1)

    def _process_branch(self, ms_feats: List[torch.Tensor], ctx_feat: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        B = ms_feats[0].size(0)
        proj_ms = [proj(f) for proj, f in zip(self.t1_projs, ms_feats)]
        proj_ctx = self.t2_proj(ctx_feat)

        flat_ms = [f.flatten(2).transpose(1, 2) for f in proj_ms]                       # list of [B, H_s*W_s, D]
        flat_ctx = proj_ctx.flatten(2).transpose(1, 2)                                  # [B, 64, D]

        sup_ms: List[torch.Tensor] = []
        a_2to1_all: List[torch.Tensor] = []
        for i, f1 in enumerate(flat_ms):
            a_1to2 = self._attention(f1, flat_ctx)                                      # [B, L_1, 64]
            a_2to1 = self._attention(flat_ctx, f1)                                      # [B, 64, L_1]
            a_2to1_all.append(a_2to1)
            mask1 = 1.0 - self.alpha * a_1to2.mean(dim=-1, keepdim=True)                # [B, L_1, 1]
            f1_sup = (f1 * mask1).transpose(1, 2).view(B, self.proj_dim, *ms_feats[i].shape[2:])
            sup_ms.append(self.t1_out_projs[i](f1_sup))

        ctx_mask = 1.0 - self.alpha * torch.stack([a.mean(dim=-1, keepdim=True) for a in a_2to1_all], dim=0).mean(dim=0)
        f2_sup = (flat_ctx * ctx_mask).transpose(1, 2).view(B, self.proj_dim, *ctx_feat.shape[2:])
        return sup_ms, self.t2_out_proj(f2_sup)

    def forward(
        self,
        feats1: List[torch.Tensor],
        feats2: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cd1_sup, cc1_sup = self._process_branch(feats1[:4], feats1[4])
        cd2_sup, cc2_sup = self._process_branch(feats2[:4], feats2[4])
        return cd1_sup + [cc1_sup], cd2_sup + [cc2_sup]


class MultiScaleFeatureFusionCD(nn.Module):
    """Module KCFF (Key Complementary Feature Fusion) préservant les structures fines (routes étroites, petits toits)."""

    def __init__(self, multi_in_channels: Tuple[int, int, int, int] = (64, 128, 320, 512), context_in_channels: int = 512):
        super().__init__()
        self.multi_in_channels = multi_in_channels
        self.embed_dims = [c + context_in_channels for c in multi_in_channels]
        self.fc1_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(ed * 2, ed), nn.ReLU(inplace=True)) for ed in self.embed_dims
        ])
        self.fc2_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(ed * 2, ed), nn.ReLU(inplace=True)) for ed in self.embed_dims
        ])
        self.out_fc_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(self.embed_dims[i], multi_in_channels[i]), nn.ReLU(inplace=True))
            for i in range(len(multi_in_channels))
        ])

    def forward(
        self,
        feats1: List[torch.Tensor],
        feats2: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        ctx1, ctx2 = feats1[4], feats2[4]                                               # [B, 512, 8, 8]
        out1, out2 = [], []
        for i, c_i in enumerate(self.multi_in_channels):
            f1, f2 = feats1[i], feats2[i]                                               # [B, C_i, H_i, W_i]
            B, _, H_i, W_i = f1.shape
            c1_up = F.interpolate(ctx1, size=(H_i, W_i), mode="nearest")
            c2_up = F.interpolate(ctx2, size=(H_i, W_i), mode="nearest")
            f1_c = torch.cat([f1, c1_up], dim=1).flatten(2).transpose(1, 2)             # [B, H_i*W_i, C_emb]
            f2_c = torch.cat([f2, c2_up], dim=1).flatten(2).transpose(1, 2)             # [B, H_i*W_i, C_emb]
            prod = f1_c * f2_c                                                          # [B, H_i*W_i, C_emb]
            xb = self.out_fc_layers[i](self.fc1_layers[i](torch.cat([prod, f1_c], dim=-1)))
            xa = self.out_fc_layers[i](self.fc2_layers[i](torch.cat([prod, f2_c], dim=-1)))
            out1.append(xb.transpose(1, 2).view(B, c_i, H_i, W_i))                      # [B, C_i, H_i, W_i]
            out2.append(xa.transpose(1, 2).view(B, c_i, H_i, W_i))                      # [B, C_i, H_i, W_i]
        out1.append(out1[-1])
        out2.append(out2[-1])
        return out1, out2


class _DynamicConv2D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.d_conv_3x3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.d_conv_1x5 = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim)
        self.d_conv_5x1 = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim)
        self.bn = nn.BatchNorm2d(3 * dim)
        self.act = nn.GELU()
        self.conv_1 = nn.Conv2d(3 * dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cat = torch.cat([self.d_conv_3x3(x), self.d_conv_1x5(x), self.d_conv_5x1(x)], dim=1)  # [B, 3*C, H, W]
        return self.conv_1(self.act(self.bn(x_cat)))                                    # [B, C, H, W]


class _BI3CrossBlock(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q_d_conv = _DynamicConv2D(dim)
        self.k_d_conv = _DynamicConv2D(dim)
        self.fuse_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, L, C = x1.shape                                                              # [B, 64, 512]
        g = int(math.isqrt(L))
        f1 = x1.transpose(1, 2).reshape(B, C, g, g)
        f2 = x2.transpose(1, 2).reshape(B, C, g, g)
        f1 = f1 + self.q_d_conv(f1)
        f2 = f2 + self.k_d_conv(f2)
        res = f1.flatten(2).transpose(1, 2)                                             # [B, 64, 512]

        f2_mod = self.fuse_conv(f1 * (f2 - f1))                                         # [B, 512, 8, 8]
        q_in = res
        kv_in = f2_mod.flatten(2).transpose(1, 2)                                       # [B, 64, 512]

        d_h = C // self.heads
        q = self.to_q(q_in).view(B, L, self.heads, d_h).transpose(1, 2)                 # [B, H_h, 64, d_h]
        k = self.to_k(kv_in).view(B, L, self.heads, d_h).transpose(1, 2)
        v = self.to_v(kv_in).view(B, L, self.heads, d_h).transpose(1, 2)

        attn = self.attn_drop(F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, C)                    # [B, 64, 512]
        x = self.norm1(self.to_out(out) + res)
        return self.norm2(self.ffn(x) + x)                                              # [B, 64, 512]


class LcccMiTB2CDBinary(nn.Module):
    """
    Modèle SOTA Change Detection 3-classes (`0=fond, 1=route, 2=bâtiment`) sur LEVIR-MCI :
    - `SegFormer-MiT-B2` siamois (initialisé 100 % ImageNet-1K `0% texte`)
    - `RSE` (`MultiScaleAttentionSuppressionCD`) + `KCFF` (`MultiScaleFeatureFusionCD`) à portes résiduelles `tanh`
    - $3 \times \text{BI}^3$ interaction bi-temporelle + pyramide FPN multi-échelle $256 \times 256$ ($3$ classes).
    Zéro module texte, zéro chargement de `LevirCCcaptions.json`.
    """

    def __init__(
        self,
        backbone_name: str = "mit_b2",
        pretrained_backbone_path: Optional[str] = None,
        feat_hw: int = 8,
        heads: int = 8,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.backbone = build_mit_backbone(backbone_name, pretrained_path=pretrained_backbone_path)

        self.register_buffer("mean", torch.tensor([0.39073, 0.38623, 0.32989]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.15329, 0.14628, 0.13648]).view(1, 3, 1, 1))

        dims = (64, 128, 320, 512)
        self.suppression = MultiScaleAttentionSuppressionCD(dims, 512, 256, init_alpha=0.1)
        self.complementary = MultiScaleFeatureFusionCD(dims, 512)
        self.rse_gate = nn.Parameter(torch.zeros(1))
        self.kcff_gate = nn.Parameter(torch.zeros(1))

        self.h_embedding_cd = nn.Embedding(feat_hw, dims[-1] // 2)
        self.w_embedding_cd = nn.Embedding(feat_hw, dims[-1] // 2)
        self.bi3_layers = nn.ModuleList([
            nn.ModuleList([
                _BI3CrossBlock(dims[-1], heads=heads, dropout=dropout),
                _BI3CrossBlock(dims[-1], heads=heads, dropout=dropout),
            ])
            for _ in range(3)
        ])

        self.conv_dif = nn.ModuleList([
            nn.Sequential(nn.Conv2d(d, d, kernel_size=1), nn.BatchNorm2d(d)) for d in dims
        ])
        self.conv_fuse = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3 * d, 2 * d, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(2 * d),
                nn.ReLU(inplace=True),
                nn.Conv2d(2 * d, 2 * d, kernel_size=1),
            )
            for d in dims
        ])
        self.cos = nn.CosineSimilarity(dim=1)
        self.to_fused = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2 * d, 2 * d, kernel_size=1),
                nn.BatchNorm2d(2 * d),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(2 * d, 2 * dims[max(i - 1, 0)], kernel_size=4, stride=2, padding=1),
            )
            for i, d in enumerate(dims)
        ])
        self.to_seg = nn.Sequential(
            nn.ConvTranspose2d(dims[0] * 2, dims[0], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(dims[0], self.num_classes, kernel_size=1),
        )

    def _add_pos_cd(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape                                                            # [B, 512, 8, 8]
        pos_h = torch.arange(H, device=x.device)
        pos_w = torch.arange(W, device=x.device)
        emb_h = self.w_embedding_cd(pos_h)                                              # [H, 256]
        emb_w = self.h_embedding_cd(pos_w)                                              # [W, 256]
        pos = torch.cat([emb_w.unsqueeze(0).expand(H, W, -1), emb_h.unsqueeze(1).expand(H, W, -1)], dim=-1)
        return x + pos.permute(2, 0, 1).unsqueeze(0).expand(B, C, H, W)                 # [B, 512, 8, 8]

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> torch.Tensor:
        """
        Entrées : `im1, im2` [B, 3, H, W] dans `[0, 1]`.
        Sortie  : `logits` [B, 3, 256, 256] (`0=bg, 1=road, 2=bldg`).
        """
        x1 = im1 if im1.shape[-2:] == (256, 256) else F.interpolate(im1, size=(256, 256), mode="bilinear", align_corners=False)
        x2 = im2 if im2.shape[-2:] == (256, 256) else F.interpolate(im2, size=(256, 256), mode="bilinear", align_corners=False)

        mean = self.mean.to(dtype=x1.dtype, device=x1.device)
        std = self.std.to(dtype=x1.dtype, device=x1.device)
        a_n = (x1 - mean) / std                                                         # [B, 3, 256, 256]
        b_n = (x2 - mean) / std                                                         # [B, 3, 256, 256]

        s_a = self.backbone.forward_stages(a_n)                                         # 4 scales: 64..8
        s_b = self.backbone.forward_stages(b_n)
        f1_list = s_a + [s_a[-1]]
        f2_list = s_b + [s_b[-1]]

        g_rse = torch.tanh(self.rse_gate)
        r1, r2 = self.suppression(f1_list, f2_list)
        f1_list = [f + g_rse * (r - f) for f, r in zip(f1_list, r1)]
        f2_list = [f + g_rse * (r - f) for f, r in zip(f2_list, r2)]

        g_kcff = torch.tanh(self.kcff_gate)
        k1, k2 = self.complementary(f1_list, f2_list)
        f1_list = [f + g_kcff * (k - f) for f, k in zip(f1_list, k1)]
        f2_list = [f + g_kcff * (k - f) for f, k in zip(f2_list, k2)]

        cd1 = list(f1_list[:4])
        cd2 = list(f2_list[:4])

        B, C4, H4, W4 = cd1[-1].shape                                                   # [B, 512, 8, 8]
        t1 = self._add_pos_cd(cd1[-1]).flatten(2).transpose(1, 2)                       # [B, 64, 512]
        t2 = self._add_pos_cd(cd2[-1]).flatten(2).transpose(1, 2)                       # [B, 64, 512]
        for layer_a, layer_b in self.bi3_layers:
            t1_next = layer_a(t1, t2) + t1
            t2_next = layer_b(t2, t1_next) + t2
            t1, t2 = t1_next, t2_next
        cd1[-1] = t1.transpose(1, 2).reshape(B, C4, H4, W4)                             # [B, 512, 8, 8]
        cd2[-1] = t2.transpose(1, 2).reshape(B, C4, H4, W4)                             # [B, 512, 8, 8]

        fus_scales: List[torch.Tensor] = []
        for k in range(4):
            dif = self.conv_dif[k](cd2[k] - cd1[k]) + self.cos(cd1[k], cd2[k]).unsqueeze(1)
            fus = self.conv_fuse[k](torch.cat([cd1[k], dif, cd2[k]], dim=1))            # [B, 2*C_k, H_k, W_k]
            fus_scales.append(fus)

        up = self.to_fused[-1](fus_scales[-1])                                          # [B, 640, 16, 16]
        for idx_s in (2, 1, 0):
            up = self.to_fused[idx_s](fus_scales[idx_s] + up)                           # -> [B, 128, 128, 128]
        return self.to_seg(up)                                                          # [B, 3, 256, 256]


CD_GSD_M_PER_PX: float = 0.5


CD_BORDER_FRAME_M: float = 5.0


CD_BORDER_FRAME_PX: int = int(round(CD_BORDER_FRAME_M / CD_GSD_M_PER_PX))               # 10 px (5.0 m)


CD_BORDER_MIN_INTERIOR_RATIO: float = 0.10


CD_HYST_HIGH_THRESH: float = 0.50


CD_HYST_LOW_THRESH: float = 0.25


CD_MIN_COMPONENT_AREA_M2: float = 3.0


CD_MIN_COMPONENT_AREA_PX: int = int(round(CD_MIN_COMPONENT_AREA_M2 / (CD_GSD_M_PER_PX ** 2)))  # 12 px (3.0 m^2)


def filter_border_frame_components_np(
    fg_bin: np.ndarray,
    border_px: int = CD_BORDER_FRAME_PX,
    min_interior_ratio: float = CD_BORDER_MIN_INTERIOR_RATIO,
) -> np.ndarray:
    """
    Coupe toute composante connexe 8-voisine `Omega_k` dont la proportion surfacique à l'intérieur du cadre de `5 m (10 px)`
    (`[b, H-b) x [b, W-b)`) n'excède pas strictement `10 %` (`rho_int(Omega_k) <= 0.10`), identique au Teacher.
    """
    fg_b = np.asarray(fg_bin, dtype=bool)
    if not fg_b.any():
        return fg_b
    H, W = fg_b.shape
    b = max(1, int(round(float(border_px) * float(min(H, W)) / 256.0)))
    if 2 * b >= min(H, W):
        return fg_b
    cc, n_c = ndimage.label(fg_b, structure=np.ones((3, 3), dtype=np.int32))
    if n_c <= 0:
        return np.zeros_like(fg_b, dtype=bool)
    tot_counts = np.bincount(cc.ravel(), minlength=n_c + 1).astype(np.float64)
    int_counts = np.bincount(cc[b : H - b, b : W - b].ravel(), minlength=n_c + 1).astype(np.float64)
    keep_lut = np.zeros(n_c + 1, dtype=bool)
    keep_lut[1:] = (int_counts[1:] / np.maximum(tot_counts[1:], 1.0)) > float(min_interior_ratio)
    return keep_lut[cc]


def postprocess_binary_cd_mask_np(
    prob_2d: np.ndarray,                                    # [H, W] float in [0, 1]
    high_thresh: float = CD_HYST_HIGH_THRESH,
    low_thresh: float = CD_HYST_LOW_THRESH,
    min_area_px: int = CD_MIN_COMPONENT_AREA_PX,
    border_px: int = CD_BORDER_FRAME_PX,
    min_interior_ratio: float = CD_BORDER_MIN_INTERIOR_RATIO,
) -> np.ndarray:
    """
    Post-traitement morphologique minimal & rigoureux de `P_chg` `[H, W]` (`val`, `eval` et Student) :
    1. Hystérésis structurelle (`tau_high=0.50`, `tau_low=0.25`) : ouverture `3x3` sur la bande résiduelle `(0.25 < P <= 0.50)`
       pour récupérer les prolongements continus (`>= 3 px` d'épaisseur, `>= 12 px = 3 m^2`) touchant un germe `> 0.50`
       sans aucun épaississement des contours nets.
    2. Suppression des petites composantes connexes `< 3.0 m^2` (`< 12 px` à `0.5 m/px`).
    3. Coupe géométrique a posteriori des lisières de bord `5 m (10 px) / <= 10 %`.
    """
    p = np.asarray(prob_2d, dtype=np.float32)                                           # [H, W]
    m_high = p > float(high_thresh)                                                     # [H, W] bool
    if not m_high.any():
        return np.zeros_like(m_high, dtype=bool)

    H, W = p.shape
    scale_area = float(H * W) / float(256 * 256)
    eff_min_area = max(3, int(round(float(min_area_px) * scale_area)))
    struct8 = np.ones((3, 3), dtype=bool)

    # 1) Récupération des prédictions résiduelles connectées sans dilater les bords nets
    m_cur = m_high
    if float(low_thresh) < float(high_thresh):
        m_res = (p > float(low_thresh)) & (~m_high)                                     # [H, W] bool
        if m_res.any():
            m_res_struct = ndimage.binary_opening(m_res, structure=struct8)
            if m_res_struct.any():
                cc_r, n_r = ndimage.label(m_res_struct, structure=struct8)
                if n_r > 0:
                    r_areas = np.bincount(cc_r.ravel(), minlength=n_r + 1)
                    keep_r = np.zeros(n_r + 1, dtype=bool)
                    keep_r[1:] = r_areas[1:] >= eff_min_area
                    m_res_struct = keep_r[cc_r]
            if m_res_struct.any():
                seeds = m_res_struct & ndimage.binary_dilation(m_high, structure=struct8)
                if seeds.any():
                    m_rec = ndimage.binary_propagation(seeds, mask=m_res_struct, structure=struct8)
                    m_cur = m_high | m_rec

    # 2) Suppression des petites zones connexes (< 3.0 m^2 = 12 px)
    if eff_min_area > 1 and m_cur.any():
        cc_fg, n_fg = ndimage.label(m_cur, structure=struct8)
        if n_fg > 0:
            fg_areas = np.bincount(cc_fg.ravel(), minlength=n_fg + 1)
            keep_area = np.zeros(n_fg + 1, dtype=bool)
            keep_area[1:] = fg_areas[1:] >= eff_min_area
            m_cur = keep_area[cc_fg]

    # 3) Coupe périphérique a posteriori (5 m = 10 px, pénétration interne > 10 %)
    if border_px > 0 and m_cur.any():
        m_cur = filter_border_frame_components_np(m_cur, border_px=border_px, min_interior_ratio=min_interior_ratio)
    return m_cur


def suppress_border_frame_prob_b1hw(
    prob_b1hw: torch.Tensor,                                # [B, 1, H, W] float in [0, 1]
    border_px: int = CD_BORDER_FRAME_PX,
    min_interior_ratio: float = CD_BORDER_MIN_INTERIOR_RATIO,
) -> torch.Tensor:
    """
    Applique le post-traitement morphologique complet (`postprocess_binary_cd_mask_np`) sur une carte continue
    `P in [0, 1]^{B x 1 x H x W}` en préservant l'identité exacte `(P_post > 0.50) == M_post` (y compris après quantification `uint8`) :
    - Pixels promus par hystérésis structurelle / micro-trous : relevés à `max(P, 0.55)`.
    - Pixels supprimés (composantes `< 12 px` ou lisières `5 m / <= 10 %`) + halos sous-seuil non ancrés : mis à `0.0`.
    """
    p_cpu = prob_b1hw.detach().float().clamp(0.0, 1.0).cpu().numpy()                    # [B, 1, H, W]
    B = p_cpu.shape[0]
    struct8 = np.ones((3, 3), dtype=np.int32)
    for bi in range(B):
        p2d = p_cpu[bi, 0]
        m_final = postprocess_binary_cd_mask_np(
            p2d, border_px=border_px, min_interior_ratio=min_interior_ratio
        )
        cut_high = (p2d > 0.50) & (~m_final)
        if cut_high.any():
            p2d[cut_high] = 0.0
        promoted = m_final & (p2d <= 0.50)
        if promoted.any():
            p2d[promoted] = np.maximum(p2d[promoted], 0.55)

        fg10 = p2d > 0.10
        if fg10.any():
            cc10, n10 = ndimage.label(fg10, structure=struct8)
            if n10 > 0:
                anchored_ids = np.unique(cc10[m_final]) if m_final.any() else np.array([], dtype=cc10.dtype)
                anchored_mask = np.isin(cc10, anchored_ids[anchored_ids > 0]) if anchored_ids.size > 0 else np.zeros_like(fg10)
                keep10_border = filter_border_frame_components_np(
                    fg10, border_px=border_px, min_interior_ratio=min_interior_ratio
                )
                areas10 = np.bincount(cc10.ravel(), minlength=n10 + 1)
                keep10_area_lut = np.zeros(n10 + 1, dtype=bool)
                keep10_area_lut[1:] = areas10[1:] >= CD_MIN_COMPONENT_AREA_PX
                cut10 = fg10 & (~anchored_mask) & ((~keep10_border) | (~keep10_area_lut[cc10]))
                if cut10.any():
                    p2d[cut10] = 0.0
        p_cpu[bi, 0] = p2d
    return torch.from_numpy(p_cpu).to(device=prob_b1hw.device, dtype=prob_b1hw.dtype)


def encode_levir_mci_binary_mask(arr: np.ndarray, filter_border: bool = True) -> np.ndarray:
    """
    Convertit un masque PNG en masque STRICTEMENT BINAIRE `{0, 1}` (`0 %` info de classe).
    Quand `filter_border=True` (`val`, `eval` et cache GT Teacher `C*` — jamais en `train` CD), applique la même
    suppression des micro-composantes `< 3.0 m^2 (12 px)` et des lisières de bord `5 m (10 px) / <= 10 %`.
    """
    arr_2d = arr[:, :, 0] if (arr.ndim == 3 and arr.shape[-1] in (1, 3, 4)) else arr
    fg_b = arr_2d >= 64
    if filter_border and fg_b.any():
        H, W = fg_b.shape
        eff_min = max(3, int(round(float(CD_MIN_COMPONENT_AREA_PX) * float(H * W) / float(256 * 256))))
        cc, n_c = ndimage.label(fg_b, structure=np.ones((3, 3), dtype=np.int32))
        if n_c > 0:
            areas = np.bincount(cc.ravel(), minlength=n_c + 1)
            keep_a = np.zeros(n_c + 1, dtype=bool)
            keep_a[1:] = areas[1:] >= eff_min
            fg_b = keep_a[cc]
        if fg_b.any():
            fg_b = filter_border_frame_components_np(fg_b)
    return fg_b.astype(np.int64)                                                        # [H, W] in {0, 1}


class LEVIRMCIBinaryCDDataset(Dataset):
    """
    Dataset visuel unifié `(A, B, label)` pour l'entraînement CD-only :
    - En `train` (`filter_border=False`) : supervise 100 % des vrais changements physiques, y compris sur les bords.
    - En `val`/`eval` (`filter_border=True`) : aligne la cible `GT` avec la règle de bord `5 m / > 10 %` appliquée a posteriori.
    """

    def __init__(self, split_dir: str, augment: bool = False, filter_border: bool = False):
        self.dir_a = os.path.join(split_dir, "A")
        self.dir_b = os.path.join(split_dir, "B")
        self.dir_l = os.path.join(split_dir, "label")
        for req_d in (self.dir_a, self.dir_b, self.dir_l):
            if not os.path.isdir(req_d):
                raise FileNotFoundError(f"[ERREUR FATALE LCCC-CD] Dossier introuvable : '{req_d}'")
        self.fnames = sorted(fn for fn in os.listdir(self.dir_a) if fn.endswith(".png"))
        if not self.fnames:
            raise RuntimeError(f"[ERREUR FATALE LCCC-CD] Aucune image `.png` dans '{self.dir_a}'")
        self.augment = bool(augment)
        self.filter_border = bool(filter_border)

    def __len__(self) -> int:
        return len(self.fnames)

    @staticmethod
    def _apply_independent_radiometric_jitter(im: torch.Tensor, max_delta: float = 0.10) -> torch.Tensor:
        """Jitter photométrique indépendant modéré (`+-10 %`, `[3, H, W]` dans `[0, 1]`) simulant écarts d'exposition."""
        b_fac = 1.0 + random.uniform(-max_delta, max_delta)
        c_fac = 1.0 + random.uniform(-max_delta, max_delta)
        s_fac = 1.0 + random.uniform(-max_delta, max_delta)
        x = im * b_fac                                                                  # [3, H, W]
        mean_c = x.mean(dim=(-2, -1), keepdim=True)                                     # [3, 1, 1]
        x = (x - mean_c) * c_fac + mean_c                                               # [3, H, W]
        luma = 0.2989 * x[0:1] + 0.5870 * x[1:2] + 0.1140 * x[2:3]                      # [1, H, W]
        return (luma + s_fac * (x - luma)).clamp(0.0, 1.0)                              # [3, H, W]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = self.fnames[idx]
        with Image.open(os.path.join(self.dir_a, fn)) as fa:
            im1 = torch.from_numpy(np.array(fa.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0  # [3, 256, 256]
        with Image.open(os.path.join(self.dir_b, fn)) as fb:
            im2 = torch.from_numpy(np.array(fb.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255.0  # [3, 256, 256]
        with Image.open(os.path.join(self.dir_l, fn)) as fl:
            arr = np.array(fl, copy=True)
            enc = encode_levir_mci_binary_mask(arr, filter_border=self.filter_border)
            lbl = torch.from_numpy(enc).long()                                          # [256, 256]

        if self.augment:
            if random.random() < 0.5:
                im1, im2 = im2, im1
            if random.random() < 0.5:
                im1 = torch.flip(im1, dims=[-1])
                im2 = torch.flip(im2, dims=[-1])
                lbl = torch.flip(lbl, dims=[-1])
            if random.random() < 0.5:
                im1 = torch.flip(im1, dims=[-2])
                im2 = torch.flip(im2, dims=[-2])
                lbl = torch.flip(lbl, dims=[-2])
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                im1 = torch.rot90(im1, k_rot, dims=(-2, -1))
                im2 = torch.rot90(im2, k_rot, dims=(-2, -1))
                lbl = torch.rot90(lbl, k_rot, dims=(-2, -1))
            if random.random() < 0.3:
                im1 = self._apply_independent_radiometric_jitter(im1)
            if random.random() < 0.3:
                im2 = self._apply_independent_radiometric_jitter(im2)
        return im1, im2, lbl


def compute_binary_ce_dice_loss(
    logits: torch.Tensor,       # [B, 2, H, W]
    targets: torch.Tensor,      # [B, H, W] in {0, 1}
    pos_weight: float = 1.0,
    dice_weight: float = 1.0,
    sample_dice_share: float = 0.25,
) -> torch.Tensor:
    """
    Perte binaire calibrée MAP en `p* = 0.50` (`float32` exact, `Isensee et al., Nature Methods 2021` ; `Milletari et al., 3DV 2016`) :
      L = CE(logits, Y) + dice_weight * [(1 - alpha) * BatchDice(P, Y) + alpha * ActiveSampleDice(P, Y)],  alpha = 0.25
    - `CE + 0.75 * BatchDice` : verrouille la spécificité sur les ~52 % de tuiles statiques (`Y == 0`) et la précision globale.
    - `0.25 * ActiveSampleDice` : normalise l'échelle sur les tuiles actives (`sum(Y_b) > 0`) pour hisser les petites cibles
      isolées (maisons/routes fines) au-dessus du germe `tau_high = 0.50` sans aucun gradient parasite sur les tuiles statiques.
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits_f = logits.float()                                                       # [B, 2, H, W]
        targets_l = targets.long()                                                      # [B, H, W]
        if abs(float(pos_weight) - 1.0) > 1e-6:
            w_t = torch.tensor([1.0, float(pos_weight)], device=logits.device, dtype=torch.float32)
            ce = F.cross_entropy(logits_f, targets_l, weight=w_t)
        else:
            ce = F.cross_entropy(logits_f, targets_l)

        p_chg = F.softmax(logits_f, dim=1)[:, 1]                                        # [B, H, W]
        t_chg = (targets_l > 0).float()                                                 # [B, H, W]

        inter_batch = (p_chg * t_chg).sum()
        denom_batch = (p_chg + t_chg).sum()
        dice_batch = 1.0 - (2.0 * inter_batch + 1.0) / (denom_batch + 1.0)

        alpha = float(np.clip(sample_dice_share, 0.0, 1.0))
        t_sum_b = t_chg.sum(dim=(1, 2))                                                 # [B]
        act_m = t_sum_b > 0.5                                                           # [B] bool
        if alpha > 1e-6 and bool(act_m.any()):
            p_sum_b = p_chg.sum(dim=(1, 2))                                             # [B]
            inter_b = (p_chg * t_chg).sum(dim=(1, 2))                                   # [B]
            dice_per_b = 1.0 - (2.0 * inter_b + 1.0) / (p_sum_b + t_sum_b + 1.0)        # [B]
            dice_loss = (1.0 - alpha) * dice_batch + alpha * dice_per_b[act_m].mean()
        else:
            dice_loss = dice_batch
        return ce + float(dice_weight) * dice_loss


@torch.no_grad()
def evaluate_lccc_cd_binary(
    model: LcccMiTB2CDBinary,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
) -> Dict[str, float]:
    model.eval()
    conf = np.zeros((2, 2), dtype=np.int64)
    route_conf = np.zeros((2, 2), dtype=np.int64)
    autocast_en = (device.type == "cuda") and use_bf16
    for im1, im2, lbl in val_loader:
        im1_d = im1.to(device, non_blocking=True)
        im2_d = im2.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_en):
            logits = model(im1_d, im2_d)                                                # [B, 2, 256, 256]
        probs_chg = F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()                # [B, 256, 256] float32
        pr_clean = np.stack([postprocess_binary_cd_mask_np(probs_chg[bi]) for bi in range(probs_chg.shape[0])], axis=0)
        gt_batch = lbl.numpy() > 0                                                      # [B, 256, 256] bool

        pr_img = pr_clean.any(axis=(1, 2)).astype(np.int64)                             # [B]
        gt_img = gt_batch.any(axis=(1, 2)).astype(np.int64)                             # [B]
        route_conf += np.bincount(2 * gt_img + pr_img, minlength=4).reshape(2, 2)

        preds = pr_clean.astype(np.int64).reshape(-1)
        gts = gt_batch.astype(np.int64).reshape(-1)
        conf += np.bincount(2 * gts + preds, minlength=4).reshape(2, 2)

    tn, fp, fn, tp = float(conf[0, 0]), float(conf[0, 1]), float(conf[1, 0]), float(conf[1, 1])
    iou_bg = (tn / max(tn + fp + fn, 1.0)) * 100.0
    iou_chg = (tp / max(tp + fp + fn, 1.0)) * 100.0
    miou_bin = 0.5 * (iou_bg + iou_chg)
    prec_chg = (tp / max(tp + fp, 1.0)) * 100.0
    rec_chg = (tp / max(tp + fn, 1.0)) * 100.0
    f1_chg = (2.0 * prec_chg * rec_chg / max(prec_chg + rec_chg, 1e-6)) if (prec_chg + rec_chg) > 0 else 0.0

    r_tn, r_fp, r_fn, r_tp = (
        float(route_conf[0, 0]),
        float(route_conf[0, 1]),
        float(route_conf[1, 0]),
        float(route_conf[1, 1]),
    )
    r_tot = max(r_tn + r_fp + r_fn + r_tp, 1.0)
    return {
        "mIoU_bin": miou_bin,
        "IoU_bg": iou_bg,
        "IoU_change": iou_chg,
        "F1_change": f1_chg,
        "Precision_change": prec_chg,
        "Recall_change": rec_chg,
        "routing_acc_pct": (r_tn + r_tp) * 100.0 / r_tot,
        "routing_no_change_spec_pct": r_tn * 100.0 / max(r_tn + r_fp, 1.0),
        "routing_change_recall_pct": r_tp * 100.0 / max(r_tp + r_fn, 1.0),
    }


@torch.no_grad()
def predict_lccc_cd_binary_prob(
    cd_model: nn.Module,
    im1: torch.Tensor,          # [B, 3, H, W] in [0, 1]
    im2: torch.Tensor,          # [B, 3, H, W] in [0, 1]
    apply_postprocess: bool = True,
) -> torch.Tensor:
    """Retourne la probabilité scalaire de changement `P_chg` de forme `[B, 1, H, W]` dans `[0, 1]` (`0 %` classe)."""
    orig_hw = im1.shape[-2:]
    dev = next(cd_model.parameters()).device
    use_bf16 = (dev.type == "cuda") and torch.cuda.is_bf16_supported()
    a_in = im1.to(device=dev, dtype=torch.float32)
    b_in = im2.to(device=dev, dtype=torch.float32)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = cd_model(a_in, b_in)                                                   # [B, 2|3, 256, 256]
    probs = F.softmax(logits.float(), dim=1)                                            # [B, 2|3, 256, 256]
    p_chg = (1.0 - probs[:, 0:1]).clamp(0.0, 1.0)                                       # [B, 1, 256, 256]
    if apply_postprocess:
        p_chg = suppress_border_frame_prob_b1hw(p_chg)                                  # [B, 1, 256, 256]
    if orig_hw != (256, 256):
        p_chg = F.interpolate(p_chg, size=orig_hw, mode="bilinear", align_corners=False)
    return p_chg.clamp(0.0, 1.0)


def train_lccc_cd_binary(
    train_dir: str,
    val_dir: str,
    save_ckpt_path: str,
    backbone_name: str = "mit_b2",
    pretrained_backbone_path: Optional[str] = None,
    epochs: int = 30,
    batch_size: int = 16,
    lr_backbone: float = 6e-5,
    lr_head: float = 3e-4,
    weight_decay: float = 1e-2,
    num_workers: int = 4,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> LcccMiTB2CDBinary:
    """Entraîne en standalone le détecteur STRICTEMENT BINAIRE `MiT-B2` (`0 %` classe, `0 %` texte)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (dev.type == "cuda") and torch.cuda.is_bf16_supported()
    if pretrained_backbone_path is None:
        pretrained_backbone_path = resolve_mit_pretrained_path(backbone_name)

    print(
        f"\n=== [Stage-0 Standalone Binary-CD ({backbone_name}) — STRICTEMENT BINAIRE (0% Classe, 0% Texte)] ===\n"
        f"  Backbone ImageNet-1K : {pretrained_backbone_path}\n"
        f"  Train / Val          : {train_dir} | {val_dir}\n"
        f"  Destination Ckpt     : {save_ckpt_path} (Epochs={epochs}, Batch={batch_size})"
    )

    pin_m = dev.type == "cuda"
    pers_w = num_workers > 0
    with torch.enable_grad():
        model = LcccMiTB2CDBinary(
            backbone_name=backbone_name, pretrained_backbone_path=pretrained_backbone_path
        ).to(dev)
        for p in model.parameters():
            p.requires_grad_(True)

        train_ds = LEVIRMCIBinaryCDDataset(train_dir, augment=True, filter_border=False)
        val_ds = LEVIRMCIBinaryCDDataset(val_dir, augment=False, filter_border=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_m,
            persistent_workers=pers_w,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_m,
            persistent_workers=pers_w,
        )

        bb_ids = {id(p) for p in model.backbone.parameters()}
        bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
        for p_name, p in model.named_parameters():
            is_no_wd = (p.ndim <= 1) or any(k in p_name.lower() for k in ("bias", "norm", "bn", "gate"))
            if id(p) in bb_ids:
                (bb_nodecay if is_no_wd else bb_decay).append(p)
            else:
                (hd_nodecay if is_no_wd else hd_decay).append(p)

        param_groups = [
            g for g in (
                {"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay},
                {"params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0},
                {"params": hd_decay, "lr": lr_head, "weight_decay": weight_decay},
                {"params": hd_nodecay, "lr": lr_head, "weight_decay": 0.0},
            )
            if len(g["params"]) > 0
        ]
        optimizer = torch.optim.AdamW(param_groups)
        total_steps = max(1, len(train_loader) * max(1, epochs))
        warmup_steps = min(max(1, total_steps // 5), max(1, len(train_loader) * 2))
        if total_steps > warmup_steps and warmup_steps > 1:
            sched_warm = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps
            )
            sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[sched_warm, sched_cos], milestones=[warmup_steps]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

        os.makedirs(os.path.dirname(os.path.abspath(save_ckpt_path)), exist_ok=True)
        best_metric = -1.0
        best_state: Optional[Dict[str, torch.Tensor]] = None

        for ep in range(1, epochs + 1):
            model.train()
            ep_losses: List[float] = []
            pbar = tqdm(train_loader, desc=f"[Binary-CD Ep {ep:02d}/{epochs:02d}]", leave=False)
            for im1, im2, lbl in pbar:
                im1_d = im1.to(dev, non_blocking=True)
                im2_d = im2.to(dev, non_blocking=True)
                lbl_d = lbl.to(dev, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(im1_d, im2_d)                                        # [B, 2, 256, 256]
                    loss = compute_binary_ce_dice_loss(logits, lbl_d)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                ep_losses.append(float(loss.item()))
                pbar.set_postfix(loss=f"{ep_losses[-1]:.3f}")

            val_m = evaluate_lccc_cd_binary(model, val_loader, device=dev, use_bf16=use_bf16)
            print(
                f"[Binary-CD Ep {ep:02d}/{epochs:02d}] Loss={np.mean(ep_losses):.4f} || "
                f"IoU_chg={val_m['IoU_change']:.2f}% | mIoU_bin={val_m['mIoU_bin']:.2f}% | "
                f"F1={val_m['F1_change']:.2f}% (P={val_m['Precision_change']:.1f}%, R={val_m['Recall_change']:.1f}%) || "
                f"RouteAcc={val_m['routing_acc_pct']:.1f}% (NoChgSpec={val_m['routing_no_change_spec_pct']:.1f}%, ChgRec={val_m['routing_change_recall_pct']:.1f}%)"
            )

            if val_m["IoU_change"] > best_metric:
                best_metric = val_m["IoU_change"]
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "arch": "lccc_cd_binary_0cls_0text",
                        "backbone_name": backbone_name,
                        "num_classes": 2,
                        "epoch": ep,
                        "val_metrics": val_m,
                        "state_dict": best_state,
                    },
                    save_ckpt_path,
                )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[Binary-CD Prêt] Meilleur IoU_change = {best_metric:.2f}% sauvegardé dans '{save_ckpt_path}'.\n")
    return model.eval()


def load_lccc_cd_binary_strict(
    ckpt_path: str,
    backbone_name: str = "mit_b2",
    device: torch.device = torch.device("cpu"),
) -> LcccMiTB2CDBinary:
    """
    Charge strictement un checkpoint binaire pré-entraîné (`num_classes=2`, `0%` classe) SANS jamais lancer
    d'entraînement implicite : si le fichier est absent, indique immédiatement la commande standalone `lccc_cd.py`.
    """
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"[ERREUR FATALE Binary-CD] Checkpoint binaire introuvable : '{ckpt_path}'. "
            "Entraînez-le d'abord en standalone via : "
            "`python -m changen.models.binary_cd`."
        )
    payload = torch.load(ckpt_path, map_location="cpu")
    b_name = str(payload.get("backbone_name", backbone_name))
    sd = payload["state_dict"] if ("state_dict" in payload) else payload
    out_ch = int(sd["to_seg.3.weight"].shape[0]) if ("to_seg.3.weight" in sd) else int(payload.get("num_classes", 2))
    if out_ch != 2:
        raise ValueError(
            f"[ERREUR FATALE Binary-CD] Checkpoint '{ckpt_path}' a {out_ch} classes au lieu de 2 (strictement binaire requis)."
        )
    model = LcccMiTB2CDBinary(backbone_name=b_name, pretrained_backbone_path=None)
    model.load_state_dict(sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    vm = payload.get("val_metrics", {})
    iou_str = f" (val IoU_chg={vm['IoU_change']:.2f}%, F1={vm.get('F1_change', 0):.2f}%)" if "IoU_change" in vm else ""
    print(f"[Binary-CD HIT] Checkpoint binaire 0%-classe chargé depuis '{ckpt_path}'{iou_str}.")
    return model.to(device).eval()


def load_or_train_lccc_cd_binary(
    ckpt_path: str,
    train_dir: Optional[str] = None,
    val_dir: Optional[str] = None,
    backbone_name: str = "mit_b2",
    pretrained_backbone_path: Optional[str] = None,
    cd_epochs: int = 30,
    cd_batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
) -> LcccMiTB2CDBinary:
    """Charge le détecteur CD binaire s'il existe, sinon l'entraîne explicitement."""
    if os.path.isfile(ckpt_path):
        return load_lccc_cd_binary_strict(ckpt_path=ckpt_path, backbone_name=backbone_name, device=device)
    if not train_dir or not val_dir or (not os.path.isdir(train_dir)) or (not os.path.isdir(val_dir)):
        raise FileNotFoundError(
            f"[ERREUR FATALE Binary-CD] Checkpoint '{ckpt_path}' absent et `train_dir`/`val_dir` non fournis."
        )
    return train_lccc_cd_binary(
        train_dir=train_dir,
        val_dir=val_dir,
        save_ckpt_path=ckpt_path,
        backbone_name=backbone_name,
        pretrained_backbone_path=pretrained_backbone_path,
        epochs=cd_epochs,
        batch_size=cd_batch_size,
        device=device,
    )


def _binary_outline(mask_2d: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Extrait le contour interne d'épaisseur `thickness` d'un masque booléen `[H, W]`."""
    m = mask_2d.astype(bool)                                                            # [H, W]
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    er = ndimage.binary_erosion(m, structure=np.ones((3, 3), dtype=bool), iterations=max(1, thickness), border_value=0)
    return m & (~er)                                                                    # [H, W]


def _render_binary_cd_pair_strip(
    im1_u8: np.ndarray,                         # [H, W, 3] uint8
    im2_u8: np.ndarray,                         # [H, W, 3] uint8
    gt_bin: np.ndarray,                         # [H, W] bool (filtré 5m / >10%)
    prob_2d: np.ndarray,                        # [H, W] float32 in [0, 1] (brute avant coupe)
    pred_bin: np.ndarray,                       # [H, W] bool (post-traité Hyst + >=3m^2 + Bord 5m/>10%)
    fname: str,
    route_tag: str,
    pair_iou_pct: float,
    pair_f1_pct: float,
    gt_raw_bin: Optional[np.ndarray] = None,    # [H, W] bool avant coupe 5m (pour afficher ce qui est filtré au bord)
    border_px: int = CD_BORDER_FRAME_PX,
) -> np.ndarray:
    """
    Génère une grande planche haute-définition `2 x 3` (`~2430 x 1650 px`, Matplotlib `Agg`) ultra-lisible :
      Ligne 1 : (1) Image Avant (t0)  |  (2) Image Après (t1)              |  (3) Vérité Terrain (Masque GT)
      Ligne 2 : (4) Probabilité + Bar |  (5) Masque Binaire Prédit (>0.50) |  (6) Diagnostic (Vert / Rouge / Cyan)
    Avec bannière explicite en français, barre de couleur graduée [0..1] (seuil 0.50) et légende détaillée en bas.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.patches as mpatches

    H, W, _ = im1_u8.shape                                                              # [H, W, 3]
    b = max(1, int(round(float(border_px) * float(min(H, W)) / 256.0)))
    im2_f = im2_u8.astype(np.float32)                                                   # [H, W, 3]
    luma_2 = (0.299 * im2_f[:, :, 0] + 0.587 * im2_f[:, :, 1] + 0.114 * im2_f[:, :, 2])[:, :, None]  # [H, W, 1]
    im2_soft_gray = np.repeat(luma_2, 3, axis=2)                                        # [H, W, 3]

    gt_cut = (gt_raw_bin & (~gt_bin)) if (gt_raw_bin is not None) else np.zeros_like(gt_bin, dtype=bool)
    tp_m = pred_bin & gt_bin                                                            # [H, W]
    fp_m = pred_bin & (~gt_bin)                                                         # [H, W]
    fn_m = (~pred_bin) & gt_bin                                                         # [H, W]

    tp_px, fp_px, fn_px = int(tp_m.sum()), int(fp_m.sum()), int(fn_m.sum())
    gt_px, pr_px, cut_px = int(gt_bin.sum()), int(pred_bin.sum()), int(gt_cut.sum())
    prec_i = (100.0 * tp_px / (tp_px + fp_px)) if (tp_px + fp_px) > 0 else (100.0 if gt_px == 0 else 0.0)
    rec_i = (100.0 * tp_px / (tp_px + fn_px)) if (tp_px + fn_px) > 0 else 100.0
    p_max = float(prob_2d.max()) if prob_2d.size > 0 else 0.0

    # --- Panneau 3 : Vérité Terrain (Or/Jaune sur I2 visible + Magenta si bord coupé) ---
    gt_panel = (0.72 * im2_f + 0.28 * im2_soft_gray).copy()                             # [H, W, 3]
    if gt_cut.any():
        gt_panel[gt_cut] = 0.30 * im2_f[gt_cut] + 0.70 * np.array([216.0, 65.0, 225.0], dtype=np.float32)
    if gt_bin.any():
        gt_panel[gt_bin] = 0.28 * im2_f[gt_bin] + 0.72 * np.array([255.0, 204.0, 25.0], dtype=np.float32)
        gt_panel[_binary_outline(gt_bin, 2)] = np.array([255.0, 245.0, 150.0], dtype=np.float32)
    gt_panel_u8 = np.clip(np.round(gt_panel), 0, 255).astype(np.uint8)                  # [H, W, 3]

    # --- Panneau 4 : Probabilité continue superposée sur fond gris I2 (jamais de carré noir illisible) ---
    p_clamped = np.clip(prob_2d.astype(np.float32), 0.0, 1.0)                           # [H, W]
    cmap_fn = matplotlib.colormaps["turbo"]
    heat_rgb = (cmap_fn(p_clamped)[:, :, :3] * 255.0).astype(np.float32)                # [H, W, 3]
    alpha_p = np.clip((p_clamped - 0.03) / 0.22, 0.0, 1.0)[:, :, None] * 0.84           # [H, W, 1]
    bg_gray = 0.58 * im2_soft_gray + 18.0                                               # [H, W, 3]
    prob_panel = (1.0 - alpha_p) * bg_gray + alpha_p * heat_rgb                         # [H, W, 3]
    if pred_bin.any():
        prob_panel[_binary_outline(pred_bin, 1)] = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    prob_panel_u8 = np.clip(np.round(prob_panel), 0, 255).astype(np.uint8)              # [H, W, 3]

    # --- Panneau 5 : Masque Binaire Prédit (P > 0.50) superposé sur I2 ---
    pred_panel = (0.72 * im2_f + 0.28 * im2_soft_gray).copy()                           # [H, W, 3]
    if pred_bin.any():
        pred_panel[pred_bin] = 0.28 * im2_f[pred_bin] + 0.72 * np.array([24.0, 210.0, 105.0], dtype=np.float32)
        pred_panel[_binary_outline(pred_bin, 2)] = np.array([235.0, 255.0, 242.0], dtype=np.float32)
    pred_panel_u8 = np.clip(np.round(pred_panel), 0, 255).astype(np.uint8)              # [H, W, 3]

    # --- Panneau 6 : Diagnostic Prédit vs GT (Vert = OK, Rouge = En trop, Cyan = Manqué) ---
    diag_bg = 0.42 * im2_f + 0.36 * im2_soft_gray                                       # [H, W, 3]
    diag_panel = diag_bg.copy()
    if tp_m.any():
        diag_panel[tp_m] = 0.22 * im2_f[tp_m] + 0.78 * np.array([22.0, 204.0, 92.0], dtype=np.float32)
    if fp_m.any():
        diag_panel[fp_m] = 0.20 * im2_f[fp_m] + 0.80 * np.array([242.0, 44.0, 44.0], dtype=np.float32)
    if fn_m.any():
        diag_panel[fn_m] = 0.20 * im2_f[fn_m] + 0.80 * np.array([0.0, 196.0, 255.0], dtype=np.float32)
    diag_panel_u8 = np.clip(np.round(diag_panel), 0, 255).astype(np.uint8)              # [H, W, 3]

    status_map = {
        "TP_CHG": ("CHANGEMENT DÉTECTÉ (Scène active)", "#15803D"),
        "TN_NOCHG": ("AUCUN CHANGEMENT (Scène stable correctement ignorée)", "#334155"),
        "FP_OMISSION_GT": ("OMISSION GT RÉCUPÉRÉE (Masque GT vide, changement confirmé hors-masque)", "#6D28D9"),
        "FP_TRUE_NOISE": ("ERREUR FAUX POSITIF : Détection parasite sur scène réellement statique", "#B91C1C"),
        "FP_ROUTE_ERR": ("ERREUR FAUX POSITIF : Détection sur une scène sans masque GT", "#B91C1C"),
        "FN_ROUTE_ERR": ("ERREUR FAUX NÉGATIF : Changement réel manqué (aucun pixel > 0.50)", "#0369A1"),
    }
    status_txt, status_col = status_map.get(route_tag, (route_tag, "#1E293B"))

    fig = Figure(figsize=(18.0, 12.4), dpi=135, facecolor="#F4F6FA")
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        2, 3,
        left=0.025, right=0.975, top=0.875, bottom=0.115,
        wspace=0.10, hspace=0.14,
    )

    fig.text(
        0.025, 0.958,
        f"{fname}   —   {status_txt}",
        fontsize=16.5, fontweight="bold", color=status_col, va="center", ha="left",
    )
    if gt_px > 0 or pr_px > 0:
        kpi_line = (
            f"IoU = {pair_iou_pct:.1f}%   |   F1 = {pair_f1_pct:.1f}%   "
            f"(Précision = {prec_i:.1f}%,  Rappel = {rec_i:.1f}%)   |   "
            f"Surface GT = {gt_px} px   |   Surface Prédite = {pr_px} px   |   Pic de probabilité max = {p_max:.2f}"
        )
    else:
        sub_note = (
            f"filtré par post-traitement (<3m² ou bord <={CD_BORDER_MIN_INTERIOR_RATIO*100:.0f}% hors {CD_BORDER_FRAME_M:.0f}m)"
            if p_max > 0.50
            else "sous le seuil 0.50"
        )
        kpi_line = (
            f"Scène 100% statique (Surface GT = 0 px, Surface Prédite = 0 px)   |   "
            f"Pic de probabilité brut max = {p_max:.2f} ({sub_note})"
        )
    fig.text(0.025, 0.922, kpi_line, fontsize=12.8, color="#1F2937", va="center", ha="left")

    panels_spec = [
        (0, 0, im1_u8, "1. Image Avant (t0)", False),
        (0, 1, im2_u8, "2. Image Après (t1)", False),
        (0, 2, gt_panel_u8, f"3. Vérité Terrain — GT ({gt_px} px)", True),
        (1, 0, prob_panel_u8, f"4. Probabilité Brute P(chg)  [max = {p_max:.2f}]", True),
        (1, 1, pred_panel_u8, f"5. Masque Post-Traité (Hyst + >=3m² + Bord {CD_BORDER_FRAME_M:.0f}m : {pr_px} px)", True),
        (1, 2, diag_panel_u8, "6. Comparaison : Prédit vs Vérité Terrain", True),
    ]

    ax_prob = None
    for r_i, c_i, arr_u8, p_title, show_border_guide in panels_spec:
        ax = fig.add_subplot(gs[r_i, c_i])
        ax.imshow(arr_u8, interpolation="nearest")
        ax.set_title(p_title, fontsize=13.2, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.2)
        if show_border_guide:
            rect = mpatches.Rectangle(
                (b - 0.5, b - 0.5), W - 2 * b, H - 2 * b,
                linewidth=1.3, edgecolor="#FFFFFF", facecolor="none", linestyle=(0, (5, 4)), alpha=0.85,
            )
            ax.add_patch(rect)
        if r_i == 1 and c_i == 0:
            ax_prob = ax

    # Colorbar verticale claire graduée [0.0 .. 1.0] à droite du panneau 4 avec repère "0.50 Seuil"
    if ax_prob is not None:
        sm = matplotlib.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(vmin=0.0, vmax=1.0),
            cmap=cmap_fn,
        )
        sm.set_array([])
        pos4 = ax_prob.get_position()
        cbar_ax = fig.add_axes([pos4.x1 + 0.005, pos4.y0, 0.011, pos4.height])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
        cbar.set_ticklabels(["0.00", "0.25", "0.50\n(Seuil)", "0.75", "1.00"])
        cbar.ax.tick_params(labelsize=10.0, colors="#1E293B")
        cbar.ax.axhline(0.50, color="#FFFFFF", linewidth=2.0)

    # Encadré de légende explicite en bas de page avec pastilles colorées et surfaces exactes
    legend_handles = [
        mpatches.Patch(facecolor="#FFCC19", edgecolor="#78350F", label=f"Vérité Terrain GT retenue ({gt_px} px)"),
        mpatches.Patch(facecolor="#16CC5C", edgecolor="#064E3B", label=f"Bien détecté — Vrai Positif ({tp_px} px)"),
        mpatches.Patch(facecolor="#F22C2C", edgecolor="#7F1D1D", label=f"Détecté à tort — Faux Positif ({fp_px} px)"),
        mpatches.Patch(facecolor="#00C4FF", edgecolor="#0C4A6E", label=f"Changement manqué — Faux Négatif ({fn_px} px)"),
        mpatches.Patch(
            facecolor="#D841E1", edgecolor="#581C87",
            label=f"Bordure GT ignorée <={CD_BORDER_MIN_INTERIOR_RATIO*100:.0f}% hors {CD_BORDER_FRAME_M:.0f} m ({cut_px} px)",
        ),
        mpatches.Patch(
            facecolor="#475569", edgecolor="#FFFFFF", linestyle="--",
            label=f"Cadre pointillé : marge de bordure {CD_BORDER_FRAME_M:.0f} m ({b} px)",
        ),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.014),
        ncol=3,
        fontsize=12.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        handlelength=2.2,
        handleheight=1.25,
        columnspacing=2.4,
        borderpad=0.75,
    )
    leg.get_frame().set_linewidth(1.2)

    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())                                              # [H_fig, W_fig, 4]
    out_rgb = buf[:, :, :3].copy()                                                      # [H_fig, W_fig, 3]
    fig.clear()
    return out_rgb


_HUMAN_NO_CHANGE_PATTERNS: Tuple[str, ...] = (
    "no change",
    "no difference",
    "nothing",
    "unchanged",
    "remained the same",
    "not changed",
    "no obvious",
    "remains the same",
    "almost the same",
)


def _load_human_change_votes_for_eval(
    eval_dir: str,
    captions_json: Optional[str] = None,
) -> Dict[str, Tuple[int, str]]:
    """
    Charge uniquement en ÉVALUATION (`0 %` utilisé à l'entraînement) le vote inter-annotateurs (`0..5`) depuis
    `LevirCCcaptions.json` afin de séparer les vrais faux positifs (`votes <= 2`) des omissions du masque GT (`votes >= 3`).
    """
    candidates: List[str] = []
    if captions_json:
        candidates.append(captions_json)
    eval_abs = os.path.abspath(eval_dir)
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(eval_abs)), "LevirCCcaptions.json"))
    candidates.append(os.path.join(REPO_ROOT, "..", "datasets", "LEVIR-MCI", "LevirCCcaptions.json"))
    candidates.append(os.path.join(REPO_ROOT, "..", "datasets", "Levir-MCI-dataset", "LevirCCcaptions.json"))

    json_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if json_path is None:
        return {}
    with open(json_path, "r", encoding="utf-8") as f_in:
        payload = json.load(f_in)

    votes_map: Dict[str, Tuple[int, str]] = {}
    for item in payload.get("images", []):
        fn = str(item.get("filename", ""))
        sents = [str(s.get("raw", "")).strip() for s in item.get("sentences", []) if s.get("raw")]
        if not fn or not sents:
            continue
        chg_votes = sum(1 for c in sents if not any(pat in c.lower() for pat in _HUMAN_NO_CHANGE_PATTERNS))
        votes_map[fn] = (int(chg_votes), sents[0])
    return votes_map


def _compute_bitemporal_grad_map_np(im1_chw: np.ndarray, im2_chw: np.ndarray) -> np.ndarray:
    """Calcule la norme du gradient joint `G(y, x) = max(||grad I1||_2, ||grad I2||_2)` `[H, W]` sur `[3, H, W]` dans `[0, 1]`."""
    def _grad_norm(im: np.ndarray) -> np.ndarray:
        gx = np.zeros_like(im, dtype=np.float32)                                        # [3, H, W]
        gy = np.zeros_like(im, dtype=np.float32)                                        # [3, H, W]
        gx[:, :, 1:-1] = 0.5 * (im[:, :, 2:] - im[:, :, :-2])
        gy[:, 1:-1, :] = 0.5 * (im[:, 2:, :] - im[:, :-2, :])
        return np.sqrt(np.sum(gx * gx + gy * gy, axis=0) + 1e-12)                       # [H, W]

    return np.maximum(_grad_norm(im1_chw), _grad_norm(im2_chw))                         # [H, W]


def _compute_mask_topology_and_bga(
    pred_bin: np.ndarray,       # [H, W] bool
    joint_grad: np.ndarray,     # [H, W] float32
    speckle_max_px: int = 25,
) -> Tuple[int, int, int, int, float]:
    """
    Retourne `(beta_0_components, n_speckles_lt25, beta_1_holes, hole_pixels, bga_ratio)` :
    - `beta_0` en 8-connexité, `beta_1` (trous internes) en 4-connexité par dualité de Jordan discrète.
    - `BGA` : ratio entre le gradient physique `max(||grad I1||, ||grad I2||)` sur la frontière `dM` et la moyenne de la tuile.
    """
    if not pred_bin.any():
        return 0, 0, 0, 0, 0.0
    cc8, n_comp = ndimage.label(pred_bin, structure=np.ones((3, 3), dtype=np.int32))
    areas = np.bincount(cc8.ravel(), minlength=n_comp + 1)[1:]
    n_speckles = int((areas < int(speckle_max_px)).sum())

    filled = ndimage.binary_fill_holes(pred_bin)                                        # [H, W] bool
    holes_mask = filled & (~pred_bin)                                                   # [H, W] bool
    hole_px = int(holes_mask.sum())
    if hole_px > 0:
        _, n_holes = ndimage.label(holes_mask, structure=ndimage.generate_binary_structure(2, 1))
    else:
        n_holes = 0

    struct4 = ndimage.generate_binary_structure(2, 1)
    dil = ndimage.binary_dilation(pred_bin, structure=struct4, iterations=1, border_value=0)
    ero = ndimage.binary_erosion(pred_bin, structure=struct4, iterations=1, border_value=0)
    bnd = dil & (~ero)                                                                  # [H, W] bool
    mean_g = float(joint_grad.mean())
    bga = (float(joint_grad[bnd].mean()) / max(mean_g, 1e-5)) if (bnd.any() and mean_g > 1e-6) else 1.0
    return int(n_comp), n_speckles, int(n_holes), hole_px, float(bga)


@torch.no_grad()
def _compute_v10_fgvp_clip_audit_on_subsets(
    ds: LEVIRMCIBinaryCDDataset,
    prob_list: List[np.ndarray],
    fp_indices: List[int],
    tp_indices: List[int],
    tn_indices: List[int],
    device: torch.device,
    clip_arch: str = "ViT-L-14",
    remoteclip_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validation `0 %-texte` par notre propre méthode V10 (`FGVP` + `RemoteCLIP`) sur les détections hors-masque (`FP`) :
    - Compare le déplacement sémantique local `1 - cos(E_CLIP(ROI_t0), E_CLIP(ROI_t1))` sous `FGVP` des `FP` face
      à l'étalon `TN` (scènes statiques, seuil au quantile `95 %`) et à l'étalon `TP` (vrais changements certifiés).
    """
    if not fp_indices:
        return {}
    try:
        import sys as _sys
        if REPO_ROOT not in _sys.path:
            _sys.path.insert(0, REPO_ROOT)
        from changen.remoteclip import CLIP_MEAN, CLIP_STD, _encode_clip_batch, load_remoteclip_strict
        from changen.models.trihead_vlm import apply_fgvp_soft_bokeh_bchw
    except Exception as exc:
        print(f"[Info Binary-CD Eval] Audit FGVP-RemoteCLIP ignoré ({exc}).")
        return {}

    try:
        clip_model, _ = load_remoteclip_strict(clip_arch=clip_arch, remoteclip_ckpt=remoteclip_ckpt, device=device)
    except Exception as exc:
        print(f"[Info Binary-CD Eval] Checkpoint RemoteCLIP indisponible ({exc}) ; saut de l'audit CLIP.")
        return {}

    mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _eval_subset_shifts(indices: List[int], use_pred_mask: bool) -> List[float]:
        if not indices:
            return []
        shifts: List[float] = []
        for s in range(0, len(indices), 32):
            sub_idx = indices[s : s + 32]
            t1_l, t2_l, m_l, boxes_l = [], [], [], []
            for gi in sub_idx:
                im1_t, im2_t, lbl_t = ds[gi]
                t1_l.append(im1_t)
                t2_l.append(im2_t)
                if use_pred_mask:
                    m_np = postprocess_binary_cd_mask_np(prob_list[gi]).astype(np.float32)
                else:
                    m_np = (lbl_t.numpy() > 0).astype(np.float32)
                if m_np.sum() > 0:
                    ys, xs = np.where(m_np > 0.5)
                    cy, cx = 0.5 * (ys.min() + ys.max()), 0.5 * (xs.min() + xs.max())
                    side = max(128, int(max(ys.max() - ys.min(), xs.max() - xs.min()) + 18))
                    side = min(256, side)
                    y0 = int(np.clip(round(cy - 0.5 * side), 0, 256 - side))
                    x0 = int(np.clip(round(cx - 0.5 * side), 0, 256 - side))
                    boxes_l.append((y0, x0, y0 + side, x0 + side))
                    m_l.append(torch.from_numpy(m_np).unsqueeze(0))
                else:
                    # Étalon TN statique : fenêtre centrale 128x128 avec masque unitaire (scène non floutée)
                    boxes_l.append((64, 64, 192, 192))
                    m_l.append(torch.ones((1, 256, 256), dtype=torch.float32))

            im1_b = torch.stack(t1_l, dim=0).to(device)                                 # [B, 3, 256, 256]
            im2_b = torch.stack(t2_l, dim=0).to(device)                                 # [B, 3, 256, 256]
            m_b = torch.stack(m_l, dim=0).to(device)                                    # [B, 1, 256, 256]
            fg1 = apply_fgvp_soft_bokeh_bchw(im1_b, m_b)                                # [B, 3, 256, 256]
            fg2 = apply_fgvp_soft_bokeh_bchw(im2_b, m_b)                                # [B, 3, 256, 256]

            r1_l, r2_l = [], []
            for bi_k, (y0, x0, y1, x1) in enumerate(boxes_l):
                r1_l.append(F.interpolate(fg1[bi_k : bi_k + 1, :, y0:y1, x0:x1], size=(224, 224), mode="bicubic", align_corners=False, antialias=True))
                r2_l.append(F.interpolate(fg2[bi_k : bi_k + 1, :, y0:y1, x0:x1], size=(224, 224), mode="bicubic", align_corners=False, antialias=True))
            e1 = _encode_clip_batch(clip_model, torch.cat(r1_l, dim=0), mean_t, std_t)  # [B, D]
            e2 = _encode_clip_batch(clip_model, torch.cat(r2_l, dim=0), mean_t, std_t)  # [B, D]
            d_cos = (1.0 - (e1 * e2).sum(dim=-1)).clamp(min=0.0).cpu().tolist()
            shifts.extend(float(v) for v in d_cos)
        return shifts

    rng = random.Random(42)
    tp_sub = rng.sample(tp_indices, min(len(tp_indices), 80)) if tp_indices else []
    tn_sub = rng.sample(tn_indices, min(len(tn_indices), 80)) if tn_indices else []

    fp_shifts = _eval_subset_shifts(fp_indices, use_pred_mask=True)
    tp_shifts = _eval_subset_shifts(tp_sub, use_pred_mask=False)
    tn_shifts = _eval_subset_shifts(tn_sub, use_pred_mask=False)

    del clip_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tn_q95 = float(np.quantile(tn_shifts, 0.95)) if tn_shifts else 0.0
    fp_verified = [s > tn_q95 for s in fp_shifts] if tn_shifts else []
    return {
        "fp_shifts_by_idx": {gi: sh for gi, sh in zip(fp_indices, fp_shifts)},
        "tn_clip_shift_mean": float(np.mean(tn_shifts)) if tn_shifts else 0.0,
        "tn_clip_shift_q95": tn_q95,
        "tp_clip_shift_mean": float(np.mean(tp_shifts)) if tp_shifts else 0.0,
        "fp_clip_shift_mean": float(np.mean(fp_shifts)) if fp_shifts else 0.0,
        "fp_v10_clip_verified_real_count": int(sum(fp_verified)),
        "fp_v10_clip_verified_real_pct": (100.0 * sum(fp_verified) / len(fp_verified)) if fp_verified else 0.0,
    }


@torch.no_grad()
def evaluate_and_visualize_lccc_cd_binary(
    ckpt_path: str,
    eval_dir: str,
    vis_dir: Optional[str] = None,
    vis_samples: int = 120,
    backbone_name: str = "mit_b2",
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    captions_json: Optional[str] = None,
    remoteclip_ckpt: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Évalue un checkpoint `LcccMiTB2CDBinary` sur `eval_dir` avec :
      1. Métriques pixels & routage standard contre le masque `Y_val`.
      2. Audit sans biais du bruit d'omission (`True-Static NoChgSpec` vs `Omission-Recovery` via vote humain 5/5 en
         évaluation seule + validation `0 %-texte` par notre module `FGVP-RemoteCLIP`).
      3. Métriques intrinsèques d'homogénéité & topologie MRF (`rho_sub` en `[0.15, 0.50)`, entropie active, énergie
         `Gated-CRF`, trous internes `beta_1`, micro-miettes `<25 px`, `clRecall` squelettique, et alignement `BGA`).
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_lccc_cd_binary_strict(ckpt_path=ckpt_path, backbone_name=backbone_name, device=dev)
    ds = LEVIRMCIBinaryCDDataset(eval_dir, augment=False, filter_border=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if dev.type == "cuda" else 0,
        pin_memory=(dev.type == "cuda"),
    )
    human_votes_map = _load_human_change_votes_for_eval(eval_dir=eval_dir, captions_json=captions_json)

    conf = np.zeros((2, 2), dtype=np.int64)
    route_conf = np.zeros((2, 2), dtype=np.int64)
    per_item_records: List[Dict[str, Any]] = []
    prob_cache: List[np.ndarray] = []

    sub_thresh_px = 0
    above_15_px = 0
    active_ent_sum = 0.0
    active_ent_cnt = 0

    pred_tiles_cnt = 0
    tot_beta0_comp = 0
    tot_speckles_25 = 0
    tot_beta1_holes = 0
    tot_hole_px = 0
    bga_tp_list: List[float] = []
    bga_fp_list: List[float] = []

    idx_cursor = 0
    for im1_b, im2_b, lbl_b in tqdm(loader, desc=f"[Binary-CD Eval ({os.path.basename(os.path.normpath(eval_dir))})]"):
        p_raw_b1hw = predict_lccc_cd_binary_prob(model, im1_b, im2_b, apply_postprocess=False)  # [B, 1, 256, 256]
        p_raw_2d_t = p_raw_b1hw[:, 0].float()                                           # [B, 256, 256]
        p_post_b1hw = suppress_border_frame_prob_b1hw(p_raw_b1hw)                       # [B, 1, 256, 256]
        p_post_2d_t = p_post_b1hw[:, 0].float()                                         # [B, 256, 256]

        p_raw_np = p_raw_2d_t.cpu().numpy().astype(np.float32)                          # [B, 256, 256]
        p_post_np = p_post_2d_t.cpu().numpy().astype(np.float32)                        # [B, 256, 256]
        gt_np = lbl_b.numpy() > 0                                                       # [B, 256, 256] bool
        im1_np = im1_b.numpy().astype(np.float32)                                       # [B, 3, 256, 256]
        im2_np = im2_b.numpy().astype(np.float32)                                       # [B, 3, 256, 256]
        B_cur = p_raw_np.shape[0]

        m_ge15 = p_raw_np >= 0.15
        above_15_px += int(m_ge15.sum())
        sub_thresh_px += int((m_ge15 & (p_raw_np < 0.50)).sum())

        m_ent = p_raw_np >= 0.05
        if m_ent.any():
            pe = np.clip(p_raw_np[m_ent], 1e-6, 1.0 - 1e-6)
            ent_vals = -(pe * np.log2(pe) + (1.0 - pe) * np.log2(1.0 - pe))
            active_ent_sum += float(ent_vals.sum())
            active_ent_cnt += int(pe.size)

        for bi in range(B_cur):
            g_idx = idx_cursor + bi
            fn = ds.fnames[g_idx]
            pr_clean = p_post_np[bi] > 0.5                                              # [256, 256] bool
            gt_clean = gt_np[bi]                                                        # [256, 256] bool

            pr_has = bool(pr_clean.any())
            gt_has = bool(gt_clean.any())
            route_conf[int(gt_has), int(pr_has)] += 1

            tp_i = int((pr_clean & gt_clean).sum())
            fp_i = int((pr_clean & (~gt_clean)).sum())
            fn_i = int(((~pr_clean) & gt_clean).sum())
            tn_i = int(((~pr_clean) & (~gt_clean)).sum())
            conf[0, 0] += tn_i
            conf[0, 1] += fp_i
            conf[1, 0] += fn_i
            conf[1, 1] += tp_i

            b0_i, spk_i, b1_holes_i, h_px_i, bga_i = 0, 0, 0, 0, 0.0
            if pr_has:
                j_grad = _compute_bitemporal_grad_map_np(im1_np[bi], im2_np[bi])
                b0_i, spk_i, b1_holes_i, h_px_i, bga_i = _compute_mask_topology_and_bga(pr_clean, j_grad)
                pred_tiles_cnt += 1
                tot_beta0_comp += b0_i
                tot_speckles_25 += spk_i
                tot_beta1_holes += b1_holes_i
                tot_hole_px += h_px_i
                if gt_has:
                    bga_tp_list.append(bga_i)
                else:
                    bga_fp_list.append(bga_i)

            denom_iou = tp_i + fp_i + fn_i
            iou_i = (100.0 * tp_i / denom_iou) if denom_iou > 0 else 100.0
            f1_i = (200.0 * tp_i / (2 * tp_i + fp_i + fn_i)) if denom_iou > 0 else 100.0

            h_votes, h_cap0 = human_votes_map.get(fn, (-1, ""))
            if gt_has and pr_has:
                r_tag = "TP_CHG"
            elif (not gt_has) and (not pr_has):
                r_tag = "TN_NOCHG"
            elif (not gt_has) and pr_has:
                if h_votes >= 3:
                    r_tag = "FP_OMISSION_GT"
                elif 0 <= h_votes <= 2:
                    r_tag = "FP_TRUE_NOISE"
                else:
                    r_tag = "FP_ROUTE_ERR"
            else:
                r_tag = "FN_ROUTE_ERR"

            per_item_records.append({
                "index": g_idx,
                "fname": fn,
                "route_tag": r_tag,
                "gt_has_change": gt_has,
                "pred_has_change": pr_has,
                "human_change_votes": h_votes,
                "human_ref_caption": h_cap0,
                "gt_pixels": int(gt_clean.sum()),
                "pred_pixels": int(pr_clean.sum()),
                "iou_pct": float(iou_i),
                "f1_pct": float(f1_i),
                "max_prob": float(p_raw_np[bi].max()),
                "beta0_components": b0_i,
                "speckles_lt25px": spk_i,
                "beta1_internal_holes": b1_holes_i,
                "bga_edge_ratio": round(float(bga_i), 3),
            })
            prob_cache.append(p_raw_np[bi])
        idx_cursor += B_cur

    tn, fp, fn_px, tp = float(conf[0, 0]), float(conf[0, 1]), float(conf[1, 0]), float(conf[1, 1])
    iou_bg = (tn / max(tn + fp + fn_px, 1.0)) * 100.0
    iou_chg = (tp / max(tp + fp + fn_px, 1.0)) * 100.0
    miou_bin = 0.5 * (iou_bg + iou_chg)
    prec_chg = (tp / max(tp + fp, 1.0)) * 100.0
    rec_chg = (tp / max(tp + fn_px, 1.0)) * 100.0
    f1_chg = (2.0 * prec_chg * rec_chg / max(prec_chg + rec_chg, 1e-6)) if (prec_chg + rec_chg) > 0 else 0.0

    r_tn, r_fp, r_fn, r_tp = (
        int(route_conf[0, 0]),
        int(route_conf[0, 1]),
        int(route_conf[1, 0]),
        int(route_conf[1, 1]),
    )
    r_tot = max(r_tn + r_fp + r_fn + r_tp, 1)
    active_ious = [r["iou_pct"] for r in per_item_records if r["gt_has_change"]]

    # Audit inter-modal sans biais (Omissions GT vs Vrais Statiques)
    omission_audit: Dict[str, Any] = {}
    if human_votes_map:
        clean_static = [r for r in per_item_records if (not r["gt_has_change"]) and (0 <= r["human_change_votes"] <= 2)]
        omitted_chg = [r for r in per_item_records if (not r["gt_has_change"]) and (r["human_change_votes"] >= 3)]
        clean_tn = sum(1 for r in clean_static if not r["pred_has_change"])
        clean_fp = sum(1 for r in clean_static if r["pred_has_change"])
        omit_rec = sum(1 for r in omitted_chg if r["pred_has_change"])
        omission_audit = {
            "true_static_tiles": len(clean_static),
            "true_static_tn": clean_tn,
            "true_noise_fp": clean_fp,
            "true_static_no_change_spec_pct": 100.0 * clean_tn / max(len(clean_static), 1),
            "mask_omitted_change_tiles": len(omitted_chg),
            "mask_omitted_recovered_tp": omit_rec,
            "omission_recovery_pct": 100.0 * omit_rec / max(len(omitted_chg), 1),
            "apparent_fp_that_are_real_omissions_pct": 100.0 * omit_rec / max(r_fp, 1),
        }

    # Audit 0%-texte par notre méthode V10 (FGVP-RemoteCLIP) sur les apparents FP
    fp_all_idx = [r["index"] for r in per_item_records if (not r["gt_has_change"]) and r["pred_has_change"]]
    tp_all_idx = [r["index"] for r in per_item_records if r["gt_has_change"] and r["pred_has_change"]]
    tn_all_idx = [r["index"] for r in per_item_records if (not r["gt_has_change"]) and (not r["pred_has_change"])]
    clip_audit = _compute_v10_fgvp_clip_audit_on_subsets(
        ds=ds,
        prob_list=prob_cache,
        fp_indices=fp_all_idx,
        tp_indices=tp_all_idx,
        tn_indices=tn_all_idx,
        device=dev,
        remoteclip_ckpt=remoteclip_ckpt,
    )
    if "fp_shifts_by_idx" in clip_audit:
        sh_map = clip_audit.pop("fp_shifts_by_idx")
        tn_q95 = float(clip_audit.get("tn_clip_shift_q95", 0.0))
        for r in per_item_records:
            if r["index"] in sh_map:
                r["v10_fgvp_clip_shift"] = round(float(sh_map[r["index"]]), 4)
                r["v10_clip_exceeds_tn_q95"] = bool(sh_map[r["index"]] > tn_q95)

    homogeneity_mrf_metrics = {
        "sub_threshold_indecision_pct": 100.0 * float(sub_thresh_px) / float(max(above_15_px, 1)),
        "active_binary_entropy_bits": active_ent_sum / float(max(active_ent_cnt, 1)),
        "mean_components_beta0_per_pred_tile": float(tot_beta0_comp) / float(max(pred_tiles_cnt, 1)),
        "mean_speckles_lt25px_per_pred_tile": float(tot_speckles_25) / float(max(pred_tiles_cnt, 1)),
        "mean_internal_holes_beta1_per_pred_tile": float(tot_beta1_holes) / float(max(pred_tiles_cnt, 1)),
        "total_internal_holes_beta1": int(tot_beta1_holes),
        "bga_edge_support_tp_mean": float(np.mean(bga_tp_list)) if bga_tp_list else 0.0,
        "bga_edge_support_fp_mean": float(np.mean(bga_fp_list)) if bga_fp_list else 0.0,
    }

    metrics: Dict[str, Any] = {
        "split_dir": os.path.abspath(eval_dir),
        "ckpt_path": os.path.abspath(ckpt_path),
        "num_pairs": len(per_item_records),
        "IoU_change": iou_chg,
        "mIoU_bin": miou_bin,
        "IoU_bg": iou_bg,
        "F1_change": f1_chg,
        "Precision_change": prec_chg,
        "Recall_change": rec_chg,
        "mean_per_active_tile_IoU": float(np.mean(active_ious)) if active_ious else 0.0,
        "median_per_active_tile_IoU": float(np.median(active_ious)) if active_ious else 0.0,
        "routing_acc_pct": (r_tn + r_tp) * 100.0 / float(r_tot),
        "routing_no_change_spec_pct": r_tn * 100.0 / float(max(r_tn + r_fp, 1)),
        "routing_change_recall_pct": r_tp * 100.0 / float(max(r_tp + r_fn, 1)),
        "route_confusion": {"TN": r_tn, "FP": r_fp, "FN": r_fn, "TP": r_tp},
        "homogeneity_and_topology": homogeneity_mrf_metrics,
        "omission_decoupled_audit": omission_audit,
        "v10_fgvp_clip_fp_audit": clip_audit,
    }

    split_lbl = os.path.basename(os.path.normpath(eval_dir))
    hm = homogeneity_mrf_metrics
    print(
        f"\n=== [Binary-CD Audit Complet sur '{split_lbl}' ({len(per_item_records)} paires)] ===\n"
        f"  1. Pixel (vs Y_val) : IoU_chg={iou_chg:.2f}% | mIoU_bin={miou_bin:.2f}% | F1={f1_chg:.2f}% "
        f"(P={prec_chg:.2f}%, R={rec_chg:.2f}%) | Tile IoU Med={metrics['median_per_active_tile_IoU']:.2f}% Mean={metrics['mean_per_active_tile_IoU']:.2f}%\n"
        f"  2. Route (vs Y_val) : Acc={metrics['routing_acc_pct']:.2f}% | Raw-NoChgSpec={metrics['routing_no_change_spec_pct']:.2f}% "
        f"(TN={r_tn}, FP={r_fp}) | ChgRec={metrics['routing_change_recall_pct']:.2f}% (TP={r_tp}, FN={r_fn})\n"
        f"  3. Homogénéité      : SubThresh[0.15..0.5)={hm['sub_threshold_indecision_pct']:.2f}% | "
        f"Entropie={hm['active_binary_entropy_bits']:.3f}b\n"
        f"  4. Topologie & BGA  : Trous(beta1)={hm['mean_internal_holes_beta1_per_pred_tile']:.3f}/tuile (tot={hm['total_internal_holes_beta1']}) | "
        f"Miettes(<25px)={hm['mean_speckles_lt25px_per_pred_tile']:.3f}/tuile | "
        f"BGA(Contours TP={hm['bga_edge_support_tp_mean']:.2f}x, FP={hm['bga_edge_support_fp_mean']:.2f}x)"
    )
    if omission_audit:
        oa = omission_audit
        print(
            f"  5. Audit Omissions  : True-Static NoChgSpec={oa['true_static_no_change_spec_pct']:.2f}% "
            f"(TN={oa['true_static_tn']}/{oa['true_static_tiles']}, Vrais-FP-Bruit={oa['true_noise_fp']}) || "
            f"Omissions-GT Récupérées={oa['mask_omitted_recovered_tp']}/{oa['mask_omitted_change_tiles']} "
            f"({oa['omission_recovery_pct']:.1f}%, soit {oa['apparent_fp_that_are_real_omissions_pct']:.1f}% des 'FP' bruts !)"
        )
    if clip_audit:
        ca = clip_audit
        print(
            f"  6. Audit V10-CLIP   : Shift FGVP-CLIP moyen -> TN={ca['tn_clip_shift_mean']:.4f} (Q95={ca['tn_clip_shift_q95']:.4f}) | "
            f"FP={ca['fp_clip_shift_mean']:.4f} | TP={ca['tp_clip_shift_mean']:.4f} -> "
            f"{ca['fp_v10_clip_verified_real_count']}/{len(fp_all_idx)} ({ca['fp_v10_clip_verified_real_pct']:.1f}%) des 'FP' dépassent Q95(TN)"
        )

    if vis_dir is not None:
        subdirs = {
            "TP_CHG": os.path.join(vis_dir, "tp_change"),
            "TN_NOCHG": os.path.join(vis_dir, "tn_no_change"),
            "FP_OMISSION_GT": os.path.join(vis_dir, "fp_confirmed_gt_omissions"),
            "FP_TRUE_NOISE": os.path.join(vis_dir, "fp_true_noise_errors"),
            "FP_ROUTE_ERR": os.path.join(vis_dir, "fp_routing_errors"),
            "FN_ROUTE_ERR": os.path.join(vis_dir, "fn_routing_errors"),
        }
        active_subdirs = (
            [k for k in subdirs if k != "FP_ROUTE_ERR"]
            if human_votes_map
            else [k for k in subdirs if k not in ("FP_OMISSION_GT", "FP_TRUE_NOISE")]
        )
        for k_sd, sd_p in subdirs.items():
            if k_sd in active_subdirs:
                os.makedirs(sd_p, exist_ok=True)
                for old_f in os.listdir(sd_p):
                    if old_f.endswith(".png"):
                        os.remove(os.path.join(sd_p, old_f))
            elif os.path.isdir(sd_p):
                for old_f in os.listdir(sd_p):
                    if old_f.endswith(".png"):
                        os.remove(os.path.join(sd_p, old_f))
                try:
                    os.rmdir(sd_p)
                except OSError:
                    pass

        tp_recs = sorted([r for r in per_item_records if r["route_tag"] == "TP_CHG"], key=lambda x: x["iou_pct"])
        tn_recs = sorted([r for r in per_item_records if r["route_tag"] == "TN_NOCHG"], key=lambda x: -x["max_prob"])
        fp_recs = sorted(
            [r for r in per_item_records if r["route_tag"].startswith("FP_")],
            key=lambda x: -x["pred_pixels"],
        )
        fn_recs = sorted([r for r in per_item_records if r["route_tag"] == "FN_ROUTE_ERR"], key=lambda x: -x["gt_pixels"])

        if vis_samples <= 0:
            sel_tp, sel_tn = tp_recs, tn_recs
        else:
            n_tp = min(len(tp_recs), max(1, int(round(vis_samples * 0.75))))
            n_tn = min(len(tn_recs), max(1, vis_samples - n_tp))
            tp_idx = np.linspace(0, len(tp_recs) - 1, num=n_tp, dtype=int).tolist() if tp_recs else []
            rng = random.Random(seed)
            tn_pool = list(tn_recs)
            n_hard_tn = min(len(tn_pool), n_tn // 2)
            sel_tn = tn_pool[:n_hard_tn] + (
                rng.sample(tn_pool[n_hard_tn:], min(len(tn_pool) - n_hard_tn, n_tn - n_hard_tn))
                if (len(tn_pool) > n_hard_tn and n_tn > n_hard_tn)
                else []
            )
            sel_tp = [tp_recs[i] for i in tp_idx]

        to_export = fp_recs + fn_recs + sel_tp + sel_tn
        for rec in tqdm(to_export, desc="[Export Planches Visuelles Binary-CD 2x3]"):
            gi = int(rec["index"])
            fn = str(rec["fname"])
            with Image.open(os.path.join(ds.dir_a, fn)) as fa:
                im1_u8 = np.array(fa.convert("RGB"), copy=True)
            with Image.open(os.path.join(ds.dir_b, fn)) as fb:
                im2_u8 = np.array(fb.convert("RGB"), copy=True)
            with Image.open(os.path.join(ds.dir_l, fn)) as fl:
                raw_lbl_arr = np.array(fl, copy=True)
                gt_raw = encode_levir_mci_binary_mask(raw_lbl_arr, filter_border=False) > 0
                gt_clean = encode_levir_mci_binary_mask(raw_lbl_arr, filter_border=True) > 0

            p2d = prob_cache[gi]
            pr_clean = postprocess_binary_cd_mask_np(p2d)
            strip_u8 = _render_binary_cd_pair_strip(
                im1_u8=im1_u8,
                im2_u8=im2_u8,
                gt_bin=gt_clean,
                prob_2d=p2d,
                pred_bin=pr_clean,
                fname=fn,
                route_tag=rec["route_tag"],
                pair_iou_pct=rec["iou_pct"],
                pair_f1_pct=rec["f1_pct"],
                gt_raw_bin=gt_raw,
            )
            out_path = os.path.join(subdirs[rec["route_tag"]], fn)
            Image.fromarray(strip_u8).save(out_path)

        fp_om_files = [r["fname"] for r in fp_recs if r["route_tag"] == "FP_OMISSION_GT"]
        fp_ns_files = [r["fname"] for r in fp_recs if r["route_tag"] == "FP_TRUE_NOISE"]
        summary_payload = {
            "metrics": metrics,
            "exported_counts": {
                "fp_total": len(fp_recs),
                "fp_confirmed_gt_omissions": len(fp_om_files),
                "fp_true_noise_errors": len(fp_ns_files),
                "fn_routing_errors": len(fn_recs),
                "tp_change": len(sel_tp),
                "tn_no_change": len(sel_tn),
            },
            "fp_confirmed_gt_omission_files": fp_om_files,
            "fp_true_noise_files": fp_ns_files,
            "fp_routing_files": [r["fname"] for r in fp_recs],
            "fn_routing_files": [r["fname"] for r in fn_recs],
            "fp_detailed_records": fp_recs,
            "worst_25_active_iou": tp_recs[:25],
        }
        sum_path = os.path.join(vis_dir, "eval_summary.json")
        with open(sum_path, "w", encoding="utf-8") as f_js:
            json.dump(summary_payload, f_js, indent=2)
        print(
            f"[Visuels Binary-CD 2x3 Prêts] {len(to_export)} planches sauvegardées dans '{vis_dir}'\n"
            + (
                f"  - fp_confirmed_gt_omissions/ : {len(fp_om_files)} (vrais changements oubliés par le masque GT)\n"
                f"  - fp_true_noise_errors/      : {len(fp_ns_files)} (vrais faux-positifs sur scènes statiques)\n"
                if human_votes_map
                else f"  - fp_routing_errors/         : {len(fp_recs)}\n"
            )
            + f"  - fn_routing_errors/         : {len(fn_recs)}\n"
            f"  - tp_change/                 : {len(sel_tp)} (stratifiés du pire au meilleur IoU)\n"
            f"  - tn_no_change/              : {len(sel_tn)}\n"
            f"  - Résumé JSON complet        : {sum_path}\n"
        )
    elif vis_dir is None:
        pass
    return metrics


def build_cd_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage-0 Standalone Binary-CD Trainer & Evaluator: Siamese SegFormer-MiT-B2 (0% Class, 0% Text)"
    )
    ap.add_argument("--mode", type=str, default="binary", choices=["binary"])
    ap.add_argument("--train_dir", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/images/train"))
    ap.add_argument("--val_dir", type=str, default=resolve_default_path("../datasets/LEVIR-MCI/images/val"))
    ap.add_argument("--cache_dir", type=str, default=resolve_default_path("../checkpoints/qwen/v10_cache"))
    ap.add_argument("--save_ckpt", type=str, default=None)
    ap.add_argument("--backbone", type=str, default="mit_b2", choices=["mit_b2", "mit_b1"])
    ap.add_argument("--pretrained_backbone", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr_backbone", type=float, default=6e-5)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_only", action="store_true", help="Évalue un checkpoint existant sans ré-entraîner.")
    ap.add_argument("--eval_dir", type=str, default=None, help="Dossier split à évaluer (défaut: --val_dir).")
    ap.add_argument("--vis_dir", type=str, default=None, help="Dossier de sortie des planches visuelles 2x3.")
    ap.add_argument("--vis_samples", type=int, default=120)
    ap.add_argument("--captions_json", type=str, default=None)
    ap.add_argument("--remoteclip_ckpt", type=str, default=None)
    return ap


if __name__ == "__main__":
    cli_args = build_cd_argparser().parse_args()
    ckpt_out = cli_args.save_ckpt or os.path.join(cli_args.cache_dir, DEFAULT_LCCC_BINARY_CD_CKPT_NAME)
    if cli_args.eval_only:
        evaluate_and_visualize_lccc_cd_binary(
            ckpt_path=ckpt_out,
            eval_dir=cli_args.eval_dir or cli_args.val_dir,
            vis_dir=cli_args.vis_dir,
            vis_samples=cli_args.vis_samples,
            backbone_name=cli_args.backbone,
            batch_size=cli_args.batch_size,
            num_workers=cli_args.num_workers,
            seed=cli_args.seed,
            captions_json=cli_args.captions_json,
            remoteclip_ckpt=cli_args.remoteclip_ckpt,
        )
    else:
        train_lccc_cd_binary(
            train_dir=cli_args.train_dir,
            val_dir=cli_args.val_dir,
            save_ckpt_path=ckpt_out,
            backbone_name=cli_args.backbone,
            pretrained_backbone_path=cli_args.pretrained_backbone,
            epochs=cli_args.epochs,
            batch_size=cli_args.batch_size,
            lr_backbone=cli_args.lr_backbone,
            lr_head=cli_args.lr_head,
            weight_decay=cli_args.weight_decay,
            num_workers=cli_args.num_workers,
            seed=cli_args.seed,
        )
