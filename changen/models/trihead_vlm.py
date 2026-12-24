import contextlib
import copy
import inspect
import math
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

_ORIG_TORCH_SDPA = F.scaled_dot_product_attention
_ACTIVE_TRIHEAD_SDPA_OWNER: Optional["Qwen3VLTriHeadModel"] = None
_SDPA_HOOK_INSTALLED: bool = False


def _ensure_global_trihead_sdpa_wrapper() -> None:
    """Intercepte `F.scaled_dot_product_attention` uniquement pendant les passes LLM Tri-Head actives."""
    global _SDPA_HOOK_INSTALLED
    if _SDPA_HOOK_INSTALLED:
        return

    def _trihead_sdpa_wrapper(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        **sdpa_kw,
    ) -> torch.Tensor:
        owner = _ACTIVE_TRIHEAD_SDPA_OWNER
        if (
            owner is None
            or (not owner._adaln_enabled)
            or (owner._current_llm_layer_idx is None)
            or (owner._active_kv_salience is None)
        ):
            return _ORIG_TORCH_SDPA(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **sdpa_kw
            )
        return owner._apply_split_head_sdpa(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            layer_idx=owner._current_llm_layer_idx,
            **sdpa_kw,
        )

    F.scaled_dot_product_attention = _trihead_sdpa_wrapper
    torch.nn.functional.scaled_dot_product_attention = _trihead_sdpa_wrapper
    _SDPA_HOOK_INSTALLED = True


def unpack_cd_road_bldg_probs(m_cd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Décompose `m_cd` en `(p_road, p_bldg, p_tot)` de forme `[B, 1, H, W]` dans `[0, 1]` :
    - `[B, 2, H, W]` : canal 0 = `P_road`, canal 1 = `P_bldg` (format cache V10 LCCC-CD 3-classes).
    - `[B, 3, H, W]` : canal 0 = `P_bg`, canal 1 = `P_road`, canal 2 = `P_bldg`.
    - `[B, 1, H, W]` : masque scalaire `M_tot = P_road + P_bldg` (50% Focus / 50% Contexte libre).
    """
    if m_cd.dim() == 3:
        m_cd = m_cd.unsqueeze(1)
    m_f = m_cd.float().clamp(0.0, 1.0)
    c_dim = m_f.size(1)
    if c_dim == 2:
        p_road = m_f[:, 0:1]                                                            # [B, 1, H, W]
        p_bldg = m_f[:, 1:2]                                                            # [B, 1, H, W]
        p_tot = (p_road + p_bldg).clamp(0.0, 1.0)                                       # [B, 1, H, W]
    elif c_dim == 3:
        p_road = m_f[:, 1:2]                                                            # [B, 1, H, W]
        p_bldg = m_f[:, 2:3]                                                            # [B, 1, H, W]
        p_tot = (p_road + p_bldg).clamp(0.0, 1.0)                                       # [B, 1, H, W]
    elif c_dim == 1:
        p_road = m_f[:, 0:1]                                                            # [B, 1, H, W]
        p_bldg = m_f[:, 0:1]                                                            # [B, 1, H, W]
        p_tot = m_f[:, 0:1]                                                             # [B, 1, H, W]
    else:
        raise ValueError(f"[ERREUR FATALE V10] `m_cd` attendu avec 1, 2 ou 3 canaux, reçu shape={tuple(m_cd.shape)}")
    return p_road, p_bldg, p_tot


# Métrologie urbaine LEVIR-MCI (`GSD = 0.5 m/px` => `1 px = 0.25 m^2`, tuile `256x256 = 128 m x 128 m`) :
# Découplage entre :
# 1) Regroupement par propagation transitive `G` (`STREET_MERGE_GAP_PX = 64 px = 32.0 m`, `r_merge = 32 px = 16.0 m`)
#    pour réunir un lotissement continu (retrait toit-rue non annoté 18-26 m) sans fusionner deux îlots distants, et
# 2) Halo de netteté `FGVP` direct de `2.5 m` (`FGVP_SHARP_BUFFER_PX = 5 px`) autour de chaque masque actif :
LEVIR_GSD_M_PER_PX: float = 0.5
RESIDENTIAL_GRID_MAX_DIST_M: float = 32.0
STREET_MERGE_GAP_PX: int = int(round(RESIDENTIAL_GRID_MAX_DIST_M / LEVIR_GSD_M_PER_PX))  # 64 px (r_merge = 32 px = 16.0 m)

# Prolongement mental hors-support (`W // 8, H // 8 = 32 px`) UNIQUEMENT pour le test de fusion des groupes (`0` seuil d'anisotropie) :
OUT_OF_FRAME_BORDER_PX: int = 1

# Filtre de cadre périphérique (`5.0 m = 10 px` à `0.5 m/px`, pénétration interne `> 10 %`) et aire min (`3.0 m^2 = 12 px`) :
BORDER_SLIVER_MARGIN_M: float = 5.0
BORDER_SLIVER_MARGIN_PX: int = int(round(BORDER_SLIVER_MARGIN_M / LEVIR_GSD_M_PER_PX))   # 10 px (5.0 m)
BORDER_MIN_INTERIOR_RATIO: float = 0.10
MIN_COMPONENT_AREA_M2: float = 3.0
MIN_COMPONENT_AREA_PX: int = int(round(MIN_COMPONENT_AREA_M2 / (LEVIR_GSD_M_PER_PX ** 2)))  # 12 px (3.0 m^2)

# Halo net `FGVP` de `2.5 m` (`5 px`), rampe `C^1` (`2 px`), marge de boîte `HBB` (`9 px = 4.5 m`) et taille minimale
# de sous-image (`128 px = 64.0 m` = 1/4 surface 256x256 -> `256..512 px` après upsampling homothétique exact `x2.0`) :
FGVP_SHARP_BUFFER_M: float = 2.5
FGVP_SHARP_BUFFER_PX: int = int(round(FGVP_SHARP_BUFFER_M / LEVIR_GSD_M_PER_PX))         # 5 px (2.5 m)
FGVP_FEATHER_RAD_PX: int = 2
FGVP_HBB_MARGIN_PX: int = FGVP_SHARP_BUFFER_PX + 2 * FGVP_FEATHER_RAD_PX                 # 9 px (4.5 m par côté)
FGVP_MIN_CROP_SIDE_PX: int = 128                                                         # 64.0 m min (1/4 surface 256x256 -> 256x256 après x2)
FGVP_BLUR_SIGMA: float = 3.2                                                             # FWHM = 7.5 px = 3.75 m (préserve silhouettes rues/toits voisins)
_GAUSS_KERNEL_CACHE: Dict[Tuple[float, torch.device], Tuple[int, torch.Tensor, torch.Tensor]] = {}


def filter_pure_border_slivers_np(
    fg_bin: np.ndarray,
    border_px: int = BORDER_SLIVER_MARGIN_PX,
    min_interior_ratio: float = BORDER_MIN_INTERIOR_RATIO,
    min_area_px: int = MIN_COMPONENT_AREA_PX,
) -> np.ndarray:
    """
    Nettoyage géométrique unifié (`Teacher C*` & `Student CD`) :
    1. Supprime toute micro-composante 8-connexe `< 3.0 m^2` (`< 12 px` à `0.5 m/px`).
    2. Coupe toute composante 8-connexe `Omega_k` qui reste le long du cadre de `5.0 m (10 px)` sans franchir
       le cadre interne `[b, H-b) x [b, W-b)` à plus de `10 %` de sa surface (`rho_int(Omega_k) <= 0.10`).
    """
    fg_b = np.asarray(fg_bin, dtype=bool)
    if not fg_b.any():
        return fg_b
    H, W = fg_b.shape
    struct8 = np.ones((3, 3), dtype=np.int32)
    eff_min_area = max(1, int(round(float(min_area_px) * float(H * W) / float(256 * 256))))
    if eff_min_area > 1:
        cc_a, n_a = ndimage.label(fg_b, structure=struct8)
        if n_a <= 0:
            return np.zeros_like(fg_b, dtype=bool)
        areas = np.bincount(cc_a.ravel(), minlength=n_a + 1)
        keep_a = np.zeros(n_a + 1, dtype=bool)
        keep_a[1:] = areas[1:] >= eff_min_area
        fg_b = keep_a[cc_a]
        if not fg_b.any():
            return fg_b
    b = max(1, int(round(float(border_px) * float(min(H, W)) / 256.0)))
    if 2 * b >= min(H, W):
        return fg_b
    cc, n_c = ndimage.label(fg_b, structure=struct8)
    if n_c <= 0:
        return np.zeros_like(fg_b, dtype=bool)
    tot_counts = np.bincount(cc.ravel(), minlength=n_c + 1).astype(np.float64)
    int_counts = np.bincount(cc[b : H - b, b : W - b].ravel(), minlength=n_c + 1).astype(np.float64)
    keep_lut = np.zeros(n_c + 1, dtype=bool)
    keep_lut[1:] = (int_counts[1:] / np.maximum(tot_counts[1:], 1.0)) > float(min_interior_ratio)
    return keep_lut[cc]


FP_COMP_MIN_AREA_PX: int = 80                                                            # 20.0 m^2 (échelle garage/maison)
FP_COMP_MAX_AREA_PX: int = 1800                                                          # 450.0 m^2 (échelle bâtiment/tronçon)
ELONGATED_MIN_AREA_PX: int = 120                                                         # 30.0 m^2
ELONGATED_MIN_ASPECT: float = 2.5


def apply_random_d4_2d_np(arr_2d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Symétrie aléatoire du groupe diédral `D_4` sur un tableau 2D `[H, W]` (préserve le cadre `[b, H-b)^2` si `H == W`)."""
    out = np.rot90(arr_2d, k=int(rng.integers(0, 4)))                                   # [H', W']
    if bool(rng.integers(0, 2)):
        out = np.fliplr(out)                                                            # [H', W']
    return np.ascontiguousarray(out)


def extract_fp_component_bank(
    cd_prob_u8: torch.Tensor,       # [N, 1, H, W] uint8
    min_area_px: int = FP_COMP_MIN_AREA_PX,
    max_area_px: int = FP_COMP_MAX_AREA_PX,
    max_bank: int = 1024,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Extrait une banque de vraies composantes 8-connexes individuelles (`uint8` `[bh, bw]`) depuis `cd_prob_u8`
    dans la bande d'aire réaliste `[80, 1800] px` (`20 m^2` à `450 m^2`) pour simuler des faux positifs organiques.
    """
    arr_all = (cd_prob_u8[:, 0] if cd_prob_u8.dim() == 4 else cd_prob_u8).detach().cpu().numpy()  # [N, H, W]
    rng = np.random.default_rng(seed)
    order = rng.permutation(arr_all.shape[0])
    struct8 = np.ones((3, 3), dtype=np.int32)
    bank: List[np.ndarray] = []

    for idx in order:
        p_u8 = arr_all[int(idx)]                                                        # [H, W] uint8
        fg = p_u8 > 127
        if not fg.any():
            continue
        cc, n_c = ndimage.label(fg, structure=struct8)
        if n_c <= 0:
            continue
        areas = np.bincount(cc.ravel(), minlength=n_c + 1)
        slices = ndimage.find_objects(cc)
        for cid, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            a_c = int(areas[cid])
            if min_area_px <= a_c <= max_area_px:
                sub_cc = cc[slc] == cid                                                 # [bh, bw] bool
                sub_p = np.where(sub_cc, p_u8[slc], 0).astype(np.uint8)                 # [bh, bw] uint8
                bank.append(sub_p)
                if len(bank) >= max_bank:
                    return bank
    return bank


def perturb_student_cd_mask_1hw(
    m_cd_1hw: torch.Tensor,                             # [1, H, W] float32 in [0, 1]
    struct_prob: float = 0.15,
    fp_patches_u8: Optional[List[np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """
    Perturbations structurelles légères (`p = 0.15`, `0` Mask-Dropout à zéro, `0` trou ponctuel interne) :
    1. Coupe aléatoire perpendiculaire sur forme allongée (`aire >= 120 px`, `aspect PCA >= 2.5`, largeur `15..28 %`).
    2. Omission d'une composante secondaire si `n_CC >= 2` (en conservant `>= 60 %` de la surface active).
    3. Micro-liseré de contour `k = 3` (`+- 1 px = 0.5 m` à `p = 0.15` érosion / `0.15` dilatation).
    4. Ajout d'une vraie composante FP empruntée (`[80, 1800] px`, symétrie `D_4`) dans l'intérieur `[10, H-10)^2`.
    """
    m = m_cd_1hw.detach().float().clamp(0.0, 1.0)                                       # [1, H, W]
    if m.dim() == 2:
        m = m.unsqueeze(0)                                                              # [1, H, W]
    if m.size(0) > 1:
        m = m.sum(dim=0, keepdim=True).clamp(0.0, 1.0)                                  # [1, H, W]

    p = m[0].cpu().numpy().copy()                                                       # [H, W] float32
    fg = p > 0.50
    if not fg.any():
        return m

    gen = rng if rng is not None else np.random.default_rng()
    H, W = p.shape
    scale_area = float(H * W) / float(256 * 256)
    struct8 = np.ones((3, 3), dtype=np.int32)
    p_op = float(np.clip(struct_prob, 0.0, 1.0))

    # 1) Coupe perpendiculaire modérée (15..28 %) sur une structure allongée (coupe en deux ou raccourcit un bout)
    if p_op > 0.0 and float(gen.random()) < p_op:
        cc, n_c = ndimage.label(p > 0.50, structure=struct8)
        if n_c > 0:
            min_elong_px = max(24, int(round(float(ELONGATED_MIN_AREA_PX) * scale_area)))
            areas = np.bincount(cc.ravel(), minlength=n_c + 1)
            elong_cids: List[int] = []
            for cid in range(1, n_c + 1):
                if int(areas[cid]) < min_elong_px:
                    continue
                ys, xs = np.where(cc == cid)
                pts = np.stack([ys, xs], axis=1).astype(np.float64)                     # [M, 2]
                eigvals = np.linalg.eigvalsh(np.cov(pts.T))                             # [2]
                if np.sqrt(max(float(eigvals[1]), 1e-6) / max(float(eigvals[0]), 1e-6)) >= ELONGATED_MIN_ASPECT:
                    elong_cids.append(cid)
            if elong_cids:
                cid_sel = int(elong_cids[int(gen.integers(0, len(elong_cids)))])
                ys, xs = np.where(cc == cid_sel)
                pts = np.stack([ys, xs], axis=1).astype(np.float64)                     # [M, 2]
                mean_yx = pts.mean(axis=0, keepdims=True)                               # [1, 2]
                _, eigvecs = np.linalg.eigh(np.cov(pts.T))                              # [2, 2]
                u_maj = eigvecs[:, 1]                                                   # [2]
                proj = (pts - mean_yx) @ u_maj                                          # [M]
                t_min, t_max = float(proj.min()), float(proj.max())
                span = t_max - t_min
                if span >= 8.0:
                    t0 = float(gen.uniform(t_min + 0.10 * span, t_max - 0.10 * span))
                    half_w = 0.5 * float(gen.uniform(0.15 * span, 0.28 * span))
                    cut_mask = np.zeros((H, W), dtype=bool)
                    cut_sel = np.abs(proj - t0) <= half_w
                    cut_mask[ys[cut_sel], xs[cut_sel]] = True
                    cut_halo = ndimage.binary_dilation(cut_mask, structure=struct8) & (p <= 0.50)
                    p[cut_mask | cut_halo] = 0.0

    # 2) Omission d'une composante secondaire lorsque la scène compte >= 2 composantes (garde >= 60 % de l'aire)
    if p_op > 0.0 and float(gen.random()) < p_op:
        cc, n_c = ndimage.label(p > 0.50, structure=struct8)
        if n_c >= 2:
            areas = np.bincount(cc.ravel(), minlength=n_c + 1)
            tot_a = float(areas[1:].sum())
            cid_dom = int(np.argmax(areas[1:]) + 1)
            drop_cands = [
                cid for cid in range(1, n_c + 1)
                if cid != cid_dom and (tot_a - float(areas[cid])) >= 0.60 * tot_a
            ]
            if drop_cands:
                cid_drop = int(drop_cands[int(gen.integers(0, len(drop_cands)))])
                drop_m = cc == cid_drop
                drop_halo = ndimage.binary_dilation(drop_m, structure=struct8) & (p <= 0.50)
                p[drop_m | drop_halo] = 0.0

    # 3) Micro-variation de contour k = 3 (+- 1 px = 0.5 m, prob. totale = p_op)
    if p_op > 0.0:
        u_edge = float(gen.random())
        min_keep = max(3, int(round(float(MIN_COMPONENT_AREA_PX) * scale_area)))
        if u_edge < 0.5 * p_op:
            p_er = ndimage.minimum_filter(p, size=3, mode="nearest")
            if int((p_er > 0.50).sum()) >= min_keep:
                p = p_er
        elif u_edge < p_op:
            p = ndimage.maximum_filter(p, size=3, mode="nearest")

    # 4) Ajout d'une vraie composante FP empruntée ([80, 1800] px) dans l'intérieur [10, H-10)^2
    if p_op > 0.0 and fp_patches_u8 and float(gen.random()) < p_op:
        patch_u8 = fp_patches_u8[int(gen.integers(0, len(fp_patches_u8)))]
        patch_d4 = apply_random_d4_2d_np(patch_u8, gen)
        bh, bw = patch_d4.shape
        b_px = max(1, int(round(float(BORDER_SLIVER_MARGIN_PX) * float(min(H, W)) / 256.0)))
        max_y0 = H - b_px - bh
        max_x0 = W - b_px - bw
        if max_y0 > b_px and max_x0 > b_px:
            for _ in range(6):
                y0 = int(gen.integers(b_px, max_y0 + 1))
                x0 = int(gen.integers(b_px, max_x0 + 1))
                if float(p[y0 : y0 + bh, x0 : x0 + bw].max()) < 0.15:
                    patch_f = patch_d4.astype(np.float32) / 255.0
                    p[y0 : y0 + bh, x0 : x0 + bw] = np.maximum(p[y0 : y0 + bh, x0 : x0 + bw], patch_f)
                    break

    fg50 = p > 0.50
    if fg50.any():
        keep50 = filter_pure_border_slivers_np(fg50)
        if keep50.any():
            p[fg50 & (~keep50)] = 0.0
            return torch.from_numpy(p).unsqueeze(0).to(device=m_cd_1hw.device, dtype=torch.float32)  # [1, H, W]
    return m

SECTOR_NAMES_3X3: Tuple[Tuple[str, str, str], ...] = (
    ("top-left", "top-center", "top-right"),
    ("middle-left", "center", "middle-right"),
    ("bottom-left", "bottom-center", "bottom-right"),
)


def apply_fgvp_soft_bokeh_bchw(
    imgs_bchw: torch.Tensor,                # [K, 3, H, W] float32 in [0, 1]
    focus_masks_b1hw: torch.Tensor,         # [K, 1, H, W] float32 in [0, 1] (masque binaire de l'ensemble G)
    sharp_buffer_px: int = FGVP_SHARP_BUFFER_PX,  # 5 px = 2.5 m de marge externe 100 % nette
    blur_sigma: float = FGVP_BLUR_SIGMA,    # Bokeh Gaussien homogène (sigma = 3.2, FWHM = 3.75 m)
) -> torch.Tensor:
    """
    `FGVP` direct autour du masque actif :
    - Zone `100 %` nette sur `sharp_buffer_px = 5 px` (`2.5 m`), rampe `C^1` (`f_rad = 2 px`), puis bokeh Gaussien
      séparable `sigma = 3.2` au-delà.
    """
    _, _, H, W = imgs_bchw.shape
    x = imgs_bchw.float().clamp(0.0, 1.0)                                               # [K, 3, H, W]
    m = focus_masks_b1hw.to(device=x.device, dtype=torch.float32).clamp(0.0, 1.0)       # [K, 1, H, W]
    if m.shape[-2:] != (H, W):
        m = F.interpolate(m, size=(H, W), mode="nearest")

    rad = max(1, int(round(float(sharp_buffer_px) * min(H, W) / 256.0)))
    f_rad = max(1, int(round(float(FGVP_FEATHER_RAD_PX) * min(H, W) / 256.0)))
    dil_rad = rad + 2 * f_rad
    k_d = 2 * dil_rad + 1
    m_dh = F.max_pool2d(m, kernel_size=(1, k_d), stride=1, padding=(0, dil_rad))
    m_dil = F.max_pool2d(m_dh, kernel_size=(k_d, 1), stride=1, padding=(dil_rad, 0))    # [K, 1, H, W]
    alpha = F.avg_pool2d(m_dil, kernel_size=2 * f_rad + 1, stride=1, padding=f_rad, count_include_pad=False)   # [K, 1, H, W]
    alpha = F.avg_pool2d(alpha, kernel_size=2 * f_rad + 1, stride=1, padding=f_rad, count_include_pad=False)   # [K, 1, H, W]
    alpha = (0.04 + 0.96 * alpha).clamp(0.0, 1.0)                                       # [K, 1, H, W]

    sig_key = (round(float(blur_sigma), 4), x.device)
    cached_k = _GAUSS_KERNEL_CACHE.get(sig_key)
    if cached_k is None:
        k_half = max(3, int(round(2.0 * float(blur_sigma))))
        coords = torch.arange(-k_half, k_half + 1, device=x.device, dtype=torch.float32)
        g_1d = torch.exp(-0.5 * (coords / max(float(blur_sigma), 1e-3)) ** 2)
        g_1d = g_1d / g_1d.sum()
        kh = g_1d.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous()                     # [3, 1, 1, 2*k_half+1]
        kv = g_1d.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous()                     # [3, 1, 2*k_half+1, 1]
        _GAUSS_KERNEL_CACHE[sig_key] = (k_half, kh, kv)
    else:
        k_half, kh, kv = cached_k

    pad_h = min(k_half, W - 1)
    pad_v = min(k_half, H - 1)
    xh = F.conv2d(F.pad(x, (pad_h, pad_h, 0, 0), mode="reflect"), kh, groups=3)         # [K, 3, H, W]
    blurred = F.conv2d(F.pad(xh, (0, 0, pad_v, pad_v), mode="reflect"), kv, groups=3)   # [K, 3, H, W]
    return (alpha * x + (1.0 - alpha) * blurred).clamp(0.0, 1.0)                        # [K, 3, H, W]


_CELL_LABEL_3X3: Dict[Tuple[int, int], str] = {
    (0, 0): "top left corner",
    (0, 1): "top center",
    (0, 2): "top right corner",
    (1, 0): "middle left",
    (1, 1): "center",
    (1, 2): "middle right",
    (2, 0): "bottom left corner",
    (2, 1): "bottom center",
    (2, 2): "bottom right corner",
}
_SHORT_CELL_3X3: Dict[Tuple[int, int], str] = {
    (0, 0): "top left",
    (0, 1): "top center",
    (0, 2): "top right",
    (1, 0): "middle left",
    (1, 1): "center",
    (1, 2): "middle right",
    (2, 0): "bottom left",
    (2, 1): "bottom center",
    (2, 2): "bottom right",
}
_ROW0_3X3 = frozenset({(0, 0), (0, 1), (0, 2)})
_ROW1_3X3 = frozenset({(1, 0), (1, 1), (1, 2)})
_ROW2_3X3 = frozenset({(2, 0), (2, 1), (2, 2)})
_COL0_3X3 = frozenset({(0, 0), (1, 0), (2, 0)})
_COL1_3X3 = frozenset({(0, 1), (1, 1), (2, 1)})
_COL2_3X3 = frozenset({(0, 2), (1, 2), (2, 2)})
_DIAG_MAIN_3X3 = frozenset({(0, 0), (1, 1), (2, 2)})
_DIAG_ANTI_3X3 = frozenset({(0, 2), (1, 1), (2, 0)})
_ALL9_3X3 = frozenset((r, c) for r in range(3) for c in range(3))

_K2_SEGMENT_3X3: Dict[frozenset, str] = {
    frozenset({(0, 0), (0, 1)}): "along the upper left edge",
    frozenset({(0, 1), (0, 2)}): "along the upper right edge",
    frozenset({(2, 0), (2, 1)}): "along the lower left edge",
    frozenset({(2, 1), (2, 2)}): "along the lower right edge",
    frozenset({(0, 0), (1, 0)}): "along the upper left side",
    frozenset({(1, 0), (2, 0)}): "along the lower left side",
    frozenset({(0, 2), (1, 2)}): "along the upper right side",
    frozenset({(1, 2), (2, 2)}): "along the lower right side",
    frozenset({(0, 1), (1, 1)}): "from the top center to the center",
    frozenset({(2, 1), (1, 1)}): "from the bottom center to the center",
    frozenset({(1, 0), (1, 1)}): "from the middle left to the center",
    frozenset({(1, 2), (1, 1)}): "from the middle right to the center",
    frozenset({(0, 0), (1, 1)}): "from the top left to the center",
    frozenset({(0, 2), (1, 1)}): "from the top right to the center",
    frozenset({(2, 0), (1, 1)}): "from the bottom left to the center",
    frozenset({(2, 2), (1, 1)}): "from the bottom right to the center",
}

_LINES_1D_3X3: Dict[frozenset, str] = {
    _ROW0_3X3: "along the top edge",
    _ROW2_3X3: "along the bottom edge",
    _COL0_3X3: "along the left side",
    _COL2_3X3: "along the right side",
    _ROW1_3X3: "horizontally across the middle",
    _COL1_3X3: "vertically through the center",
    _DIAG_MAIN_3X3: "diagonally from the top left to the bottom right",
    _DIAG_ANTI_3X3: "diagonally from the top right to the bottom left",
}

_CORNER_BLOCKS_3X3: Dict[frozenset, str] = {
    frozenset({(0, 0), (0, 1), (1, 0)}): "around the top left corner",
    frozenset({(0, 2), (0, 1), (1, 2)}): "around the top right corner",
    frozenset({(2, 0), (2, 1), (1, 0)}): "around the bottom left corner",
    frozenset({(2, 2), (2, 1), (1, 2)}): "around the bottom right corner",
    frozenset({(0, 0), (0, 1), (1, 0), (1, 1)}): "in the upper left and center",
    frozenset({(0, 1), (0, 2), (1, 1), (1, 2)}): "in the upper right and center",
    frozenset({(1, 0), (1, 1), (2, 0), (2, 1)}): "in the lower left and center",
    frozenset({(1, 1), (1, 2), (2, 1), (2, 2)}): "in the lower right and center",
}

_PERIMETER_TRACES_3X3: Dict[frozenset, str] = {
    _ROW0_3X3 | _COL0_3X3: "along the top and left edges",
    _ROW0_3X3 | _COL2_3X3: "along the top and right edges",
    _ROW2_3X3 | _COL0_3X3: "along the bottom and left edges",
    _ROW2_3X3 | _COL2_3X3: "along the bottom and right edges",
    _ROW0_3X3 | _ROW2_3X3: "along the top and bottom edges",
    _COL0_3X3 | _COL2_3X3: "along the left and right sides",
    _COL0_3X3 | _ROW2_3X3 | _COL2_3X3: "along the left, bottom, and right edges",
    _COL0_3X3 | _ROW0_3X3 | _COL2_3X3: "along the left, top, and right edges",
    _ROW0_3X3 | _COL0_3X3 | _ROW2_3X3: "along the top, left, and bottom edges",
    _ROW0_3X3 | _COL2_3X3 | _ROW2_3X3: "along the top, right, and bottom edges",
}

_SIMPLE_PARTS_3X3: Tuple[Tuple[frozenset, int, str], ...] = (
    (_ROW0_3X3, 1, "the top edge"),
    (_ROW2_3X3, 1, "the bottom edge"),
    (_COL0_3X3, 1, "the left side"),
    (_COL2_3X3, 1, "the right side"),
    (_ROW1_3X3, 2, "the middle"),
    (_COL1_3X3, 2, "the center"),
    (_DIAG_MAIN_3X3, 3, "the top left to bottom right diagonal"),
    (_DIAG_ANTI_3X3, 3, "the top right to bottom left diagonal"),
    (frozenset({(0, 0), (0, 1), (1, 0)}), 4, "the upper left"),
    (frozenset({(0, 2), (0, 1), (1, 2)}), 4, "the upper right"),
    (frozenset({(2, 0), (2, 1), (1, 0)}), 4, "the lower left"),
    (frozenset({(2, 2), (2, 1), (1, 2)}), 4, "the lower right"),
    (frozenset({(0, 0), (0, 1)}), 5, "the upper left"),
    (frozenset({(0, 1), (0, 2)}), 5, "the upper right"),
    (frozenset({(2, 0), (2, 1)}), 5, "the lower left"),
    (frozenset({(2, 1), (2, 2)}), 5, "the lower right"),
    (frozenset({(0, 0), (1, 0)}), 5, "the upper left"),
    (frozenset({(1, 0), (2, 0)}), 5, "the lower left"),
    (frozenset({(0, 2), (1, 2)}), 5, "the upper right"),
    (frozenset({(1, 2), (2, 2)}), 5, "the lower right"),
    (frozenset({(0, 1), (1, 1)}), 6, "the upper center"),
    (frozenset({(2, 1), (1, 1)}), 6, "the lower center"),
    (frozenset({(1, 0), (1, 1)}), 6, "the left center"),
    (frozenset({(1, 1), (1, 2)}), 6, "the right center"),
    (frozenset({(0, 0)}), 7, "the top left"),
    (frozenset({(0, 2)}), 7, "the top right"),
    (frozenset({(2, 0)}), 7, "the bottom left"),
    (frozenset({(2, 2)}), 7, "the bottom right"),
    (frozenset({(0, 1)}), 8, "the top center"),
    (frozenset({(2, 1)}), 8, "the bottom center"),
    (frozenset({(1, 0)}), 8, "the middle left"),
    (frozenset({(1, 2)}), 8, "the middle right"),
    (frozenset({(1, 1)}), 9, "the center"),
)


def _translate_3x3_active_cells(active_cells: List[Tuple[int, int]]) -> str:
    """
    Traduction déterministe en 8 familles symétriques `D_4` sur la grille `3 x 3` (`0` centroïde, `0` `"quadrant"`,
    `0` `"sections"`, `0` `"center/central"` lorsque `(1, 1) not in S`).
    """
    S = frozenset(active_cells)
    k = len(S)

    # Règle 1 (k = 1) : 1 des 9 cadrans
    if k == 1:
        c = next(iter(S))
        if c == (1, 1):
            return "in the center"
        if c in ((0, 0), (0, 2), (2, 0), (2, 2)):
            return f"in the {_SHORT_CELL_3X3[c]} corner"
        if c in ((0, 1), (2, 1)):
            return f"at the {_SHORT_CELL_3X3[c]}"
        return f"on the {_SHORT_CELL_3X3[c]}"

    # Règle 2 (k = 2) : segment contigu ou paire de foyers
    if k == 2:
        if S in _K2_SEGMENT_3X3:
            return _K2_SEGMENT_3X3[S]
        c1, c2 = sorted(S)
        return f"in the {_SHORT_CELL_3X3[c1]} and {_SHORT_CELL_3X3[c2]}"

    # Règle 3 : Tracé rectiligne complet 1D (bord, axe médian, diagonale)
    if S in _LINES_1D_3X3:
        return _LINES_1D_3X3[S]

    # Règle 4 : Bloc de coin compact (triade de coin ou carré 2x2)
    if S in _CORNER_BLOCKS_3X3:
        return _CORNER_BLOCKS_3X3[S]

    # Règle 5 : Tracés coudés sur le périmètre (L, parallèles, U, anneau externe)
    if S in _PERIMETER_TRACES_3X3:
        return _PERIMETER_TRACES_3X3[S]
    if k == 8 and (1, 1) not in S:
        return "around the outer edges of the scene"

    # Règle 6 : Demi-scène franche (2 bandes contiguës incluant le centre, bord opposé 100 % vide)
    if k in (5, 6) and (1, 1) in S:
        if S <= (_ROW0_3X3 | _ROW1_3X3) and len(S & _ROW0_3X3) >= 2:
            return "across the upper and middle parts"
        if S <= (_ROW1_3X3 | _ROW2_3X3) and len(S & _ROW2_3X3) >= 2:
            return "across the lower and middle parts"
        if S <= (_COL0_3X3 | _COL1_3X3) and len(S & _COL0_3X3) >= 2:
            return "across the left and central parts"
        if S <= (_COL1_3X3 | _COL2_3X3) and len(S & _COL2_3X3) >= 2:
            return "across the right and central parts"

    # Règle 7 : Scène globale / large (k >= 6 débordant sur les bords opposés)
    if k == 9:
        return "throughout the entire scene"
    if k in (7, 8):
        return "throughout most of the scene"
    if k == 6:
        if (1, 1) in S:
            return "across most of the scene"
        if S == frozenset({(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)}):
            return "in the upper left and lower right areas"
        if S == frozenset({(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)}):
            return "in the upper right and lower left areas"

    # Règle 8 (k in {3, 4, 5, 6} restants) : Union minimale de 2 zones simples classées par orbite D_4
    cands = [(P, rk, lbl) for (P, rk, lbl) in _SIMPLE_PARTS_3X3 if P < S]
    best_pair: Optional[Tuple[str, str]] = None
    best_key: Optional[Tuple[int, int, int, int]] = None
    for i in range(len(cands)):
        p1, rk1, l1 = cands[i]
        for j in range(i + 1, len(cands)):
            p2, rk2, l2 = cands[j]
            if (p1 | p2) != S or l1 == l2:
                continue
            ov = len(p1 & p2)
            if (len(p1), -rk1) >= (len(p2), -rk2):
                pa, rka, la, pb, rkb, lb = p1, rk1, l1, p2, rk2, l2
            else:
                pa, rka, la, pb, rkb, lb = p2, rk2, l2, p1, rk1, l1
            ck = (ov, -min(len(pa), len(pb)), rka, rkb)
            if best_key is None or ck < best_key:
                best_key = ck
                best_pair = (la, lb)
    if best_pair is not None:
        la, lb = best_pair
        lb_s = lb[4:] if lb.startswith("the ") else lb
        if ("edge" in la) or ("side" in la):
            return f"along {la} and {lb_s}"
        return f"in {la} and {lb_s}" if (1, 1) not in S else f"across {la} and {lb_s}"

    if k == 3:
        c1, c2, c3 = sorted(S)
        return f"in the {_SHORT_CELL_3X3[c1]}, {_SHORT_CELL_3X3[c2]}, and {_SHORT_CELL_3X3[c3]}"
    return "across most of the scene"


def compute_3x3_grid_locus_from_mask(
    cluster_prob_2d: np.ndarray,            # [H, W] float32 >= 0 (masque du groupe G_g uniquement)
    box_yx: Tuple[int, int, int, int],      # (y0, x0, y1, x1)
    min_obj_share: float = 0.15,
    min_cell_occ: float = 0.12,
) -> Tuple[str, List[str]]:
    """
    Localisation analytique exacte sans dilution du groupe `G_g` sur grille `3 x 3` :
    1. Critère hybride Occupation intrinsèque `U` Part relative : une cellule `(r, c)` est active dès que
       `occ(r, c) = |G_g cap Q_{r,c}| / |Q_{r,c}| >= 0.12` (évite toute dilution en `DENSE` quand `|G_g|` couvre
       plusieurs secteurs) OU `f_grp(r, c) = |G_g cap Q_{r,c}| / |G_g| >= min(0.15, 0.5 * max f_grp)` (`LOW`).
    2. Synthèse géométrique symétrique `D_4` sans perte sur les `511` configurations (`_translate_3x3_active_cells`).
    """
    H, W = cluster_prob_2d.shape
    y_edges = [0, int(round(H / 3.0)), int(round(2.0 * H / 3.0)), H]
    x_edges = [0, int(round(W / 3.0)), int(round(2.0 * W / 3.0)), W]

    tot_mass = float(cluster_prob_2d.sum())
    if tot_mass <= 1e-8:
        by0, bx0, by1, bx1 = box_yx
        cy = min(2, max(0, int((0.5 * (by0 + by1)) * 3.0 / float(max(H, 1)))))
        cx = min(2, max(0, int((0.5 * (bx0 + bx1)) * 3.0 / float(max(W, 1)))))
        return _translate_3x3_active_cells([(cy, cx)]), [SECTOR_NAMES_3X3[cy][cx]]

    f_grid = np.zeros((3, 3), dtype=np.float64)
    cells_rc: List[Tuple[float, float, int, int]] = []
    for r in range(3):
        yr0, yr1 = y_edges[r], y_edges[r + 1]
        for c in range(3):
            xc0, xc1 = x_edges[c], x_edges[c + 1]
            cell_area = float(max((yr1 - yr0) * (xc1 - xc0), 1))
            cell_mass = float(cluster_prob_2d[yr0:yr1, xc0:xc1].sum())
            f_obj = cell_mass / tot_mass
            occ_cell = cell_mass / cell_area
            f_grid[r, c] = f_obj
            cells_rc.append((f_obj, occ_cell, r, c))

    f_max = float(f_grid.max())
    tau_grp = min(float(min_obj_share), 0.5 * f_max)
    tau_occ = float(min_cell_occ)
    active_rc: List[Tuple[int, int]] = [
        (r, c)
        for (f_o, occ_o, r, c) in cells_rc
        if (occ_o >= (tau_occ - 1e-9)) or (f_o >= (tau_grp - 1e-9))
    ]
    if not active_rc:
        _, _, r_best, c_best = max(cells_rc, key=lambda it: it[0])
        active_rc = [(r_best, c_best)]

    names = [SECTOR_NAMES_3X3[r][c] for (r, c) in active_rc]
    return _translate_3x3_active_cells(active_rc), names


def extract_3cls_map_conditioning_batch(m_cd: torch.Tensor, max_clusters: int = 4) -> List[Dict[str, Any]]:
    """
    Regroupement Spatial Amont sans Seuil (`DAM` alpha=3 Pairwise Graph + Dead-Space Cap) & Fenêtres `ROI-CLIP` :
    1. Extrait les composantes MAP `argmax_c P_c != 0` en écartant les micro-résidus d'interpolation bilinéaire `< 1`
       cellule native `MiT-B2` (`s_MiT^2 = (min(H, W) // 64)^2 = 16 px`).
    2. Regroupe en amont les HBB proches selon la connexité du graphe d'inclusion contextuelle `DAM (alpha = 3)` :
       `B_i ~ B_j <=> gap_x(B_i, B_j) <= max(w_i, w_j) et gap_y(B_i, B_j) <= max(h_i, h_j)` (fusionne un lotissement
       de 15 maisons détachées ou les 2 maisons autour du square de `val_000040` en 1 seule HBB de groupe, sans effet
       boule-de-neige entre une rangée de maisons et une route distante comme sur `val_000045`).
       Si `G > max_clusters`, fusionne agglomérativement les paires minimisant l'espace mort `|B_g U B_g'| - |B_g| - |B_g'|`.
    3. Pour chaque groupe `g in {1..G}`, centre une fenêtre carrée `s_win(s_g) = round(sqrt(s_g * min(H, W)))` sur
       l'HBB union du groupe pour `Multi-Cluster ROI-RemoteCLIP` (`0` crop envoyé au VLM).
    """
    if m_cd.dim() == 3:
        m_cd = m_cd.unsqueeze(1)                                                        # [B, 1, H, W]
    m_cpu = m_cd.detach().float().clamp(0.0, 1.0).cpu()                                 # [B, C, H, W]
    B, C, H, W = m_cpu.shape
    base_side = min(H, W)
    min_comp_area = float(MIN_COMPONENT_AREA_PX) * (float(base_side) / 256.0) ** 2
    struct_8 = np.ones((3, 3), dtype=np.int32)

    def _norm_box_1000(x0: int, y0: int, x1: int, y1: int) -> List[int]:
        return [
            int(np.clip(round(x0 * 1000.0 / float(W)), 0, 1000)),
            int(np.clip(round(y0 * 1000.0 / float(H)), 0, 1000)),
            int(np.clip(round(x1 * 1000.0 / float(W)), 0, 1000)),
            int(np.clip(round(y1 * 1000.0 / float(H)), 0, 1000)),
        ]

    def _group_components_euclidean_metric(
        cc_map: np.ndarray,                                                             # [H, W] int32 labels
        p_tot_2d: np.ndarray,                                                           # [H, W] float32
        raw_items: List[Tuple[float, Tuple[int, int, int, int], List[int]]],
    ) -> List[Tuple[float, Tuple[int, int, int, int], List[int]]]:
        """
        Regroupement élément-à-élément avec prolongement linéaire mental court (`W // 8, H // 8 = 32 px`) hors du cadre :
        - Toute composante touchant le bord `1 px` est prolongée mentalement en ligne droite de `min(H, W) // 8` (`32 px`)
          selon son axe principal sortant, STRICTEMENT pour tester la distance de fusion `EDT <= r_merge` (jamais injecté
          dans le masque `FGVP`, les boîtes de crop, ni le calcul du locus `3 x 3`).
        """
        n_r = len(raw_items)
        if n_r <= 1:
            return list(raw_items)

        valid_cids = [cid_m for _, _, c_l in raw_items for cid_m in c_l]
        r_merge_px = 0.5 * float(STREET_MERGE_GAP_PX) * float(base_side) / 256.0        # 32.0 px = 16.0 m
        pad_ext = max(8, int(base_side // 8))                                           # W/8, H/8 = 32 px
        b_ring = max(1, int(OUT_OF_FRAME_BORDER_PX))
        Hp, Wp = H + 2 * pad_ext, W + 2 * pad_ext
        ext_canvas = np.zeros((Hp, Wp), dtype=np.int32)
        steps = np.arange(1, pad_ext + 1, dtype=np.float64)

        for cid_k in valid_cids:
            ys_k, xs_k = np.where(cc_map == cid_k)
            if ys_k.size == 0:
                continue
            ext_canvas[ys_k + pad_ext, xs_k + pad_ext] = int(cid_k)
            if ys_k.size < 4:
                continue
            pts_k: Optional[np.ndarray] = None
            v_maj: Optional[np.ndarray] = None
            for b_mask, n_out in (
                (ys_k < b_ring, (-1.0, 0.0)),
                (ys_k >= (H - b_ring), (1.0, 0.0)),
                (xs_k < b_ring, (0.0, -1.0)),
                (xs_k >= (W - b_ring), (0.0, 1.0)),
            ):
                if not b_mask.any():
                    continue
                if v_maj is None:
                    pts_k = np.stack([ys_k, xs_k], axis=1).astype(np.float64)
                    _, eigvecs = np.linalg.eigh(np.cov(pts_k.T))
                    v_maj = eigvecs[:, 1]
                dot_n = float(v_maj[0] * n_out[0] + v_maj[1] * n_out[1])
                v_out = v_maj if dot_n >= 0.0 else (-v_maj)
                y_c = float(ys_k[b_mask].mean())
                x_c = float(xs_k[b_mask].mean())
                ry = np.clip(np.round(y_c + steps * float(v_out[0])).astype(np.int32) + pad_ext, 0, Hp - 1)
                rx = np.clip(np.round(x_c + steps * float(v_out[1])).astype(np.int32) + pad_ext, 0, Wp - 1)
                free = ext_canvas[ry, rx] == 0
                ext_canvas[ry[free], rx[free]] = int(cid_k)

        bridged_ext = ndimage.distance_transform_edt(ext_canvas == 0) <= r_merge_px
        cc_b_ext, _ = ndimage.label(bridged_ext, structure=struct_8)
        cc_b = cc_b_ext[pad_ext : pad_ext + H, pad_ext : pad_ext + W]

        buckets: Dict[int, List[Tuple[float, Tuple[int, int, int, int], List[int]]]] = {}
        for it in raw_items:
            cid_0 = it[2][0]
            ys_0, xs_0 = np.where(cc_map == cid_0)
            gid = int(cc_b[int(ys_0[0]), int(xs_0[0])])
            buckets.setdefault(gid, []).append(it)

        clusters: List[Tuple[float, Tuple[int, int, int, int], List[int]]] = []
        for members in buckets.values():
            m_sum = sum(m for m, _, _ in members)
            cy0 = min(b[0] for _, b, _ in members)
            cx0 = min(b[1] for _, b, _ in members)
            cy1 = max(b[2] for _, b, _ in members)
            cx1 = max(b[3] for _, b, _ in members)
            cids_u = [cid_m for _, _, c_l in members for cid_m in c_l]
            clusters.append((float(m_sum), (cy0, cx0, cy1, cx1), cids_u))

        # Plafond agglomératif par distance Euclidienne minimale si > max_clusters foyers disjoints (> 30 m chacun)
        cap_k = max(1, int(max_clusters))
        while len(clusters) > cap_k:
            best_pair = (0, 1)
            best_dist = float("inf")
            for i in range(len(clusters)):
                dt_i = ndimage.distance_transform_edt(~np.isin(cc_map, clusters[i][2]))
                for j in range(i + 1, len(clusters)):
                    d_ij = float(dt_i[np.isin(cc_map, clusters[j][2])].min())
                    if d_ij < best_dist:
                        best_dist = d_ij
                        best_pair = (i, j)
            i_m, j_m = best_pair
            mi, (yi0, xi0, yi1, xi1), cids_i = clusters[i_m]
            mj, (yj0, xj0, yj1, xj1), cids_j = clusters[j_m]
            merged = (
                mi + mj,
                (min(yi0, yj0), min(xi0, xj0), max(yi1, yj1), max(xi1, xj1)),
                cids_i + cids_j,
            )
            clusters = [c for k_idx, c in enumerate(clusters) if k_idx not in (i_m, j_m)] + [merged]

        clusters.sort(key=lambda it: it[0], reverse=True)
        return clusters

    def _centered_rect_fgvp_roi(box_yx: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Fenêtre RECTANGULAIRE HBB couplée à la rampe `FGVP` avec taille minimale anti-OOD :
        - `marge = sharp_buffer_px + 2 * f_rad = 10 + 4 = 14 px` (`7.0 m` par côté).
        - `côté min = FGVP_MIN_CROP_SIDE_PX = 104 px` (`52.0 m` sur grille `256`) : préserve le contexte d'échelle aérien
          et un nombre suffisant de tokens visuels ViT sur une maison isolée, tout en floutant l'extérieur au-delà de `5 m`.
        """
        by0, bx0, by1, bx1 = box_yx
        bh, bw = max(1, by1 - by0), max(1, bx1 - bx0)
        pad_2x = max(12, int(round(2.0 * float(FGVP_HBB_MARGIN_PX) * float(base_side) / 256.0)))
        min_side = max(48, int(round(float(FGVP_MIN_CROP_SIDE_PX) * float(base_side) / 256.0)))
        win_h = min(H, max(bh + pad_2x, min_side))
        win_w = min(W, max(bw + pad_2x, min_side))
        ym = 0.5 * float(by0 + by1)
        xm = 0.5 * float(bx0 + bx1)
        wy0 = min(max(0, int(round(ym - 0.5 * win_h))), H - win_h)
        wx0 = min(max(0, int(round(xm - 0.5 * win_w))), W - win_w)
        return (wy0, wx0, wy0 + win_h, wx0 + win_w)

    def _centered_square_fgvp_roi(box_yx: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Carré englobant le rectangle HBB sur fond `FGVP` flouté pour `RemoteCLIP` (`224x224` fixe, 0 distorsion)."""
        ry0, rx0, ry1, rx1 = _centered_rect_fgvp_roi(box_yx)
        min_clip_side = max(32, int(round(48.0 * float(base_side) / 256.0)))
        s_win = min(base_side, max(ry1 - ry0, rx1 - rx0, min_clip_side))
        ym = 0.5 * float(ry0 + ry1)
        xm = 0.5 * float(rx0 + rx1)
        wy0 = min(max(0, int(round(ym - 0.5 * s_win))), H - s_win)
        wx0 = min(max(0, int(round(xm - 0.5 * s_win))), W - s_win)
        return (wy0, wx0, wy0 + s_win, wx0 + s_win)

    out_list: List[Dict[str, Any]] = []
    for b in range(B):
        if C >= 2:
            r_idx, b_idx = (1, 2) if C >= 3 else (0, 1)
            p_r = m_cpu[b, r_idx].numpy()                                               # [H, W]
            p_b = m_cpu[b, b_idx].numpy()                                               # [H, W]
            p_tot = np.clip(p_r + p_b, 0.0, 1.0)
        else:
            p_tot = m_cpu[b, 0].numpy()                                                 # [H, W]
            p_r, p_b = p_tot, p_tot

        # Masque binaire `P_tot > 0.5` + coupe périphérique `5.0 m (10 px) / > 10 %` (identique au détecteur CD binaire)
        fg_raw = p_tot > 0.5
        fg_deslivered = filter_pure_border_slivers_np(fg_raw, border_px=BORDER_SLIVER_MARGIN_PX)
        if fg_deslivered.any():
            fg_map = fg_deslivered
        elif fg_raw.any():
            fg_map = fg_raw
        else:
            pk_val = float(p_tot.max())
            if pk_val >= 0.15:
                fg_cand = p_tot >= max(0.15, 0.5 * pk_val)
                fg_cand_clean = filter_pure_border_slivers_np(fg_cand, border_px=BORDER_SLIVER_MARGIN_PX)
                fg_map = fg_cand_clean if fg_cand_clean.any() else fg_cand
            else:
                fg_map = np.ones_like(p_tot, dtype=bool)

        ys, xs = np.where(fg_map)
        union_box_1000 = _norm_box_1000(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

        cc_fg, n_fg = ndimage.label(fg_map, structure=struct_8)
        raw_comps: List[Tuple[float, Tuple[int, int, int, int], List[int]]] = []
        all_comps: List[Tuple[float, Tuple[int, int, int, int], List[int]]] = []
        if n_fg > 0:
            flat_cc = cc_fg.ravel()
            areas_all = np.bincount(flat_cc, minlength=int(n_fg) + 1).astype(np.float64)
            masses_all = np.bincount(flat_cc, weights=p_tot.ravel(), minlength=int(n_fg) + 1).astype(np.float64)
            slices_all = ndimage.find_objects(cc_fg)
            for cid, slc in enumerate(slices_all, start=1):
                if slc is None:
                    continue
                area_c = float(areas_all[cid])
                sy_s, sx_s = slc
                item_c = (
                    float(masses_all[cid]) + 1e-4 * area_c,
                    (int(sy_s.start), int(sx_s.start), int(sy_s.stop), int(sx_s.stop)),
                    [int(cid)],
                )
                all_comps.append(item_c)
                if area_c >= min_comp_area:
                    raw_comps.append(item_c)
        if not raw_comps:
            raw_comps = all_comps
        raw_comps.sort(key=lambda it: it[0], reverse=True)

        # Ensembles spatiaux G par distance Euclidienne pixel-à-pixel exacte `d_min <= 30.0 m (60 px)` (0 `obj-blur-obj`)
        grouped_clusters = _group_components_euclidean_metric(cc_fg, p_tot, raw_comps)
        cluster_boxes_1000: List[List[int]] = []
        cluster_grid_descs: List[str] = []
        cluster_grid_sectors: List[List[str]] = []
        subimg_rect_boxes_yx: List[Tuple[int, int, int, int]] = []
        subimg_square_boxes_yx: List[Tuple[int, int, int, int]] = []
        subimg_focus_masks: List[torch.Tensor] = []
        cluster_weights_raw: List[float] = []
        for _, (by0, bx0, by1, bx1), cids_g in grouped_clusters:
            cluster_boxes_1000.append(_norm_box_1000(bx0, by0, bx1, by1))
            cm_g = np.isin(cc_fg, cids_g)
            cluster_weights_raw.append(float(max(cm_g.sum(), 1)) ** 0.5)
            g_desc, g_secs = compute_3x3_grid_locus_from_mask(
                cluster_prob_2d=cm_g.astype(np.float32),
                box_yx=(by0, bx0, by1, bx1),
                min_obj_share=0.15,
            )
            cluster_grid_descs.append(g_desc)
            cluster_grid_sectors.append(g_secs)
            subimg_rect_boxes_yx.append(_centered_rect_fgvp_roi((by0, bx0, by1, bx1)))
            subimg_square_boxes_yx.append(_centered_square_fgvp_roi((by0, bx0, by1, bx1)))
            subimg_focus_masks.append(torch.from_numpy(cm_g.astype(np.float32)).unsqueeze(0))  # [1, H, W]
        w_sum_g = max(sum(cluster_weights_raw), 1e-6)
        cluster_weights = [float(w_v / w_sum_g) for w_v in cluster_weights_raw]

        # Fenêtres carrées `FGVP` sans distorsion pour `RemoteCLIP` (`224x224`)
        zoom_sorted = sorted(
            list(enumerate(grouped_clusters)),
            key=lambda pair: (
                pair[1][0] * (1.0 - float(max(pair[1][1][2] - pair[1][1][0], pair[1][1][3] - pair[1][1][1])) / float(base_side)),
                pair[1][0],
            ),
            reverse=True,
        )
        cluster_crop_boxes_yx: List[Tuple[int, int, int, int]] = []
        cluster_crop_focus_masks: List[torch.Tensor] = []
        cluster_roi_masses: List[float] = []
        for orig_g_idx, (m_g, box_g, _) in zoom_sorted:
            w_yx = subimg_square_boxes_yx[orig_g_idx]
            by0, bx0, by1, bx1 = box_g
            c_y, c_x = 0.5 * float(by0 + by1), 0.5 * float(bx0 + bx1)
            if any((ry0 <= c_y <= ry1 and rx0 <= c_x <= rx1) for (ry0, rx0, ry1, rx1) in cluster_crop_boxes_yx):
                continue
            cluster_crop_boxes_yx.append(w_yx)
            cluster_crop_focus_masks.append(subimg_focus_masks[orig_g_idx])
            wy0, wx0, wy1, wx1 = w_yx
            cluster_roi_masses.append(max(float(p_tot[wy0:wy1, wx0:wx1].sum()), float(m_g), 1e-4))

        crop_box_yx = subimg_rect_boxes_yx[0]
        secondary_crop_box_yx = subimg_rect_boxes_yx[1] if len(subimg_rect_boxes_yx) >= 2 else None
        crop_box_1000 = _norm_box_1000(crop_box_yx[1], crop_box_yx[0], crop_box_yx[3], crop_box_yx[2])

        annotated_loci = [f"{b1000} ({g_d})" for b1000, g_d in zip(cluster_boxes_1000, cluster_grid_descs)]
        focal_desc = "; ".join(annotated_loci)
        g_cnt = len(cluster_boxes_1000)
        n_raw_comps = len(raw_comps)
        is_multi_change = bool(g_cnt >= 2 or n_raw_comps >= 3)
        merge_directive = (
            f"Observed change coordinates in [0, 1000]: {focal_desc}."
            if g_cnt == 1
            else f"Observed change coordinates ({g_cnt} separate locations) in [0, 1000]: {focal_desc}."
        )

        kept_cids = [cid_m for _, _, c_l in grouped_clusters for cid_m in c_l]
        fg_kept = np.isin(cc_fg, kept_cids) if kept_cids else fg_map

        out_list.append({
            "full_hw": (H, W),
            "n_raw_comps": n_raw_comps,
            "is_multi_change": is_multi_change,
            "fg_clean_mask": torch.from_numpy(fg_kept.astype(np.float32)).unsqueeze(0),  # [1, H, W]
            "subimg_rect_boxes_yx": subimg_rect_boxes_yx,
            "subimg_square_boxes_yx": subimg_square_boxes_yx,
            "subimg_focus_masks": subimg_focus_masks,
            "crop_box_yx": crop_box_yx,
            "secondary_crop_box_yx": secondary_crop_box_yx,
            "cluster_crop_boxes_yx": cluster_crop_boxes_yx,
            "cluster_crop_focus_masks": cluster_crop_focus_masks,
            "cluster_roi_masses": cluster_roi_masses,
            "cluster_grid_descs": cluster_grid_descs,
            "cluster_grid_sectors": cluster_grid_sectors,
            "cluster_weights": cluster_weights,
            "primary_roi_mass": cluster_roi_masses[0],
            "secondary_roi_mass": cluster_roi_masses[1] if len(cluster_roi_masses) >= 2 else 0.0,
            "cluster_boxes_1000": cluster_boxes_1000,
            "crop_box_1000": crop_box_1000,
            "union_box_1000": union_box_1000,
            "has_bldg": bool(fg_map.any()),
            "has_road": False,
            "n_total_zones": g_cnt,
            "focal_region_desc": focal_desc,
            "merge_modality_directive": merge_directive,
        })
    return out_list


class Qwen3VLTriHeadModel(nn.Module):
    """
    Architecture ChanGen — Privileged Binary-GT Asymmetric Teacher (8B) & 1-Pass Tri-Head Binary-CD Student (2B) :
    - Décomposition spatiale en sous-images bi-temporelles Rect-FGVP + templates D4 3x3 analytiques + fusion T=0.
    - Zéro ban-list lexicale (`NO_CHANGE_BAN_PHRASES = ()`, `0` `bad_words_ids`).
    """

    LORA_TARGET_MODULES: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    NO_CHANGE_BAN_PHRASES: Tuple[str, ...] = ()

    TEACHER_GROUP_DIFF_SYS_PROMPT: str = (
        "You are an Earth observation expert analyzing before and after overhead satellite views. Looking straight "
        "down from above, you observe only horizontal top surfaces, colors, sizes, and ground layouts; ignore cast "
        "shadows, lighting or seasonal shifts, vehicles, vertical walls, and minor architectural details. Focus on "
        "permanent changes inside the sharp region, using the blurred surroundings to infer their land use and "
        "specific functional category."
    )

    TEACHER_GROUP_DIFF_USER_PROMPT: str = (
        "Concisely describe all permanent changes inside the sharp region from the first view to the second in "
        "natural lowercase English using plain unhyphenated words, omitting frame positions and compass directions. "
        "If only vegetation or unpaved ground changed, state that transition in a few simple words. Otherwise, make "
        "all newly built, added, extended, or cleared features inside the sharp region the main subject, naming every "
        "distinct functional category that newly appeared from the first view to the second (grouping similar items "
        "of the same category): give each specific functional category rather than a generic term, color, layout, and "
        "any distinctive shape or scale, noting any replaced greenery or ground in one or two words."
    )

    TEACHER_SYSTEM_PROMPT_EN: str = (
        "You are an Earth observation expert analyzing before and after overhead satellite views. Looking straight "
        "down from above, you observe only horizontal top surfaces, colors, sizes, and ground layouts; ignore cast "
        "shadows, lighting or seasonal shifts, vehicles, vertical walls, and minor architectural details."
    )

    TEACHER_PMI_USER_PROMPT: str = (
        "Concisely describe all permanent physical changes between the two views in natural lowercase English using "
        "plain unhyphenated words. Make all newly built, added, extended, or cleared features the main subject, "
        "naming every distinct functional category that newly appeared rather than a generic term, color, layout or "
        "distinctive scale, continuity with surroundings, and spatial location within the frame, noting any "
        "replaced greenery or ground in one or two words."
    )

    SYSTEM_PROMPT_EN: str = (
        "You are a remote sensing assistant analyzing before and after overhead satellite views."
    )

    STUDENT_MIXED_PROMPTS: Tuple[str, ...] = (
        "Describe all permanent changes between the two satellite views, or state if there is no change.",
        "What permanent changes occurred from the first overhead view to the second, if any?",
        "Summarize any permanent physical changes across these two satellite views, or state if nothing changed.",
        "Compare the before and after overhead views and describe all permanent changes, if any.",
        "Identify all permanent changes between the first and second satellite views, or indicate no change.",
        "Report all permanent land use changes between the two overhead views, or state if there is no change.",
    )

    STUDENT_CHANGE_PROMPTS: Tuple[str, ...] = (
        "Describe all permanent changes between the two satellite views.",
        "What permanent changes occurred from the first overhead view to the second?",
        "Summarize all permanent physical changes across these two satellite views.",
        "Compare the before and after overhead views and describe all permanent changes.",
        "Identify all permanent changes between the first and second satellite views.",
        "Report all permanent land use changes between the two overhead views.",
    )

    DEFAULT_VLM_USER_TEXT: str = STUDENT_CHANGE_PROMPTS[0]

    MIXED_VLM_USER_TEXT: str = STUDENT_MIXED_PROMPTS[0]

    def get_active_default_prompt(self, base_prompt: Optional[str] = None) -> str:
        if base_prompt:
            return base_prompt
        return self.DEFAULT_VLM_USER_TEXT if self.binary_routing == "gt" else self.MIXED_VLM_USER_TEXT

    def sample_student_user_prompt(self, base_prompt: Optional[str] = None) -> str:
        if base_prompt and "<|im_start|>" not in base_prompt:
            return base_prompt
        if self.training:
            pool = self.STUDENT_CHANGE_PROMPTS if self.binary_routing == "gt" else self.STUDENT_MIXED_PROMPTS
            return random.choice(pool)
        return self.get_active_default_prompt()

    def __init__(
        self,
        qwen_model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        vlm_img_size: int = 512,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        focus_head_init_gamma: float = 0.50,
        num_attn_heads_fallback: int = 16,
        num_layers_fallback: int = 28,
        binary_routing: str = "gt",
        checkpoint_p1: Optional[str] = None,
        use_llm: bool = True,
        finetune_llm: bool = True,
        load_in_4bit: bool = False,
        llm_dim: int = 2048,
        device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu",
        **kwargs,
    ):
        super().__init__()
        self.qwen_model_name = qwen_model_name
        self.vlm_img_size = int(vlm_img_size)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.focus_head_init_gamma = float(focus_head_init_gamma)
        self.binary_routing = str(binary_routing).lower().strip()
        self.use_llm = bool(use_llm)
        self.finetune_llm = bool(finetune_llm)
        self.load_in_4bit = bool(load_in_4bit)
        self.llm_dim = int(llm_dim)
        self.device = torch.device(device)

        self.llm: Optional[nn.Module] = None
        self.processor: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self._non_english_token_mask: Optional[torch.Tensor] = None
        self._newline_token_id_set: set = set()
        self._no_change_bad_words_cache: Optional[List[List[int]]] = None

        self._adaln_enabled: bool = True
        self._active_cd_mask: Optional[torch.Tensor] = None
        self._active_cd_mask_second: Optional[torch.Tensor] = None
        self._active_input_ids: Optional[torch.Tensor] = None
        self._active_kv_salience: Optional[torch.Tensor] = None
        self._active_group_size: int = 1
        self._current_llm_layer_idx: Optional[int] = None
        self._last_v1_unique: Optional[torch.Tensor] = None
        self._last_v2_unique: Optional[torch.Tensor] = None
        self._last_m_tilde: Optional[torch.Tensor] = None
        self._last_m_road_grid: Optional[torch.Tensor] = None
        self._last_m_bldg_grid: Optional[torch.Tensor] = None
        self._last_cd_road_full: Optional[torch.Tensor] = None
        self._last_cd_bldg_full: Optional[torch.Tensor] = None
        self._hook_handles: List[Any] = []

        self._record_interp: bool = False
        self._interp_pos_per_row: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self._interp_cur_step: Optional[Dict[str, Any]] = None
        self._interp_steps: List[Dict[str, torch.Tensor]] = []
        self._last_interp_records: Optional[List[Optional[Dict[str, Any]]]] = None

        self._img_cache_sig: Optional[Tuple[Any, ...]] = None
        self._img_cache_pils: Optional[List[List[Image.Image]]] = None
        self._img_cache_bf: Optional[Dict[str, torch.Tensor]] = None
        self._supports_logits_to_keep: bool = False

        if self.use_llm:
            self._init_qwen_vlm()
            n_layers, n_heads = self._infer_llm_layers_and_heads()
        else:
            n_layers, n_heads = int(num_layers_fallback), int(num_attn_heads_fallback)

        init_g = torch.zeros((n_layers, n_heads), dtype=torch.float32)
        init_g[:, 0::4] = float(focus_head_init_gamma)                                  # 25% Focus-A
        init_g[:, 2::4] = float(focus_head_init_gamma)                                  # 25% Focus-B
        self.attn_head_gamma = nn.Parameter(init_g.to(device=self.device, dtype=torch.float32))

        if self.use_llm and self.llm is not None:
            self._install_adaln_and_sdpa_hooks()

        if checkpoint_p1 is not None and str(checkpoint_p1).strip().lower() not in ("", "none", "null"):
            self.load_checkpoint(str(checkpoint_p1))


    def _infer_llm_layers_and_heads(self) -> Tuple[int, int]:
        layers = self._get_vlm_decoder_layers()
        n_layers = len(layers)
        cfg = getattr(self.llm, "config", None)
        n_heads = None
        for sub_cfg in (getattr(cfg, "text_config", None), cfg):
            if sub_cfg is not None and hasattr(sub_cfg, "num_attention_heads"):
                val = getattr(sub_cfg, "num_attention_heads")
                if isinstance(val, int) and val > 0:
                    n_heads = val
                    break
        if n_heads is None:
            raise RuntimeError("[ERREUR FATALE Qwen3VLGrpoV8Player1] `num_attention_heads` introuvable dans `llm.config`.")
        return n_layers, n_heads

    def _init_qwen_vlm(self) -> None:
        from transformers import AutoConfig, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.qwen_model_name, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self._ensure_processor_supports_highres()

        cfg = AutoConfig.from_pretrained(self.qwen_model_name, trust_remote_code=True)
        m_type = getattr(cfg, "model_type", "").lower()
        if "qwen3_vl" in m_type:
            from transformers import Qwen3VLForConditionalGeneration
            model_cls = Qwen3VLForConditionalGeneration
        elif "qwen2_5_vl" in m_type:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_cls = Qwen2_5_VLForConditionalGeneration
        else:
            from transformers import AutoModelForImageTextToText
            model_cls = AutoModelForImageTextToText

        is_cuda = (self.device.type == "cuda" and torch.cuda.is_available())
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if is_cuda else torch.float32

        # Force `attn_implementation="sdpa"` pour supporter nativement le biais additif 4D Split-Head en CUDA
        if self.load_in_4bit and is_cuda:
            from transformers import BitsAndBytesConfig
            q_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.llm = model_cls.from_pretrained(
                self.qwen_model_name,
                quantization_config=q_cfg,
                device_map={"": dev_idx},
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
        else:
            dev_map = {"": self.device} if is_cuda else None
            try:
                self.llm = model_cls.from_pretrained(
                    self.qwen_model_name,
                    dtype=dtype,
                    device_map=dev_map,
                    attn_implementation="sdpa",
                    trust_remote_code=True,
                )
            except TypeError:
                self.llm = model_cls.from_pretrained(
                    self.qwen_model_name,
                    torch_dtype=dtype,
                    device_map=dev_map,
                    attn_implementation="sdpa",
                    trust_remote_code=True,
                )

        emb_w = self.llm.get_input_embeddings().weight
        self.llm_dim = int(emb_w.shape[1])

        if self.finetune_llm:
            from peft import LoraConfig, get_peft_model, TaskType
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=list(self.LORA_TARGET_MODULES),
                bias="none",
            )
            self.llm = get_peft_model(self.llm, peft_cfg)
            vis_mod = self._get_vlm_visual_module()
            if vis_mod is None:
                raise RuntimeError("[Qwen3VLGrpoV8Player1] Module visuel ViT introuvable dans Qwen3-VL.")
            for p in vis_mod.parameters():
                p.requires_grad_(False)
            if not self.load_in_4bit:
                self.llm = self.llm.to(device=self.device, dtype=dtype)
        else:
            for p in self.llm.parameters():
                p.requires_grad_(False)
            self.llm.eval()

        self._detect_logits_to_keep_support()
        self._install_vit_batch_cache()
        self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), self.device)

    def _detect_logits_to_keep_support(self) -> None:
        self._supports_logits_to_keep = False
        cand = self.llm
        for _ in range(4):
            if cand is None:
                break
            try:
                if "logits_to_keep" in inspect.signature(cand.forward).parameters:
                    self._supports_logits_to_keep = True
                    return
            except (TypeError, ValueError):
                pass
            cand = getattr(cand, "base_model", None) or getattr(cand, "model", None)

    def _ensure_processor_supports_highres(self) -> None:
        """Garantit la résolution `vlm_img_size=512` (`16 x 16 = 256` tokens par image) dans `image_processor`."""
        ip = getattr(self.processor, "image_processor", None)
        if ip is None or self.vlm_img_size <= 0:
            return
        target_px = int(self.vlm_img_size * self.vlm_img_size)
        if hasattr(ip, "max_pixels") and isinstance(ip.max_pixels, int) and ip.max_pixels < target_px:
            ip.max_pixels = target_px
        if hasattr(ip, "min_pixels") and isinstance(ip.min_pixels, int) and ip.min_pixels > target_px:
            ip.min_pixels = target_px
        sz = getattr(ip, "size", None)
        if isinstance(sz, dict):
            if "longest_edge" in sz and isinstance(sz["longest_edge"], int) and sz["longest_edge"] < target_px:
                sz["longest_edge"] = target_px
            if "shortest_edge" in sz and isinstance(sz["shortest_edge"], int) and sz["shortest_edge"] > target_px:
                sz["shortest_edge"] = target_px

    def _get_vlm_visual_module(self) -> Optional[nn.Module]:
        for path in (
            ("visual",),
            ("model", "visual"),
            ("base_model", "model", "visual"),
            ("base_model", "model", "model", "visual"),
        ):
            obj = self.llm
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, nn.Module):
                return obj
        return None

    def _get_vlm_decoder_layers(self) -> nn.ModuleList:
        for path in (
            ("model", "language_model", "layers"),
            ("base_model", "model", "model", "language_model", "layers"),
            ("model", "layers"),
            ("base_model", "model", "model", "layers"),
            ("language_model", "model", "layers"),
            ("base_model", "model", "language_model", "model", "layers"),
        ):
            obj = self.llm
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, nn.ModuleList) and len(obj) > 0:
                return obj
        raise RuntimeError("[Qwen3VLGrpoV8Player1] Impossible de localiser `layers` du décodeur LLM.")

    def _get_image_token_id(self) -> int:
        if self.llm is not None and hasattr(self.llm, "config"):
            for sub_c in (getattr(self.llm.config, "text_config", None), self.llm.config):
                tid = getattr(sub_c, "image_token_id", None) if sub_c is not None else None
                if isinstance(tid, int) and tid >= 0:
                    return tid
        tid = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if not isinstance(tid, int) or tid < 0:
            raise RuntimeError("[Qwen3VLGrpoV8Player1] Token `<|image_pad|>` introuvable.")
        return tid

    @staticmethod
    def _repeat_vis_output(out_v: Any, group_size: int, n_imgs_unique: int) -> Any:
        def _map_tensor(t: torch.Tensor) -> torch.Tensor:
            if group_size == 1:
                return t
            b_u = n_imgs_unique // 2
            return t.view(b_u, -1, t.size(-1)).repeat_interleave(group_size, dim=0).reshape(-1, t.size(-1))

        def _map_any(val: Any) -> Any:
            if isinstance(val, torch.Tensor):
                return _map_tensor(val)
            if isinstance(val, list):
                return [_map_any(x) for x in val]
            if isinstance(val, tuple):
                return tuple(_map_any(x) for x in val)
            return val

        if isinstance(out_v, (torch.Tensor, list, tuple)):
            return _map_any(out_v)
        if isinstance(out_v, dict):
            # En transformers >= 5.0, `get_image_features` mute `vision_output.pooler_output = torch.split(...)` in-place !
            # On reconstruit systématiquement une instance neuve (même pour `group_size == 1`) pour protéger `vis_mod._v8_out`.
            mapped_kwargs = {k: _map_any(v) for k, v in out_v.items()}
            try:
                return type(out_v)(**mapped_kwargs)
            except TypeError:
                cloned = copy.copy(out_v)
                for k, v in mapped_kwargs.items():
                    cloned[k] = v
                    if hasattr(cloned, k):
                        setattr(cloned, k, v)
                return cloned
        if hasattr(out_v, "__dict__"):
            cloned = copy.copy(out_v)
            for k, v in vars(out_v).items():
                setattr(cloned, k, _map_any(v))
            return cloned
        return out_v

    def _install_vit_batch_cache(self) -> None:
        vis_mod = self._get_vlm_visual_module()
        if vis_mod is None or getattr(vis_mod, "_v8_cached", False):
            return
        orig_fwd = vis_mod.forward

        def _cached_fwd(hidden_states: torch.Tensor, *v_args, **v_kwargs):
            pos_thw = len(v_args) > 0 and isinstance(v_args[0], torch.Tensor)
            grid_thw: torch.Tensor = v_args[0] if pos_thw else v_kwargs["grid_thw"]
            g_sz = self._active_group_size
            total_imgs = int(grid_thw.size(0))
            if g_sz > 1 and total_imgs % (2 * g_sz) == 0:
                b_u = total_imgs // (2 * g_sz)
                patches_per_pair = hidden_states.size(0) // (b_u * g_sz)
                hs_unique = hidden_states.view(b_u, g_sz, patches_per_pair, -1)[:, 0, :, :].reshape(b_u * patches_per_pair, -1)
                thw_unique = grid_thw.view(b_u, g_sz, 2, 3)[:, 0, :, :].reshape(2 * b_u, 3)
            else:
                g_sz = 1
                hs_unique = hidden_states
                thw_unique = grid_thw

            sig = (
                hs_unique.shape,
                hs_unique.device,
                float(hs_unique.flatten()[0].item()),
                float(hs_unique.flatten()[-1].item()),
                float(hs_unique.flatten()[hs_unique.numel() // 2].item()),
                float(hs_unique.float().sum().item()),
            )
            if getattr(vis_mod, "_v8_sig", None) != sig:
                with torch.no_grad():
                    if pos_thw:
                        vis_mod._v8_out = orig_fwd(hs_unique, thw_unique, *v_args[1:], **v_kwargs)
                    else:
                        kw_u = dict(v_kwargs)
                        kw_u["grid_thw"] = thw_unique
                        vis_mod._v8_out = orig_fwd(hs_unique, *v_args, **kw_u)
                vis_mod._v8_sig = sig
            return self._repeat_vis_output(vis_mod._v8_out, g_sz, int(thw_unique.size(0)))

        vis_mod.forward = _cached_fwd
        vis_mod._v8_cached = True

        ip = getattr(self.processor, "image_processor", None)
        if ip is not None and not getattr(ip, "_v8_ip_cached", False):
            from transformers.image_processing_utils import BatchFeature
            orig_ip_cls = ip.__class__

            class _CachedV8IP(orig_ip_cls):
                _v8_ip_cached = True

                def __call__(self, images, *ip_args, **ip_kwargs):
                    override = getattr(self, "_v8_override_bf", None)
                    if override is not None:
                        return BatchFeature(
                            data={k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in override.items()}
                        )
                    return super().__call__(images, *ip_args, **ip_kwargs)

            ip.__class__ = _CachedV8IP

    def _grounding_layer_band(self) -> Tuple[int, int]:
        """Sélectionne la bande de couches médianes-hautes portant l'ancrage spatial mot <-> objet."""
        n_l = int(self.attn_head_gamma.size(0))
        l_start = n_l // 3
        l_end = max(l_start + 1, int(round(n_l * 0.86)))
        return l_start, min(n_l, l_end)

    @contextlib.contextmanager
    def _adaln_context(self, m_cd: torch.Tensor, input_ids: torch.Tensor, group_size: int = 1, enabled: bool = True):
        global _ACTIVE_TRIHEAD_SDPA_OWNER
        prev_owner = _ACTIVE_TRIHEAD_SDPA_OWNER
        prev_en = self._adaln_enabled
        prev_m = self._active_cd_mask
        prev_ids = self._active_input_ids
        prev_sal = self._active_kv_salience
        prev_g = self._active_group_size

        _ACTIVE_TRIHEAD_SDPA_OWNER = self if enabled else None
        self._adaln_enabled = enabled
        self._active_cd_mask = m_cd
        self._active_input_ids = input_ids
        self._active_kv_salience = None
        self._active_group_size = int(group_size)
        try:
            yield
        finally:
            self._current_llm_layer_idx = None
            _ACTIVE_TRIHEAD_SDPA_OWNER = prev_owner
            self._adaln_enabled = prev_en
            self._active_cd_mask = prev_m
            self._active_input_ids = prev_ids
            self._active_kv_salience = prev_sal
            self._active_group_size = prev_g

    def _build_vocab_masks(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        if self._non_english_token_mask is not None and self._non_english_token_mask.numel() == vocab_size:
            return self._non_english_token_mask.to(device)

        mask = torch.ones(vocab_size, dtype=torch.bool)
        newline_ids = set()
        vocab = self.tokenizer.get_vocab()
        for tok_str, tok_id in vocab.items():
            if 0 <= tok_id < vocab_size:
                is_ascii_bpe = all((32 <= ord(c) <= 126) or (ord(c) in (266, 288)) for c in tok_str)
                if is_ascii_bpe:
                    mask[tok_id] = False
                if "Ċ" in tok_str or "\n" in tok_str:
                    newline_ids.add(tok_id)
        for sp_id in getattr(self.tokenizer, "all_special_ids", []):
            if 0 <= sp_id < vocab_size:
                mask[sp_id] = False
        for sp_tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"):
            tid = self.tokenizer.convert_tokens_to_ids(sp_tok)
            if isinstance(tid, int) and 0 <= tid < vocab_size:
                mask[tid] = False
        for nl_str in ("\n", "assistant\n"):
            nl_toks = self.tokenizer.encode(nl_str, add_special_tokens=False)
            if nl_toks:
                newline_ids.add(int(nl_toks[-1]))

        self._newline_token_id_set = newline_ids
        self._non_english_token_mask = mask.to(device)
        return self._non_english_token_mask

    def _build_chat_prompt(self, user_text: Optional[str] = None) -> str:
        u_txt = user_text if (user_text and "<|im_start|>" not in user_text) else self.get_active_default_prompt()
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_PROMPT_EN}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": u_txt}]},
        ]
        txt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if txt.endswith("<think>\n"):
            txt = txt[: -len("<think>\n")] + "<think>\n\n</think>\n\n"
        return txt

    def _encode_images_once(
        self,
        im1: torch.Tensor,          # [B, 3, H, W] in [0, 1]
        im2: torch.Tensor,          # [B, 3, H, W] in [0, 1]
    ) -> Tuple[List[List[Image.Image]], Dict[str, torch.Tensor]]:
        """Upsample bicubique vers `512 x 512` (`16 x 16 = 256` tokens par image) mis en cache par batch."""
        sig = (
            im1.shape,
            im1.device,
            float(im1.flatten()[0].item()),
            float(im2.flatten()[-1].item()),
            float(im2.flatten()[im2.numel() // 2].item()),
            float(im1.float().sum().item()),
            float(im2.float().sum().item()),
        )
        if self._img_cache_sig == sig and self._img_cache_pils is not None and self._img_cache_bf is not None:
            return self._img_cache_pils, self._img_cache_bf

        B = im1.size(0)
        x1 = im1.detach().float()
        x2 = im2.detach().float()
        if self.vlm_img_size > 0 and x1.shape[-2:] != (self.vlm_img_size, self.vlm_img_size):
            x1 = F.interpolate(x1, size=(self.vlm_img_size, self.vlm_img_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x2 = F.interpolate(x2, size=(self.vlm_img_size, self.vlm_img_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        pil_pairs: List[List[Image.Image]] = []
        pil_flat: List[Image.Image] = []
        arr1 = (x1.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        arr2 = (x2.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        for b in range(B):
            p1_img, p2_img = Image.fromarray(arr1[b]), Image.fromarray(arr2[b])
            pil_pairs.append([p1_img, p2_img])
            pil_flat.extend([p1_img, p2_img])

        ip = self.processor.image_processor
        ip._v8_override_bf = None
        img_out = ip(images=pil_flat, return_tensors="pt")
        bf_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in img_out.items()}
        self._img_cache_sig = sig
        self._img_cache_pils = pil_pairs
        self._img_cache_bf = bf_cpu
        return pil_pairs, bf_cpu

    def _build_batched_vlm_inputs(
        self,
        texts: List[str],           # len = B * G
        im1: torch.Tensor,          # [B, 3, H, W]
        im2: torch.Tensor,          # [B, 3, H, W]
        group_size: int,
        device: torch.device,
        dtype: torch.dtype,
        pad_to_multiple: int = 0,
    ) -> Dict[str, Any]:
        B = im1.size(0)
        if len(texts) != B * group_size:
            raise ValueError(f"Attendu {B * group_size} textes, reçu {len(texts)}")

        pil_pairs_u, bf_u = self._encode_images_once(im1, im2)
        pv_u = bf_u["pixel_values"]                                                    # [2*B*N_p, C_p]
        thw_u = bf_u["image_grid_thw"]                                                 # [2*B, 3]

        if group_size > 1:
            pv_rep = pv_u.view(B, -1, pv_u.size(-1)).repeat_interleave(group_size, dim=0).reshape(-1, pv_u.size(-1))
            thw_rep = thw_u.view(B, 2, 3).repeat_interleave(group_size, dim=0).reshape(2 * B * group_size, 3)
            pil_pairs_bg = [pil_pairs_u[b] for b in range(B) for _ in range(group_size)]
            override_bf = dict(bf_u)
            override_bf["pixel_values"] = pv_rep
            override_bf["image_grid_thw"] = thw_rep
        else:
            pil_pairs_bg = pil_pairs_u
            override_bf = bf_u

        ip = self.processor.image_processor
        ip._v8_override_bf = override_bf
        try:
            raw_inputs = self.processor(
                text=texts,
                images=pil_pairs_bg,
                padding=True,
                return_tensors="pt",
            )
        finally:
            ip._v8_override_bf = None

        if pad_to_multiple > 1 and "input_ids" in raw_inputs:
            b_eff, l_cur = raw_inputs["input_ids"].shape
            pad_left = (pad_to_multiple - (l_cur % pad_to_multiple)) % pad_to_multiple
            if pad_left > 0:
                pad_id = int(self.tokenizer.pad_token_id or 0)
                for k_in, v_in in list(raw_inputs.items()):
                    if isinstance(v_in, torch.Tensor) and v_in.dim() == 2 and v_in.shape == (b_eff, l_cur):
                        raw_inputs[k_in] = F.pad(v_in, (pad_left, 0), value=(pad_id if k_in == "input_ids" else 0))

        model_inputs: Dict[str, Any] = {}
        for k, v in raw_inputs.items():
            if k == "pixel_values":
                model_inputs[k] = v.to(device=device, dtype=dtype)
            elif isinstance(v, torch.Tensor):
                model_inputs[k] = v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            else:
                model_inputs[k] = v
        return model_inputs

    def evaluate_group_logprobs(
        self,
        im1: torch.Tensor,                  # [B, 3, H, W]
        im2: torch.Tensor,                  # [B, 3, H, W]
        m_cd: torch.Tensor,                 # [B, 1, H, W]
        captions_bg: List[str],             # len = B * G
        group_size: int,
        prompt: Optional[str] = None,
        compute_base_ref: bool = True,
        compute_policy: bool = True,
    ) -> Dict[str, Any]:
        B = im1.size(0)
        BG = B * group_size
        if len(captions_bg) != BG:
            raise ValueError(f"Attendu {BG} captions, reçu {len(captions_bg)}")

        device = im1.device
        dtype = next(self.llm.parameters()).dtype
        u_txt = prompt if (prompt and "<|im_start|>" not in prompt) else self.get_active_default_prompt()

        texts: List[str] = []
        for cap in captions_bg:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_PROMPT_EN}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": u_txt}]},
                {"role": "assistant", "content": [{"type": "text", "text": cap.strip()}]},
            ]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

        proc_inputs = self._build_batched_vlm_inputs(texts, im1, im2, group_size, device, dtype, pad_to_multiple=32)
        input_ids = proc_inputs["input_ids"]                                           # [BG, L_tot]
        L_tot = input_ids.size(1)

        im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ids_cpu = input_ids.detach().cpu().tolist()

        spans: List[Tuple[int, int]] = []
        for row in ids_cpu:
            last_start = -1
            for pos in range(L_tot - 1, -1, -1):
                if row[pos] == im_start_id:
                    last_start = pos
                    break
            if last_start < 0:
                raise RuntimeError("[Qwen3VLGrpoV8Player1] Délimiteur `<|im_start|>` introuvable.")
            cap_s = last_start + 3
            for off in range(1, 6):
                if last_start + off < L_tot and row[last_start + off] in self._newline_token_id_set:
                    cap_s = last_start + off + 1
                    break
            cap_e = L_tot
            for pos in range(cap_s, L_tot):
                if row[pos] == im_end_id:
                    cap_e = pos
                    break
            spans.append((cap_s, min(L_tot, cap_e + 1)))

        min_s = min(s for s, _ in spans)
        llm_kw: Dict[str, Any] = {"use_cache": False}
        if self._supports_logits_to_keep:
            llm_kw["logits_to_keep"] = max(1, L_tot - (min_s - 1))

        base_tok_lps: List[torch.Tensor] = []
        if compute_base_ref:
            with torch.no_grad():
                with self._adaln_context(m_cd=m_cd, input_ids=input_ids, group_size=group_size, enabled=False):
                    with self.disable_adaln_and_lora():
                        base_out = self.llm(**proc_inputs, **llm_kw)
                        base_logits = base_out.logits
                        off_b = L_tot - int(base_logits.size(1))
                        for i, (s, e) in enumerate(spans):
                            if e <= s or s < 1:
                                raise RuntimeError(f"Span caption vide {(s, e)} sur candidat {i}")
                            lg = F.log_softmax(base_logits[i, s - 1 - off_b : e - 1 - off_b, :].float(), dim=-1)
                            tgt = input_ids[i, s:e].unsqueeze(-1)
                            base_tok_lps.append(lg.gather(-1, tgt).squeeze(-1).detach())
                        del base_out, base_logits

        pol_tok_lps: List[torch.Tensor] = []
        if compute_policy:
            with self._adaln_context(m_cd=m_cd, input_ids=input_ids, group_size=group_size, enabled=True):
                pol_out = self.llm(**proc_inputs, **llm_kw)
            pol_logits = pol_out.logits
            off_p = L_tot - int(pol_logits.size(1))
            for i, (s, e) in enumerate(spans):
                lg = F.log_softmax(pol_logits[i, s - 1 - off_p : e - 1 - off_p, :].float(), dim=-1)
                tgt = input_ids[i, s:e].unsqueeze(-1)
                pol_tok_lps.append(lg.gather(-1, tgt).squeeze(-1))
            del pol_out, pol_logits

        return {
            "policy_token_logprobs": pol_tok_lps,
            "base_token_logprobs": base_tok_lps,
            "caption_token_ids": [ids_cpu[i][s:e] for i, (s, e) in enumerate(spans)],
        }

    @contextlib.contextmanager
    def disable_adaln_and_lora(self):
        global _ACTIVE_TRIHEAD_SDPA_OWNER
        if self.llm is None:
            raise RuntimeError("[Qwen3VLTriHeadV10Player1] `self.llm` non initialisé.")
        prev_owner = _ACTIVE_TRIHEAD_SDPA_OWNER
        prev_en = self._adaln_enabled
        _ACTIVE_TRIHEAD_SDPA_OWNER = None
        self._adaln_enabled = False
        try:
            if hasattr(self.llm, "disable_adapter"):
                with self.llm.disable_adapter():
                    yield
            elif not self.finetune_llm:
                yield
            else:
                raise RuntimeError("[Qwen3VLTriHeadV10Player1] `disable_adapter()` requis quand `finetune_llm=True`.")
        finally:
            _ACTIVE_TRIHEAD_SDPA_OWNER = prev_owner
            self._adaln_enabled = prev_en

    @contextlib.contextmanager
    def _teacher_split_head_context(
        self,
        m_cd: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        group_size: int = 1,
        m_cd_second: Optional[torch.Tensor] = None,
    ):
        """
        Exécute le Teacher sur `Qwen3-VL Base` (LoRA désactivé) tout en activant le prior Tri-Head continu
        (`25% Bldg`, `25% Road`, `50% Contexte libre`), sur mono-image (`N = g^2`), Dual-View (`Global + Crop` avec
        `m_cd_second` aligné sur le crop) comme sur paire bi-temporelle (`2*g^2`).
        """
        if self.llm is None:
            raise RuntimeError("[Qwen3VLTriHeadV10Player1] `self.llm` non initialisé.")
        if m_cd is None:
            with self.disable_adaln_and_lora():
                yield
            return

        saved_gamma = self.attn_head_gamma.detach().clone()
        prev_m2 = self._active_cd_mask_second
        self._active_cd_mask_second = m_cd_second
        with torch.no_grad():
            self.attn_head_gamma.data.zero_()
            self.attn_head_gamma.data[:, 0::4] = float(self.focus_head_init_gamma)
            self.attn_head_gamma.data[:, 2::4] = float(self.focus_head_init_gamma)
        try:
            if hasattr(self.llm, "disable_adapter"):
                with self.llm.disable_adapter():
                    with self._adaln_context(m_cd=m_cd, input_ids=input_ids, group_size=group_size, enabled=True):
                        yield
            elif not self.finetune_llm:
                with self._adaln_context(m_cd=m_cd, input_ids=input_ids, group_size=group_size, enabled=True):
                    yield
            else:
                raise RuntimeError("[Qwen3VLTriHeadV10Player1] `disable_adapter()` requis quand `finetune_llm=True`.")
        finally:
            self._active_cd_mask_second = prev_m2
            with torch.no_grad():
                self.attn_head_gamma.data.copy_(saved_gamma)

    def _install_adaln_and_sdpa_hooks(self) -> None:
        """
        Hook Tri-Head Split-Attention :
        - Couche 0 (prefill) : projette `(P_bldg, P_road, P_tot)` sur la grille ViT `g x g` et centre chaque carte.
        - Couches `0..L-1` : injecte `gamma[l, h] * m_cent[h]` dans SDPA (`0::4 -> Bldg`, `2::4 -> Road`, `1::2 -> Context`).
        """
        _ensure_global_trihead_sdpa_wrapper()
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        layers = self._get_vlm_decoder_layers()
        img_tok_id = self._get_image_token_id()
        n_heads = self.attn_head_gamma.size(1)
        if len(layers) != self.attn_head_gamma.size(0):
            raise RuntimeError(
                f"[ERREUR FATALE V10] Couches LLM ({len(layers)}) != `attn_head_gamma` ({self.attn_head_gamma.size(0)})"
            )

        def _layer0_pre_hook(module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
            self._current_llm_layer_idx = 0
            if not self._adaln_enabled:
                return None

            use_kwargs = len(args) == 0 and "hidden_states" in kwargs
            hs: torch.Tensor = kwargs["hidden_states"] if use_kwargs else args[0]       # [B_eff, L_cur, D]

            if hs.dim() != 3 or hs.size(1) <= 1:
                if self._active_kv_salience is None:
                    raise RuntimeError("[ERREUR FATALE V10] Step KV-cache `L=1` atteint sans prefill.")
                if self._record_interp and (self._interp_pos_per_row is not None):
                    self._interp_cur_step = {
                        "count": 0, "i1": None, "i2": None, "foc": None, "ctx": None, "bldg": None, "road": None
                    }
                return None

            if self._active_cd_mask is None or self._active_input_ids is None:
                raise RuntimeError("[ERREUR FATALE V10] Forward LLM appelé sans `_active_cd_mask` ou `_active_input_ids`.")

            act_ids = self._active_input_ids
            if (
                hs.size(1) == act_ids.size(1)
                and hs.size(0) > act_ids.size(0)
                and (hs.size(0) % act_ids.size(0) == 0)
            ):
                act_ids = act_ids.repeat_interleave(hs.size(0) // act_ids.size(0), dim=0)
            if hs.size(0) != act_ids.size(0) or hs.size(1) != act_ids.size(1):
                raise RuntimeError(
                    f"[ERREUR FATALE V10] Désalignement hs={tuple(hs.shape[:2])} vs input_ids={tuple(act_ids.shape)}"
                )

            B_eff, L_cur, _ = hs.shape
            p_road, p_bldg, p_tot = unpack_cd_road_bldg_probs(self._active_cd_mask.detach().to(hs.device))
            B_u = p_tot.size(0)
            if B_eff % B_u != 0:
                raise RuntimeError(f"[ERREUR FATALE V10] B_eff={B_eff} non multiple de B_cd={B_u}")
            g_rep = B_eff // B_u

            pos_per_row: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
            n_expected: Optional[int] = None
            num_imgs_expected: Optional[int] = None
            for r_idx in range(B_eff):
                img_pos = (act_ids[r_idx] == img_tok_id).nonzero(as_tuple=True)[0]
                tot_tok = int(img_pos.numel())
                if tot_tok == 0:
                    raise RuntimeError(f"[ERREUR FATALE V10] Aucun `<|image_pad|>` ligne {r_idx}")
                g1 = int(math.isqrt(tot_tok))
                if g1 * g1 == tot_tok:
                    n_imgs, n_tok = 1, tot_tok
                    row_pair: Tuple[torch.Tensor, Optional[torch.Tensor]] = (img_pos, None)
                elif (tot_tok % 2 == 0) and (int(math.isqrt(tot_tok // 2)) ** 2 == tot_tok // 2):
                    n_imgs, n_tok = 2, tot_tok // 2
                    row_pair = (img_pos[:n_tok], img_pos[n_tok:])
                else:
                    raise RuntimeError(
                        f"[ERREUR FATALE V10] `<|image_pad|>` ({tot_tok}) ni grille mono-image g^2 ni bi-image 2*g^2."
                    )
                if n_expected is None:
                    n_expected = n_tok
                    num_imgs_expected = n_imgs
                elif n_tok != n_expected or n_imgs != num_imgs_expected:
                    raise RuntimeError(
                        f"[ERREUR FATALE V10] Grille ViT variable ({n_imgs}x{n_tok} vs {num_imgs_expected}x{n_expected})"
                    )
                pos_per_row.append(row_pair)

            g = int(math.isqrt(int(n_expected)))
            g_road = F.adaptive_avg_pool2d(p_road, (g, g)).flatten(1)                   # [B_u, N]
            g_bldg = F.adaptive_avg_pool2d(p_bldg, (g, g)).flatten(1)                   # [B_u, N]
            g_tot = F.adaptive_avg_pool2d(p_tot, (g, g)).flatten(1)                     # [B_u, N]

            if self._record_interp:
                self._last_m_tilde = g_tot.detach().cpu()
                self._last_m_road_grid = g_road.detach().cpu()
                self._last_m_bldg_grid = g_bldg.detach().cpu()
                self._last_cd_road_full = p_road.detach().cpu()
                self._last_cd_bldg_full = p_bldg.detach().cpu()

            # Masque 100 % agnostique aux classes (`p_tot`) injecté sur toutes les têtes Focus (`0::2` = `0::4` U `2::4`)
            c_tot = g_tot - g_tot.mean(dim=-1, keepdim=True)                            # [B_u, N]

            if self._active_cd_mask_second is not None:
                _, _, p_t2 = unpack_cd_road_bldg_probs(self._active_cd_mask_second.detach().to(hs.device))
                g_t2 = F.adaptive_avg_pool2d(p_t2, (g, g)).flatten(1)                   # [B_u, N]
                c_tot_2 = g_t2 - g_t2.mean(dim=-1, keepdim=True)                        # [B_u, N]
            else:
                c_tot_2 = c_tot

            if g_rep > 1:
                c_tot = c_tot.repeat_interleave(g_rep, dim=0)
                c_tot_2 = c_tot_2.repeat_interleave(g_rep, dim=0)

            # [B_eff, H_q, L_cur] : 50% Focus binaire (`0::2` = `0::4` + `2::4`) | 50% Contexte libre strict (`1::2` = 0.0)
            kv_sal = torch.zeros((B_eff, n_heads, L_cur), device=hs.device, dtype=torch.float32)
            for r_idx in range(B_eff):
                p1_idx, p2_idx = pos_per_row[r_idx]
                kv_sal[r_idx, 0::2, p1_idx] = c_tot[r_idx].unsqueeze(0)
                if p2_idx is not None:
                    kv_sal[r_idx, 0::2, p2_idx] = c_tot_2[r_idx].unsqueeze(0)

            self._active_kv_salience = kv_sal.unsqueeze(2)                              # [B_eff, H_q, 1, L_cur]
            if self._record_interp and num_imgs_expected == 2:
                self._interp_pos_per_row = [(p1.detach(), p2.detach()) for p1, p2 in pos_per_row if p2 is not None]
                self._interp_steps = []
                self._interp_cur_step = {
                    "count": 0, "i1": None, "i2": None, "foc": None, "ctx": None, "bldg": None, "road": None
                }
            return None

        last_layer_idx = len(layers) - 1

        def _make_layer_pre(idx_l: int):
            def _pre(mod, a):
                self._current_llm_layer_idx = idx_l
            return _pre

        def _make_layer_post(idx_l: int):
            def _post(mod, a, out):
                self._current_llm_layer_idx = None
                if (
                    idx_l == last_layer_idx
                    and self._record_interp
                    and (self._interp_cur_step is not None)
                    and self._interp_cur_step["count"] > 0
                ):
                    cnt = float(self._interp_cur_step["count"])
                    step_d = {
                        "i1": self._interp_cur_step["i1"] / cnt,
                        "i2": self._interp_cur_step["i2"] / cnt,
                        "foc": self._interp_cur_step["foc"] / cnt,
                        "ctx": self._interp_cur_step["ctx"] / cnt,
                    }
                    if self._interp_cur_step.get("bldg") is not None:
                        step_d["bldg"] = self._interp_cur_step["bldg"] / cnt
                    if self._interp_cur_step.get("road") is not None:
                        step_d["road"] = self._interp_cur_step["road"] / cnt
                    self._interp_steps.append(step_d)
                    self._interp_cur_step = None
            return _post

        self._hook_handles.append(layers[0].register_forward_pre_hook(_layer0_pre_hook, with_kwargs=True))
        self._hook_handles.append(layers[0].register_forward_hook(_make_layer_post(0)))
        for idx_l in range(1, len(layers)):
            self._hook_handles.append(layers[idx_l].register_forward_pre_hook(_make_layer_pre(idx_l)))
            self._hook_handles.append(layers[idx_l].register_forward_hook(_make_layer_post(idx_l)))

    def _apply_split_head_sdpa(
        self,
        query: torch.Tensor,            # [B_eff, H_q, L_q, d_h]
        key: torch.Tensor,              # [B_eff, H_kv, L_kv, d_h]
        value: torch.Tensor,            # [B_eff, H_kv, L_kv, d_h]
        attn_mask: Optional[torch.Tensor],
        dropout_p: float,
        is_causal: bool,
        layer_idx: int,
        **sdpa_kw,
    ) -> torch.Tensor:
        B_q, H_q, L_q, _ = query.shape
        L_kv = key.size(2)
        kv_sal = self._active_kv_salience                                               # [B_eff, H_q|1, 1, L_init]
        if kv_sal is None or kv_sal.size(0) != B_q or H_q != self.attn_head_gamma.size(1):
            raise RuntimeError(
                f"[ERREUR FATALE Tri-Head SDPA] Formes incompatibles query={tuple(query.shape)}, "
                f"kv_sal={None if kv_sal is None else tuple(kv_sal.shape)}, gamma={tuple(self.attn_head_gamma.shape)}"
            )

        L_init = kv_sal.size(-1)
        if L_kv > L_init:
            kv_sal_cur = F.pad(kv_sal, (0, L_kv - L_init), value=0.0)
        elif L_kv < L_init:
            kv_sal_cur = kv_sal[:, :, :, :L_kv]
        else:
            kv_sal_cur = kv_sal

        gamma_l = self.attn_head_gamma[layer_idx].to(device=query.device, dtype=query.dtype).view(1, H_q, 1, 1)
        head_bias = gamma_l * kv_sal_cur.to(device=query.device, dtype=query.dtype)     # [B_eff, H_q, 1, L_kv]

        base_m: Optional[torch.Tensor] = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                base_m = torch.zeros(attn_mask.shape, device=query.device, dtype=query.dtype).masked_fill(~attn_mask, -1e4)
            else:
                base_m = attn_mask.to(device=query.device, dtype=query.dtype)

        if is_causal and L_q > 1:
            diag_shift = 1 + max(0, L_kv - L_q)
            c_m = torch.triu(
                torch.full((L_q, L_kv), -1e4, device=query.device, dtype=query.dtype),
                diagonal=diag_shift,
            ).view(1, 1, L_q, L_kv)
            base_m = c_m if base_m is None else (base_m + c_m)

        eff_mask = head_bias.expand(B_q, H_q, L_q, L_kv) if base_m is None else (base_m + head_bias)

        if (
            self._record_interp
            and (self._interp_cur_step is not None)
            and (self._interp_pos_per_row is not None)
            and len(self._interp_pos_per_row) == B_q
        ):
            l_s, l_e = self._grounding_layer_band()
            if l_s <= layer_idx < l_e:
                with torch.no_grad():
                    k_eff = key.repeat_interleave(H_q // key.size(1), dim=1) if key.size(1) != H_q else key
                    scale = float(sdpa_kw.get("scale", None) or (1.0 / math.sqrt(query.size(-1))))
                    q_last = query[:, :, -1:, :].float()
                    last_m = head_bias.float() if base_m is None else (base_m[:, :, -1:, :].float() + head_bias.float())
                    logits_last = torch.matmul(q_last, k_eff.float().transpose(-2, -1)) * scale + last_m
                    probs_last = torch.softmax(logits_last, dim=-1).squeeze(2)          # [B_q, H_q, L_kv]

                    bldg_idx = torch.arange(0, H_q, 4, device=probs_last.device)
                    road_idx = torch.arange(2, H_q, 4, device=probs_last.device)
                    foc_idx = torch.arange(0, H_q, 2, device=probs_last.device)
                    ctx_idx = torch.arange(1, H_q, 2, device=probs_last.device)

                    s_i1, s_i2, s_foc, s_ctx, s_bldg, s_road = [], [], [], [], [], []
                    for r_i in range(B_q):
                        p1_i, p2_i = self._interp_pos_per_row[r_i]
                        pr_1 = probs_last[r_i, :, p1_i]                                 # [H_q, N]
                        pr_2 = probs_last[r_i, :, p2_i]                                 # [H_q, N]
                        s_i1.append(pr_1.mean(dim=0))
                        s_i2.append(pr_2.mean(dim=0))
                        pr_vis = pr_1 + pr_2
                        s_foc.append(pr_vis.index_select(0, foc_idx).mean(dim=0))
                        s_ctx.append(pr_vis.index_select(0, ctx_idx).mean(dim=0))
                        s_bldg.append(pr_vis.index_select(0, bldg_idx).mean(dim=0))
                        s_road.append(pr_vis.index_select(0, road_idx).mean(dim=0))

                    t_i1 = torch.stack(s_i1, dim=0).cpu()
                    t_i2 = torch.stack(s_i2, dim=0).cpu()
                    t_foc = torch.stack(s_foc, dim=0).cpu()
                    t_ctx = torch.stack(s_ctx, dim=0).cpu()
                    t_bldg = torch.stack(s_bldg, dim=0).cpu()
                    t_road = torch.stack(s_road, dim=0).cpu()

                    cur = self._interp_cur_step
                    if cur["count"] == 0:
                        cur["i1"], cur["i2"], cur["foc"], cur["ctx"] = t_i1, t_i2, t_foc, t_ctx
                        cur["bldg"], cur["road"] = t_bldg, t_road
                    else:
                        cur["i1"] = cur["i1"] + t_i1
                        cur["i2"] = cur["i2"] + t_i2
                        cur["foc"] = cur["foc"] + t_foc
                        cur["ctx"] = cur["ctx"] + t_ctx
                        cur["bldg"] = cur["bldg"] + t_bldg
                        cur["road"] = cur["road"] + t_road
                    cur["count"] += 1

        sdpa_clean_kw = dict(sdpa_kw)
        sdpa_clean_kw.pop("is_causal", None)
        sdpa_clean_kw.pop("attn_mask", None)
        return _ORIG_TORCH_SDPA(query, key, value, attn_mask=eff_mask, dropout_p=dropout_p, is_causal=False, **sdpa_clean_kw)

    @staticmethod
    def _extract_rect_fgvp_pils(
        images_bchw: torch.Tensor,              # [B, 3, H, W] in [0, 1]
        cond_list: List[Dict[str, Any]],
        max_side: int = 512,
    ) -> Tuple[List[Image.Image], List[int]]:
        """Extrait en 1 seul appel `FGVP` vectorisé `[G_tot, 3, H, W]` avec upsampling homothétique exact `x2.0` (`0%` déformation)."""
        B, _, H_im, W_im = images_bchw.shape
        if len(cond_list) != B:
            raise ValueError(f"Attendu {B} conditionnements, reçu {len(cond_list)}")

        x_src = images_bchw.detach().float().clamp(0.0, 1.0)                            # [B, 3, H_im, W_im]
        owner_counts: List[int] = []
        img_chunks: List[torch.Tensor] = []
        mask_chunks: List[torch.Tensor] = []
        boxes_flat: List[Tuple[int, int, int, int]] = []

        for b in range(B):
            c_inf = cond_list[b]
            boxes_g = c_inf.get("subimg_rect_boxes_yx") or c_inf["subimg_square_boxes_yx"]
            masks_g = c_inf["subimg_focus_masks"]
            G_b = len(boxes_g)
            owner_counts.append(G_b)
            img_chunks.append(x_src[b : b + 1].expand(G_b, -1, -1, -1))                 # [G_b, 3, H_im, W_im]
            mask_chunks.extend(masks_g)
            boxes_flat.extend((int(wy0), int(wx0), int(wy1), int(wx1)) for (wy0, wx0, wy1, wx1) in boxes_g)

        all_imgs = torch.cat(img_chunks, dim=0)                                         # [G_tot, 3, H_im, W_im]
        all_masks = torch.stack(mask_chunks, dim=0).to(all_imgs.device)                 # [G_tot, 1, H_cd, W_cd]
        fgvp_all = apply_fgvp_soft_bokeh_bchw(all_imgs, all_masks)                      # [G_tot, 3, H_im, W_im]
        H_cd, W_cd = int(all_masks.size(-2)), int(all_masks.size(-1))
        homothetic_scale = min(2.0, float(max_side) / float(max(H_im, W_im, 1)))

        sub_pils: List[Image.Image] = []
        for idx_g, (wy0, wx0, wy1, wx1) in enumerate(boxes_flat):
            sy0 = min(max(0, int(round(wy0 * H_im / float(max(H_cd, 1))))), H_im - 1)
            sx0 = min(max(0, int(round(wx0 * W_im / float(max(W_cd, 1))))), W_im - 1)
            sy1 = min(H_im, max(sy0 + 2, int(round(wy1 * H_im / float(max(H_cd, 1))))))
            sx1 = min(W_im, max(sx0 + 2, int(round(wx1 * W_im / float(max(W_cd, 1))))))
            hc, wc = max(1, sy1 - sy0), max(1, sx1 - sx0)
            h_up = max(64, int(round(float(hc) * homothetic_scale)))
            w_up = max(64, int(round(float(wc) * homothetic_scale)))
            rect_up = F.interpolate(
                fgvp_bchw := fgvp_all[idx_g : idx_g + 1, :, sy0:sy1, sx0:sx1],
                size=(h_up, w_up),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)                                                           # [1, 3, h_up, w_up]
            del fgvp_bchw
            u8_rect = (rect_up[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            sub_pils.append(Image.fromarray(u8_rect))
        return sub_pils, owner_counts

    @torch.no_grad()
    def generate_bitemporal_group_diff_descriptions(
        self,
        im1_bchw: torch.Tensor,                 # [B, 3, H, W] in [0, 1]
        im2_bchw: torch.Tensor,                 # [B, 3, H, W] in [0, 1]
        cond_list: List[Dict[str, Any]],
        max_side: int = 512,
        max_new_tokens: int = 64,
        chunk_size: int = 4,
    ) -> List[List[str]]:
        """
        Passe bi-temporelle locale par groupe `(G_{g,t0}, G_{g,t1}) -> Delta_S_g` :
        1. Extrait en un seul appel vectorisé `[2*G_tot, 3, H, W]` les couples de sous-images rectangulaires
           homothétiques `FGVP` (`sharp=5px/2.5m`, `sigma=3.2`, `min=128px -> 256..512px`, `0%` distorsion).
        2. Décode directement la différence physique nette `Delta_S_g` (`T = 0`, `gamma = 0`, `chunk_size = 4` paires).
        """
        joint_pils, joint_counts = self._extract_rect_fgvp_pils(
            torch.cat([im1_bchw, im2_bchw], dim=0), cond_list + cond_list, max_side=max_side
        )
        B = len(cond_list)
        owner_counts = joint_counts[:B]
        G_tot = len(joint_pils) // 2
        pil_pairs: List[List[Image.Image]] = [
            [joint_pils[idx_g], joint_pils[G_tot + idx_g]] for idx_g in range(G_tot)
        ]
        flat_diffs = self.generate_isolated_pair_images(
            pil_pairs=pil_pairs,
            user_prompts=[self.TEACHER_GROUP_DIFF_USER_PROMPT] * G_tot,
            system_prompt=self.TEACHER_GROUP_DIFF_SYS_PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            chunk_size=chunk_size,
        )
        diff_nested: List[List[str]] = []
        cur = 0
        for g_cnt in owner_counts:
            diff_nested.append(flat_diffs[cur : cur + g_cnt])
            cur += g_cnt
        return diff_nested

    def forward(
        self,
        im1: torch.Tensor,
        im2: torch.Tensor,
        m_cd: Optional[torch.Tensor] = None,
        generate_caption: bool = False,
        prompt: Optional[str] = None,
        max_new_tokens: int = 64,
        t_seg: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
        num_beams: int = 1,
        length_penalty: float = 1.0,
    ) -> Dict[str, Any]:
        if m_cd is None:
            raise RuntimeError("[ERREUR FATALE Qwen3VLTriHeadV10Player1] `m_cd` requis en V10.")
        B = im1.size(0)
        m_dev = m_cd.to(device=im1.device, dtype=torch.float32).clamp(0.0, 1.0)
        p_road, p_bldg, p_tot = unpack_cd_road_bldg_probs(m_dev)                        # [B, 1, 256, 256] each
        m_bin = (p_tot > (1.0 - p_tot)).float()                                         # [B, 1, 256, 256] MAP P_chg > P_bg

        captions: List[str] = []
        v8_interp: Optional[List[Optional[Dict[str, Any]]]] = None
        if generate_caption:
            captions = self.generate_group_captions(
                im1=im1,
                im2=im2,
                m_cd=m_dev,
                group_size=1,
                prompt=prompt,
                max_new_tokens=max(int(max_new_tokens), 64),
                temperature=temperature,
                num_beams=num_beams,
                length_penalty=length_penalty,
                record_interp=True,
            )
            v8_interp = self._last_interp_records

        return {
            "captions": captions,
            "change_prob": p_tot,
            "change_mask": m_bin,
            "m_phys": p_tot,
            "d_sem": p_tot,
            "cd_road_prob": p_road,
            "cd_bldg_prob": p_bldg,
            "boxes": None,
            "t_seg": None,
            "cd_pred_features": p_tot,
            "f_pixel": p_tot,
            "vis_embeds": torch.zeros((B, 256, self.llm_dim), device=im1.device),
            "z_diff": torch.zeros((B, 256, self.llm_dim), device=im1.device),
            "v8_interp": v8_interp,
        }

    @staticmethod
    def _build_english_only_logits_processor(banned_mask: torch.Tensor):
        """Masque uniquement les tokens hors-ASCII (sinogrammes chinois sur Qwen3-VL). Zéro n-gram blocker, zéro ban-list."""
        from transformers import LogitsProcessor, LogitsProcessorList

        class _EnglishOnlyProcessor(LogitsProcessor):
            def __init__(self, b_mask: torch.Tensor):
                self.banned_mask = b_mask

            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                v_sz = min(scores.size(-1), self.banned_mask.size(0))
                scores[:, :v_sz] = scores[:, :v_sz].masked_fill(self.banned_mask[:v_sz].unsqueeze(0), -float("inf"))
                return scores

        return LogitsProcessorList([_EnglishOnlyProcessor(banned_mask)])

    def _get_no_change_bad_words_ids(self) -> List[List[int]]:
        return []

    @staticmethod
    def _build_forced_replay_logits_processor(forced_ids: torch.Tensor):
        """Rejoue exactement la séquence gagnante `forced_ids` `[B_eff, T_gen]` à `num_beams=1` pour extraire ses cartes d'attention."""
        from transformers import LogitsProcessor, LogitsProcessorList

        class _ForcedReplayProcessor(LogitsProcessor):
            def __init__(self, f_ids: torch.Tensor):
                self.forced_ids = f_ids                                                 # [B_eff, T_gen]
                self.step = 0

            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                t_idx = min(self.step, int(self.forced_ids.size(1)) - 1)
                self.step += 1
                scores.fill_(-float("inf"))
                rows = torch.arange(scores.size(0), device=scores.device)
                scores[rows, self.forced_ids[:, t_idx].to(scores.device)] = 0.0
                return scores

        return LogitsProcessorList([_ForcedReplayProcessor(forced_ids)])

    @torch.no_grad()
    def generate_group_captions(
        self,
        im1: torch.Tensor,
        im2: torch.Tensor,
        m_cd: torch.Tensor,
        group_size: int = 1,
        prompt: Optional[str] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        num_beams: int = 1,
        length_penalty: float = 1.0,
        forbid_no_change: Optional[bool] = None,
        record_interp: bool = False,
    ) -> List[str]:
        B = im1.size(0)
        eff_beams = int(num_beams) if (temperature <= 0.0 and int(num_beams) > 1) else 1
        max_sub_b = max(1, 12 // (max(1, int(group_size)) * eff_beams))
        if eff_beams > 1 and B > max_sub_b:
            caps_all: List[str] = []
            recs_all: List[Optional[Dict[str, Any]]] = []
            for s_b in range(0, B, max_sub_b):
                e_b = min(B, s_b + max_sub_b)
                caps_all.extend(
                    self.generate_group_captions(
                        im1=im1[s_b:e_b],
                        im2=im2[s_b:e_b],
                        m_cd=m_cd[s_b:e_b],
                        group_size=group_size,
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        num_beams=eff_beams,
                        length_penalty=length_penalty,
                        forbid_no_change=forbid_no_change,
                        record_interp=record_interp,
                    )
                )
                if record_interp and self._last_interp_records is not None:
                    recs_all.extend(self._last_interp_records)
            if record_interp:
                self._last_interp_records = recs_all
            return caps_all

        device = im1.device
        dtype = next(self.llm.parameters()).dtype
        chat_p = self._build_chat_prompt(prompt)
        model_inputs = self._build_batched_vlm_inputs([chat_p] * (B * group_size), im1, im2, group_size, device, dtype)
        prompt_len = model_inputs["input_ids"].size(1)

        non_en = self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "min_new_tokens": 2,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "logits_processor": self._build_english_only_logits_processor(non_en),
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": float(temperature), "top_p": 0.92})
        elif eff_beams > 1:
            gen_kwargs.update({
                "do_sample": False,
                "num_beams": eff_beams,
                "length_penalty": float(length_penalty),
                "early_stopping": True,
            })
        else:
            gen_kwargs.update({"do_sample": False})

        prev_rec = self._record_interp
        direct_rec = bool(record_interp and eff_beams == 1)
        if direct_rec:
            self._record_interp = True
            self._interp_steps = []
            self._interp_cur_step = None
            self._last_interp_records = None
            self._last_m_tilde = None
        else:
            self._record_interp = False

        try:
            with self._adaln_context(m_cd=m_cd, input_ids=model_inputs["input_ids"], group_size=group_size, enabled=True):
                output_ids = self.llm.generate(**model_inputs, **gen_kwargs)
        finally:
            self._record_interp = prev_rec
            self._interp_cur_step = None

        gen_ids = output_ids[:, prompt_len:] if output_ids.size(1) > prompt_len else output_ids
        if record_interp and eff_beams > 1 and gen_ids.size(1) > 0:
            t_gen = int(gen_ids.size(1))
            replay_kw: Dict[str, Any] = {
                "max_new_tokens": t_gen,
                "min_new_tokens": t_gen,
                "do_sample": False,
                "num_beams": 1,
                "use_cache": True,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "logits_processor": self._build_forced_replay_logits_processor(gen_ids),
            }
            self._record_interp = True
            self._interp_steps = []
            self._interp_cur_step = None
            self._last_interp_records = None
            self._last_m_tilde = None
            try:
                with self._adaln_context(m_cd=m_cd, input_ids=model_inputs["input_ids"], group_size=group_size, enabled=True):
                    _ = self.llm.generate(**model_inputs, **replay_kw)
            finally:
                self._record_interp = prev_rec
                self._interp_cur_step = None

        if record_interp:
            self._last_interp_records = self._package_interp_records(gen_ids=gen_ids, group_size=group_size)
        raw_caps = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [self.clean_generated_caption(c) for c in raw_caps]

    def _package_interp_records(self, gen_ids: torch.Tensor, group_size: int) -> List[Optional[Dict[str, Any]]]:
        """Assemble les cartes d'attention globales Tri-Head (`I1`, `I2`, `Focus`, `Context`) sans découpage par mot."""
        B_eff, T_gen = gen_ids.shape
        if not self._interp_steps or self._last_m_tilde is None:
            return [
                {"arch_mode": "v10_trihead_lccc_3cls", "routed_no_change": True}
                for _ in range(B_eff)
            ]

        n_steps = min(T_gen, len(self._interp_steps))
        N_p = int(self._interp_steps[0]["i1"].size(-1))
        g = int(math.isqrt(N_p))
        if g * g != N_p:
            return [None] * B_eff

        st_i1 = torch.stack([self._interp_steps[t]["i1"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g)
        st_i2 = torch.stack([self._interp_steps[t]["i2"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g)
        st_foc = torch.stack([self._interp_steps[t]["foc"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g)
        st_ctx = torch.stack([self._interp_steps[t]["ctx"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g)
        has_br = ("bldg" in self._interp_steps[0]) and ("road" in self._interp_steps[0])
        st_bldg = torch.stack([self._interp_steps[t]["bldg"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g) if has_br else st_foc
        st_road = torch.stack([self._interp_steps[t]["road"] for t in range(n_steps)], dim=1).view(B_eff, n_steps, g, g) if has_br else st_foc

        g_st = self.get_gamma_stats()
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        for attr in ("eos_token_id", "pad_token_id"):
            val = getattr(self.tokenizer, attr, None)
            if isinstance(val, int):
                special_ids.add(val)
            elif isinstance(val, (list, tuple)):
                special_ids.update(int(x) for x in val)

        gen_cpu = gen_ids.detach().cpu().tolist()
        records: List[Optional[Dict[str, Any]]] = []

        for r_i in range(B_eff):
            b_u = r_i // max(1, int(group_size))
            tok_seq = gen_cpu[r_i][:n_steps]
            valid_len = 0
            for tid in tok_seq:
                if int(tid) in special_ids:
                    break
                valid_len += 1
            eff_len = max(1, valid_len)

            def _desink_mean(seq_t: torch.Tensor) -> torch.Tensor:
                if eff_len >= 3:
                    fl = torch.quantile(seq_t[:eff_len], 0.20, dim=0)
                    return (seq_t[:eff_len] - fl.unsqueeze(0)).clamp(min=0.0).mean(dim=0)
                return seq_t[:eff_len].mean(dim=0)

            mean_i1 = _desink_mean(st_i1[r_i])
            mean_i2 = _desink_mean(st_i2[r_i])
            mean_foc = _desink_mean(st_foc[r_i])
            mean_ctx = _desink_mean(st_ctx[r_i])
            mean_bldg = _desink_mean(st_bldg[r_i])
            mean_road = _desink_mean(st_road[r_i])

            raw_m1 = float(st_i1[r_i, :eff_len].mean(dim=0).sum().item())
            raw_m2 = float(st_i2[r_i, :eff_len].mean(dim=0).sum().item())
            vis_tot = raw_m1 + raw_m2
            clean_tot = float(mean_i1.sum().item() + mean_i2.sum().item())
            i2_ratio = (float(mean_i2.sum().item()) / clean_tot) if clean_tot > 1e-8 else (
                (raw_m2 / vis_tot) if vis_tot > 1e-8 else 0.5
            )

            rec_d: Dict[str, Any] = {
                "arch_mode": "v10_trihead_lccc_3cls",
                "routed_no_change": False,
                "p_tilde": self._last_m_tilde[b_u].view(g, g),
                "attn_i1": mean_i1,
                "attn_i2": mean_i2,
                "attn_focus": mean_foc,
                "attn_ctx": mean_ctx,
                "attn_bldg": mean_bldg,
                "attn_road": mean_road,
                "vis_share_mean": vis_tot,
                "i2_share_of_vis": i2_ratio,
                "gamma_focus_mean": g_st["gamma_focus_mean"],
                "gamma_bldg_mean": g_st["gamma_bldg_mean"],
                "gamma_road_mean": g_st["gamma_road_mean"],
                "gamma_ctx_mean": g_st["gamma_ctx_mean"],
                "words": [],
            }
            records.append(rec_d)
        return records

    def get_gamma_stats(self) -> Dict[str, float]:
        g_det = self.attn_head_gamma.detach().float()                                   # [L, H_q]
        return {
            "gamma_bldg_mean": float(g_det[:, 0::4].mean().item()),
            "gamma_road_mean": float(g_det[:, 2::4].mean().item()),
            "gamma_focus_mean": float(g_det[:, 0::2].mean().item()),
            "gamma_ctx_mean": float(g_det[:, 1::2].mean().item()),
        }

    @classmethod
    def _finalize_clean_sentence(cls, text: str, empty_fallback: str) -> str:
        """
        Normalisation syntaxique minimale légitime (`LEVIR-MCI`, `0` filtre lexical) :
        - Retire `<think>...</think>`, balises Markdown (`**`, `*`, `_`, `` ` ``, `#`, `~`, puces) et guillemets parasites.
        - Dé-hyphénise les mots composés (`-`, `–`, `—` -> espace), normalise espaces/ponctuation, minuscules et `' .'`.
        """
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        cleaned = re.sub(r"[*_`#~\"“”]+", "", cleaned)
        cleaned = re.sub(r"^\s*[-•]+\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
        cleaned = re.sub(r"[-–—]+", " ", cleaned)
        cleaned = re.sub(r"\.{2,}", ".", cleaned)
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().strip("'‘’").strip().lower()
        cleaned = cleaned.rstrip(".!?;:, ")
        return (cleaned + " .") if cleaned else empty_fallback

    @classmethod
    def clean_generated_caption(cls, text: str) -> str:
        return cls._finalize_clean_sentence(text, empty_fallback="there is no change .")

    @classmethod
    def clean_group_diff_description(cls, text: str) -> str:
        return cls._finalize_clean_sentence(text, empty_fallback="a surface change occurred .")

    def _render_chat_template(self, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
        """Formate le chat multimodal sans kwarg non-standard dans `ProcessorMixin.apply_chat_template` (`0` spam warning)."""
        txt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
        if add_generation_prompt and txt.endswith("<think>\n"):
            txt = txt[: -len("<think>\n")] + "<think>\n\n</think>\n\n"
        return txt

    @torch.no_grad()
    def generate_isolated_pair_images(
        self,
        pil_pairs: List[List[Image.Image]],     # len = N_g, chaque entrée `[pil_t0_g, pil_t1_g]`
        user_prompts: List[str],
        system_prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        chunk_size: int = 4,
    ) -> List[str]:
        """Passe Teacher bi-temporelle sur couples de sous-images `FGVP` (`gamma = 0`, `T = 0`, left-padding multi-aspect)."""
        N_p = len(pil_pairs)
        if len(user_prompts) != N_p:
            raise ValueError(f"Attendu {N_p} prompts bi-temporels de groupe, reçu {len(user_prompts)}")
        if N_p == 0:
            return []
        if N_p > chunk_size:
            out_all: List[str] = []
            for s in range(0, N_p, chunk_size):
                e = min(N_p, s + chunk_size)
                out_all.extend(
                    self.generate_isolated_pair_images(
                        pil_pairs=pil_pairs[s:e],
                        user_prompts=user_prompts[s:e],
                        system_prompt=system_prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        chunk_size=chunk_size,
                    )
                )
            return out_all

        device = next(self.llm.parameters()).device
        dtype = next(self.llm.parameters()).dtype

        chat_texts: List[str] = []
        for u_txt in user_prompts:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": u_txt}]},
            ]
            chat_texts.append(self._render_chat_template(messages, add_generation_prompt=True))

        ip = getattr(self.processor, "image_processor", None)
        if ip is not None:
            ip._v8_override_bf = None

        prev_pad_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "left"
        try:
            raw_inputs = self.processor(text=chat_texts, images=pil_pairs, padding=True, return_tensors="pt")
            model_inputs: Dict[str, Any] = {}
            for k, v in raw_inputs.items():
                if k == "pixel_values":
                    model_inputs[k] = v.to(device=device, dtype=dtype)
                elif isinstance(v, torch.Tensor):
                    model_inputs[k] = v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                else:
                    model_inputs[k] = v

            non_en = self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
            prompt_len = model_inputs["input_ids"].size(1)
            gen_kw: Dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "min_new_tokens": 2,
                "use_cache": True,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "logits_processor": self._build_english_only_logits_processor(non_en),
            }
            if temperature > 0.0:
                gen_kw.update({"do_sample": True, "temperature": float(temperature), "top_p": 0.90})
            else:
                gen_kw.update({"do_sample": False})

            with self.disable_adaln_and_lora():
                out_ids = self.llm.generate(**model_inputs, **gen_kw)
        finally:
            self.tokenizer.padding_side = prev_pad_side

        gen_ids = out_ids[:, prompt_len:] if out_ids.size(1) > prompt_len else out_ids
        decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [self.clean_group_diff_description(t) for t in decoded]

    @torch.no_grad()
    def generate_teacher_bitemporal_candidates(
        self,
        im1: torch.Tensor,                      # [B, 3, H, W]
        im2: torch.Tensor,                      # [B, 3, H, W]
        synthesis_prompts: List[str],
        system_prompt: str,
        m_cd: Optional[torch.Tensor] = None,
        num_candidates: int = 1,
        sample_temp: float = 0.0,
        max_new_tokens: int = 64,
        chunk_b: int = 4,
        **unused_kwargs,
    ) -> List[List[str]]:
        """Passe Teacher Merge bi-temporelle `(I1, I2, Proto-Plan) -> C*` (`chunk_b = 4` pour compatibilité VRAM 8B 24Go)."""
        B = im1.size(0)
        if len(synthesis_prompts) != B:
            raise ValueError(f"Attendu {B} prompts de synthèse, reçu {len(synthesis_prompts)}")
        if B == 0:
            return []
        if m_cd is None and B > chunk_b:
            out_chunks: List[List[str]] = []
            for s in range(0, B, chunk_b):
                e = min(B, s + chunk_b)
                out_chunks.extend(
                    self.generate_teacher_bitemporal_candidates(
                        im1=im1[s:e],
                        im2=im2[s:e],
                        synthesis_prompts=synthesis_prompts[s:e],
                        system_prompt=system_prompt,
                        m_cd=None,
                        num_candidates=num_candidates,
                        sample_temp=sample_temp,
                        max_new_tokens=max_new_tokens,
                        chunk_b=chunk_b,
                    )
                )
            return out_chunks
        device = im1.device
        dtype = next(self.llm.parameters()).dtype

        chat_texts_b: List[str] = []
        for s_txt in synthesis_prompts:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": s_txt}]},
            ]
            chat_texts_b.append(self._render_chat_template(messages, add_generation_prompt=True))

        non_en = self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
        results: List[List[str]] = [[] for _ in range(B)]

        inp_greedy = self._build_batched_vlm_inputs(chat_texts_b, im1, im2, 1, device, dtype)
        p_len_g = inp_greedy["input_ids"].size(1)
        kw_g: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "min_new_tokens": 2,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "logits_processor": self._build_english_only_logits_processor(non_en),
        }
        with self._teacher_split_head_context(m_cd=m_cd, input_ids=inp_greedy["input_ids"], group_size=1):
            out_g = self.llm.generate(**inp_greedy, **kw_g)
        gen_g = out_g[:, p_len_g:] if out_g.size(1) > p_len_g else out_g
        for b, cap in enumerate(self.tokenizer.batch_decode(gen_g, skip_special_tokens=True)):
            results[b].append(self.clean_generated_caption(cap))

        g_rem = max(0, int(num_candidates) - 1)
        if g_rem > 0 and sample_temp > 0.0:
            rep_texts = [chat_texts_b[b] for b in range(B) for _ in range(g_rem)]
            inp_s = self._build_batched_vlm_inputs(rep_texts, im1, im2, g_rem, device, dtype)
            p_len_s = inp_s["input_ids"].size(1)
            kw_s = dict(kw_g)
            kw_s.update({
                "do_sample": True,
                "temperature": float(sample_temp),
                "top_p": 0.90,
            })
            with self._teacher_split_head_context(m_cd=m_cd, input_ids=inp_s["input_ids"], group_size=g_rem):
                out_s = self.llm.generate(**inp_s, **kw_s)
            gen_s = out_s[:, p_len_s:] if out_s.size(1) > p_len_s else out_s
            for idx_bg, cap in enumerate(self.tokenizer.batch_decode(gen_s, skip_special_tokens=True)):
                results[idx_bg // g_rem].append(self.clean_generated_caption(cap))

        return results

    @torch.no_grad()
    def generate_teacher_text_only_candidates(
        self,
        synthesis_prompts: List[str],
        system_prompt: str,
        num_candidates: int = 2,
        sample_temp: float = 0.60,
        max_new_tokens: int = 64,
        **unused_kwargs,
    ) -> List[List[str]]:
        """Branche `TXT` du Merge Teacher (`images=None`, `0` ban-list, `0` n-gram blocker)."""
        B = len(synthesis_prompts)
        if B == 0 or num_candidates <= 0:
            return [[] for _ in range(B)]
        device = next(self.llm.parameters()).device

        chat_texts_b: List[str] = []
        for s_txt in synthesis_prompts:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": s_txt}]},
            ]
            chat_texts_b.append(self._render_chat_template(messages, add_generation_prompt=True))

        non_en = self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
        results: List[List[str]] = [[] for _ in range(B)]

        prev_pad_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "left"
        try:
            raw_g = self.tokenizer(chat_texts_b, padding=True, return_tensors="pt")
            inp_g = {k: v.to(device) for k, v in raw_g.items() if isinstance(v, torch.Tensor)}
            p_len_g = inp_g["input_ids"].size(1)
            kw_g: Dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "min_new_tokens": 2,
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "logits_processor": self._build_english_only_logits_processor(non_en),
            }
            with self.disable_adaln_and_lora():
                out_g = self.llm.generate(**inp_g, **kw_g)
            gen_g = out_g[:, p_len_g:] if out_g.size(1) > p_len_g else out_g
            for b, cap in enumerate(self.tokenizer.batch_decode(gen_g, skip_special_tokens=True)):
                results[b].append(self.clean_generated_caption(cap))

            g_rem = max(0, int(num_candidates) - 1)
            if g_rem > 0 and sample_temp > 0.0:
                rep_texts = [chat_texts_b[b] for b in range(B) for _ in range(g_rem)]
                raw_s = self.tokenizer(rep_texts, padding=True, return_tensors="pt")
                inp_s = {k: v.to(device) for k, v in raw_s.items() if isinstance(v, torch.Tensor)}
                p_len_s = inp_s["input_ids"].size(1)
                kw_s = dict(kw_g)
                kw_s.update({
                    "do_sample": True,
                    "temperature": float(sample_temp),
                    "top_p": 0.90,
                })
                with self.disable_adaln_and_lora():
                    out_s = self.llm.generate(**inp_s, **kw_s)
                gen_s = out_s[:, p_len_s:] if out_s.size(1) > p_len_s else out_s
                for idx_bg, cap in enumerate(self.tokenizer.batch_decode(gen_s, skip_special_tokens=True)):
                    results[idx_bg // g_rem].append(self.clean_generated_caption(cap))
        finally:
            self.tokenizer.padding_side = prev_pad_side

        return results

    def _extract_assistant_token_spans(self, input_ids: torch.Tensor) -> List[Tuple[int, int]]:
        """Localise le span `(start, end)` de la réponse assistant finale `<|im_start|>assistant\\n ... <|im_end|>`."""
        L_tot = int(input_ids.size(1))
        im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        spans: List[Tuple[int, int]] = []
        for row in input_ids.detach().cpu().tolist():
            last_s = -1
            for pos in range(L_tot - 1, -1, -1):
                if row[pos] == im_start_id:
                    last_s = pos
                    break
            if last_s < 0:
                raise RuntimeError("[Qwen3VLTriHeadV10Player1] `<|im_start|>` introuvable.")
            cap_s = last_s + 3
            for off in range(1, 6):
                if last_s + off < L_tot and row[last_s + off] in self._newline_token_id_set:
                    cap_s = last_s + off + 1
                    break
            cap_e = L_tot
            for pos in range(cap_s, L_tot):
                if row[pos] == im_end_id:
                    cap_e = pos
                    break
            spans.append((cap_s, min(L_tot, cap_e + 1)))
        return spans

    @torch.no_grad()
    def score_candidates_causal_pmi(
        self,
        im1: torch.Tensor,                      # [B, 3, H, W] in [0, 1]
        im2: torch.Tensor,                      # [B, 3, H, W] in [0, 1]
        m_cd: Optional[torch.Tensor],           # [B, 2, H_cd, W_cd] `(P_road, P_bldg)`
        candidates_nested: List[List[str]],     # B x K
        chunk_b: int = 2,
    ) -> Dict[str, torch.Tensor]:
        """
        Critique Causale Équilibrée (`PMI_bal`) sur images 100 % naturelles `(I_1, I_2)` (zéro collage pixelique OOD) :
          Delta_L(C_k) = sum_{t=1}^{T_k} [log P_TriHead(y_{k,t} | y_{k,<t}, I_1, I_2, M_3cls) - log P_Base(y_{k,t} | y_{k,<t}, I_1, I_1)]
          PMI_bal(C_k) = Delta_L(C_k) / sqrt(T_k)
        """
        B = im1.size(0)
        if len(candidates_nested) != B or B == 0:
            raise ValueError(f"Désalignement PMI causal B={B} vs len(candidates_nested)={len(candidates_nested)}")
        K = len(candidates_nested[0])
        if K == 0:
            raise ValueError("`candidates_nested` doit contenir K >= 1 candidat par image.")
        device = im1.device
        if self.llm is None:
            zeros = torch.zeros((B, K), device=device, dtype=torch.float32)
            return {"pmi_bal": zeros, "pmi_cf": zeros, "ll_focus": zeros, "ll_null": zeros}

        if not self._newline_token_id_set and self.tokenizer is not None and hasattr(self.tokenizer, "get_vocab"):
            self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
        dtype = next(self.llm.parameters()).dtype
        autocast_en = (device.type == "cuda") and torch.cuda.is_bf16_supported()
        u_txt = self.TEACHER_PMI_USER_PROMPT

        pmi_bal_all = torch.zeros((B, K), device=device, dtype=torch.float32)           # [B, K]
        ll_foc_all = torch.zeros((B, K), device=device, dtype=torch.float32)            # [B, K]
        ll_null_all = torch.zeros((B, K), device=device, dtype=torch.float32)           # [B, K]

        def _eval_pair_chunk(
            c_im1: torch.Tensor,                # [b_c, 3, H, W]
            c_im2: torch.Tensor,                # [b_c, 3, H, W]
            c_texts: List[str],                 # len = b_c * K
            c_mcd: Optional[torch.Tensor],      # [b_c, 2, H_cd, W_cd] or None
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b_c = c_im1.size(0)
            proc_in = self._build_batched_vlm_inputs(c_texts, c_im1, c_im2, K, device, dtype, pad_to_multiple=16)
            in_ids = proc_in["input_ids"]                                               # [b_c * K, L_tot]
            L_tot = int(in_ids.size(1))
            spans = self._extract_assistant_token_spans(in_ids)
            min_s = min(s for s, _ in spans)
            llm_kw: Dict[str, Any] = {"use_cache": False}
            if self._supports_logits_to_keep:
                llm_kw["logits_to_keep"] = max(1, L_tot - (min_s - 1))

            if c_mcd is not None:
                with self._teacher_split_head_context(m_cd=c_mcd, input_ids=in_ids, group_size=K):
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_en):
                        out_m = self.llm(**proc_in, **llm_kw)
            else:
                with self._adaln_context(m_cd=None, input_ids=in_ids, group_size=K, enabled=False):
                    with self.disable_adaln_and_lora():
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_en):
                            out_m = self.llm(**proc_in, **llm_kw)
            logits = out_m.logits                                                       # [b_c * K, L_keep, V]
            off_l = L_tot - int(logits.size(1))

            sum_lls: List[torch.Tensor] = []
            mean_lls: List[torch.Tensor] = []
            tok_lens: List[float] = []
            for idx_r, (s, e) in enumerate(spans):
                if e <= s or s < 1:
                    raise RuntimeError(f"[PMI_bal V10] Span assistant vide {(s, e)} sur candidat {idx_r}")
                t_len = float(e - s)
                step_lg = logits[idx_r, s - 1 - off_l : e - 1 - off_l, :].float()       # [T_r, V]
                tgt = in_ids[idx_r, s:e]                                                # [T_r]
                mean_ll = -F.cross_entropy(step_lg, tgt, reduction="mean")
                mean_lls.append(mean_ll)
                sum_lls.append(mean_ll * t_len)
                tok_lens.append(t_len)
            del out_m, logits
            t_lens_t = torch.tensor(tok_lens, device=device, dtype=torch.float32).view(b_c, K)
            return (
                torch.stack(sum_lls, dim=0).view(b_c, K),                               # [b_c, K]
                torch.stack(mean_lls, dim=0).view(b_c, K),                              # [b_c, K]
                t_lens_t,                                                               # [b_c, K]
            )

        step_b = max(1, int(chunk_b))
        for s_b in range(0, B, step_b):
            e_b = min(B, s_b + step_b)
            texts_chunk: List[str] = []
            for b_i in range(s_b, e_b):
                if len(candidates_nested[b_i]) != K:
                    raise ValueError(f"Candidats irréguliers à l'indice {b_i}: {len(candidates_nested[b_i])} != {K}")
                for cap in candidates_nested[b_i]:
                    messages = [
                        {"role": "system", "content": [{"type": "text", "text": self.TEACHER_SYSTEM_PROMPT_EN}]},
                        {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": u_txt}]},
                        {"role": "assistant", "content": [{"type": "text", "text": cap.strip()}]},
                    ]
                    texts_chunk.append(self._render_chat_template(messages, add_generation_prompt=False))

            im1_c = im1[s_b:e_b]                                                        # [b_c, 3, H, W]
            im2_c = im2[s_b:e_b]                                                        # [b_c, 3, H, W]
            mcd_c = m_cd[s_b:e_b] if m_cd is not None else None
            sum_foc, mean_foc, t_lens = _eval_pair_chunk(im1_c, im2_c, texts_chunk, c_mcd=mcd_c)
            sum_nul, mean_nul, _ = _eval_pair_chunk(im1_c, im1_c, texts_chunk, c_mcd=None)
            ll_foc_all[s_b:e_b] = mean_foc
            ll_null_all[s_b:e_b] = mean_nul
            pmi_bal_all[s_b:e_b] = (sum_foc - sum_nul) / t_lens.clamp(min=4.0).sqrt()

        return {"pmi_bal": pmi_bal_all, "pmi_cf": pmi_bal_all, "ll_focus": ll_foc_all, "ll_null": ll_null_all}

    def compute_sft_loss(
        self,
        im1: torch.Tensor,                      # [B, 3, H, W]
        im2: torch.Tensor,                      # [B, 3, H, W]
        m_cd: torch.Tensor,                     # [B, 2, 256, 256] `(P_road, P_bldg)`
        target_captions: List[str],             # len = B
        prompt: Optional[str] = None,
        label_smoothing: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Cross-Entropy autorégressive SFT (avec `label_smoothing` optionnel au train ; `token_nll` et `ppl` restent exacts)."""
        B = im1.size(0)
        if len(target_captions) != B:
            raise ValueError(f"Désalignement batch SFT B={B} vs target_captions={len(target_captions)}")

        device = im1.device
        if not self._newline_token_id_set and self.tokenizer is not None and hasattr(self.tokenizer, "get_vocab"):
            self._build_vocab_masks(int(self.llm.get_input_embeddings().weight.shape[0]), device)
        dtype = next(self.llm.parameters()).dtype

        texts: List[str] = []
        for cap in target_captions:
            u_txt = self.sample_student_user_prompt(prompt)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_PROMPT_EN}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": u_txt}]},
                {"role": "assistant", "content": [{"type": "text", "text": cap.strip()}]},
            ]
            texts.append(self._render_chat_template(messages, add_generation_prompt=False))

        proc_inputs = self._build_batched_vlm_inputs(texts, im1, im2, 1, device, dtype, pad_to_multiple=32)
        input_ids = proc_inputs["input_ids"]                                            # [B, L_tot]
        L_tot = input_ids.size(1)
        spans = self._extract_assistant_token_spans(input_ids)
        min_s = min(s for s, _ in spans)
        llm_kw: Dict[str, Any] = {"use_cache": False}
        if self._supports_logits_to_keep:
            llm_kw["logits_to_keep"] = max(1, L_tot - (min_s - 1))

        with self._adaln_context(m_cd=m_cd, input_ids=input_ids, group_size=1, enabled=True):
            pol_out = self.llm(**proc_inputs, **llm_kw)
        pol_logits = pol_out.logits                                                     # [B, L_keep, V]
        off_p = L_tot - int(pol_logits.size(1))

        eps_ls = float(np.clip(label_smoothing, 0.0, 0.30))
        sample_losses: List[torch.Tensor] = []
        sample_raw_nlls: List[torch.Tensor] = []
        for i, (s, e) in enumerate(spans):
            if e <= s or s < 1:
                raise RuntimeError(f"Span SFT vide {(s, e)} sur l'exemple {i}")
            step_logits = pol_logits[i, s - 1 - off_p : e - 1 - off_p, :].float()       # [T_i, V]
            tgt_ids = input_ids[i, s:e]                                                 # [T_i]
            raw_nll_i = F.cross_entropy(step_logits, tgt_ids, reduction="mean")
            loss_i = (
                F.cross_entropy(step_logits, tgt_ids, reduction="mean", label_smoothing=eps_ls)
                if eps_ls > 0.0
                else raw_nll_i
            )
            sample_losses.append(loss_i)
            sample_raw_nlls.append(raw_nll_i.detach())

        del pol_out, pol_logits
        loss_ce = torch.stack(sample_losses).mean()
        det_nll = torch.stack(sample_raw_nlls).mean()
        return {"loss": loss_ce, "token_nll": det_nll, "ppl": torch.exp(det_nll.clamp(max=15.0))}

    def save_p1_state_dict(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "arch": "v10_trihead_lccc_ctx_distill",
            "vlm_img_size": self.vlm_img_size,
            "attn_head_gamma": self.attn_head_gamma.detach().cpu(),
            "lora_config": {
                "r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "target_modules": list(self.LORA_TARGET_MODULES),
            },
        }
        if self.finetune_llm and self.llm is not None:
            state["lora_dict"] = {k: v.detach().cpu() for k, v in self.llm.named_parameters() if v.requires_grad}
        return state

    def load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"[ERREUR FATALE V10] Checkpoint P1 introuvable : '{checkpoint_path}'")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if "attn_head_gamma" not in ckpt:
            raise KeyError(f"[ERREUR FATALE V10] Clé 'attn_head_gamma' absente de '{checkpoint_path}'")
        saved_gamma = ckpt["attn_head_gamma"]
        if tuple(saved_gamma.shape) != tuple(self.attn_head_gamma.shape):
            raise ValueError(
                f"[ERREUR FATALE V10] Forme `attn_head_gamma` {tuple(saved_gamma.shape)} != {tuple(self.attn_head_gamma.shape)}"
            )
        self.attn_head_gamma.data.copy_(saved_gamma.to(self.attn_head_gamma.device))
        if self.llm is not None:
            if "lora_dict" not in ckpt or not ckpt["lora_dict"]:
                raise KeyError(f"[ERREUR FATALE V10] Clé 'lora_dict' absente ou vide dans '{checkpoint_path}'")
            _, unexpected = self.llm.load_state_dict(ckpt["lora_dict"], strict=False)
            if len(unexpected) > 0:
                raise RuntimeError(f"[ERREUR FATALE V10] Clés LoRA inattendues dans '{checkpoint_path}': {unexpected[:5]}")
        g_st = self.get_gamma_stats()
        print(
            f"[Qwen3VLTriHeadV10Player1] Checkpoint V10 chargé depuis '{checkpoint_path}' "
            f"(gamma bldg={g_st['gamma_bldg_mean']:.2f}, road={g_st['gamma_road_mean']:.2f}, ctx={g_st['gamma_ctx_mean']:.2f})."
        )

Qwen3VLTriHeadV10Player1 = Qwen3VLTriHeadModel
