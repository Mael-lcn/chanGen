import re
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import torch.nn.functional as F


def _tensor_rgb_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convertit un tenseur image `[3, H, W]` dans `[0, 1]` en tableau RGB uint8 `[H, W, 3]`."""
    t = img.detach().cpu().float().clamp(0.0, 1.0)                                 # [3, H, W]
    if t.dim() == 2:
        t = t.unsqueeze(0).repeat(3, 1, 1)                                         # [3, H, W]
    elif t.size(0) == 1:
        t = t.repeat(3, 1, 1)                                                      # [3, H, W]
    return (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)           # [H, W, 3]


def _resize_rgb_np(rgb_u8: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Redimensionne un tableau RGB uint8 `[H, W, 3]` vers `(target_h, target_w)` en bicubique."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    if rgb_u8.shape[0] == th and rgb_u8.shape[1] == tw:
        return rgb_u8.copy()
    return np.array(Image.fromarray(rgb_u8).resize((tw, th), resample=Image.BICUBIC), dtype=np.uint8)


def _upsample_grid_to_hw(grid_2d: torch.Tensor, target_hw: Tuple[int, int]) -> np.ndarray:
    """Interpole bicubiquement une carte `[g, g]` ou `[H, W]` vers `target_hw` en numpy float32."""
    if isinstance(grid_2d, np.ndarray):
        t = torch.from_numpy(grid_2d).float().squeeze()
    else:
        t = grid_2d.detach().cpu().float().squeeze()                               # [g, g]
    if t.dim() != 2:
        raise ValueError(f"Attendu carte 2D, reçu {tuple(t.shape)}")
    if tuple(t.shape) != tuple(target_hw):
        t = F.interpolate(
            t.unsqueeze(0).unsqueeze(0), size=target_hw, mode="bicubic", align_corners=False
        ).squeeze(0).squeeze(0).clamp(min=0.0)                                     # [H, W]
    return t.numpy().astype(np.float32)


def _binary_contour(mask_bin: np.ndarray, thickness: int = 2) -> np.ndarray:
    m = mask_bin.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    struct = ndimage.generate_binary_structure(2, 1)
    eroded = ndimage.binary_erosion(m, structure=struct, iterations=max(1, thickness), border_value=0)
    return np.logical_and(m, ~eroded)


def _stamp_hud_badge(tile_rgb: np.ndarray, badge_text: str, text_color: Tuple[int, int, int] = (240, 248, 255)) -> np.ndarray:
    """Incruste un bandeau semi-opaque en bas de la vignette."""
    H, W, _ = tile_rgb.shape
    out = tile_rgb.copy()
    bar_h = 20
    out[H - bar_h : H, :, :] = (out[H - bar_h : H, :, :].astype(np.float32) * 0.24).round().astype(np.uint8)
    pil_im = Image.fromarray(out)
    dr = ImageDraw.Draw(pil_im)
    dr.line([(0, H - bar_h), (W, H - bar_h)], fill=(70, 80, 100), width=1)
    dr.text((6, H - bar_h + 4), badge_text, fill=text_color)
    return np.array(pil_im)


def _wrap_caption_lines(text: str, max_chars: int = 175, max_lines: int = 3) -> List[str]:
    lead = text[: len(text) - len(text.lstrip(" "))]
    cont_lead = (lead + "  ") if lead else ""
    words = text.strip().split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = lead + words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = cont_lead + w
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, max_chars - 4)].rstrip() + " ..."
    return lines


def _is_no_change_caption_text(text: str) -> bool:
    low = re.sub(r"\s+", " ", (text or "").strip().lower())
    return any(
        pat in low
        for pat in (
            "no change",
            "nothing has changed",
            "nothing changed",
            "remained unchanged",
            "remains unchanged",
            "scene is unchanged",
            "area is unchanged",
        )
    )


def _render_cd_vs_gt_light_overlay(
    base_rgb: np.ndarray,   # [H, W, 3] uint8
    cd_bin: np.ndarray,     # [H, W] bool
    gt_bin: np.ndarray,     # [H, W] bool
) -> np.ndarray:
    """Superposition claire haute lisibilité sur fond `I2` adouci : Vert=TP, Rouge=FP, Cyan=FN."""
    H = int(base_rgb.shape[0])
    rgb_f = base_rgb.astype(np.float32)                                            # [H, W, 3]
    luma = (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2])[..., None]
    canvas = 0.52 * rgb_f + 0.24 * luma + 46.0                                     # [H, W, 3]

    tp = np.logical_and(cd_bin, gt_bin)
    fp = np.logical_and(cd_bin, ~gt_bin)
    fn = np.logical_and(~cd_bin, gt_bin)
    thick = max(1, H // 220)

    if tp.any():
        canvas[tp] = 0.26 * canvas[tp] + 0.74 * np.array([22.0, 198.0, 90.0], dtype=np.float32)
        canvas[_binary_contour(tp, thickness=thick)] = np.array([6.0, 95.0, 70.0], dtype=np.float32)
    if fp.any():
        canvas[fp] = 0.24 * canvas[fp] + 0.76 * np.array([239.0, 43.0, 45.0], dtype=np.float32)
        canvas[_binary_contour(fp, thickness=thick)] = np.array([127.0, 29.0, 29.0], dtype=np.float32)
    if fn.any():
        canvas[fn] = 0.22 * canvas[fn] + 0.78 * np.array([0.0, 172.0, 237.0], dtype=np.float32)
        canvas[_binary_contour(fn, thickness=thick)] = np.array([12.0, 74.0, 110.0], dtype=np.float32)

    return np.clip(canvas, 0.0, 255.0).round().astype(np.uint8)                     # [H, W, 3]


def _render_light_spotlight_map(
    base_rgb: np.ndarray,                       # [H, W, 3] uint8
    heat_norm: np.ndarray,                      # [H, W] float32 in [0, 1]
    floor_thresh: float = 0.24,
    cd_contour_bin: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Spotlight global VLM lisible sur template blanc (contexte satellite préservé + contour CD cyan)."""
    H = int(base_rgb.shape[0])
    h = np.clip(heat_norm.astype(np.float32), 0.0, 1.0)                            # [H, W]
    h_smooth = ndimage.gaussian_filter(h, sigma=3.0)
    if float(h_smooth.max()) > 1e-6:
        h_smooth = np.clip(h_smooth / float(h_smooth.max()), 0.0, 1.0)

    rgb_f = base_rgb.astype(np.float32)                                            # [H, W, 3]
    luma = (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2])[..., None]
    soft_bg = 0.38 * rgb_f + 0.18 * luma + 14.0                                    # [H, W, 3]

    act = np.clip((h_smooth - floor_thresh) / max(1.0 - floor_thresh, 1e-4), 0.0, 1.0)
    lit_w = np.power(act, 0.65)[..., None]
    warm_r = np.full_like(act, 255.0)
    warm_g = np.clip(228.0 - 185.0 * np.power(act, 1.15), 35.0, 232.0)
    warm_b = np.clip(50.0 * (1.0 - act), 8.0, 55.0)
    glow_rgb = np.stack([warm_r, warm_g, warm_b], axis=-1)                         # [H, W, 3]

    scene_lit = (1.0 - lit_w) * soft_bg + lit_w * rgb_f
    glow_alpha = (0.58 * np.power(act, 0.85))[..., None]
    out = np.clip((1.0 - glow_alpha) * scene_lit + glow_alpha * glow_rgb, 0.0, 255.0).round().astype(np.uint8)

    if cd_contour_bin is not None and cd_contour_bin.any():
        thick = max(1, H // 200)
        outer_c = _binary_contour(cd_contour_bin, thickness=thick + 1)
        inner_c = _binary_contour(cd_contour_bin, thickness=thick)
        out[outer_c] = np.array([15, 23, 42], dtype=np.uint8)
        out[inner_c] = np.array([0, 228, 255], dtype=np.uint8)
    return out                                                                      # [H, W, 3]


def create_v10_white_eval_strip(
    im1: torch.Tensor,                      # [3, H, W] in [0, 1]
    im2: torch.Tensor,                      # [3, H, W] in [0, 1]
    mask_cd_prob: torch.Tensor,             # [1, H, W] or [H, W] in [0, 1]
    mask_gt: torch.Tensor,                  # [1, H, W] or [H, W] in {0, 1}
    interp_record: Optional[Dict[str, Any]],
    pred_caption: str = "",
    gt_caption: str = "",
    sample_id: str = "",
    iou_cd: float = 0.0,
) -> np.ndarray:
    """
    Planche d'évaluation V10 sur template blanc haute lisibilité (`0` attention par mot) :
    - En-tête clair : identifiant, statut de détection, densité et métriques d'attention globale.
    - 1 rangée de 5 panneaux carrés : `Avant (t0)`, `Après (t1)`, `CD vs GT`, `Attention -> t0`, `Attention -> t1`.
    - Légende explicite et encadré typographique grand format (`Pred` vs `GT`).
    """
    i1_np = _tensor_rgb_to_uint8(im1)                                              # [H, W, 3]
    i2_np = _tensor_rgb_to_uint8(im2)                                              # [H, W, 3]
    H, W, _ = i1_np.shape

    cd_2d = _upsample_grid_to_hw(mask_cd_prob.squeeze(), (H, W)).clip(0.0, 1.0)    # [H, W]
    gt_2d = _upsample_grid_to_hw(mask_gt.squeeze(), (H, W)) > 0.5                  # [H, W] bool
    cd_bin = cd_2d >= 0.5                                                          # [H, W] bool

    pred_dens_pct = float(cd_bin.mean()) * 100.0
    gt_dens_pct = float(gt_2d.mean()) * 100.0
    dens_bucket = "LOW" if pred_dens_pct < 3.0 else ("MID" if pred_dens_pct < 12.0 else "DENSE")

    rec = interp_record or {}
    routed_nc = bool(rec.get("routed_no_change", False)) or ("attn_i2" not in rec)
    pred_is_nc = _is_no_change_caption_text(pred_caption)
    gt_has_chg = bool(gt_2d.any())

    if gt_has_chg and not pred_is_nc:
        status_txt = f"CHANGEMENT [{dens_bucket} — CD {pred_dens_pct:.1f}%]"
        status_col = "#15803D"
    elif (not gt_has_chg) and pred_is_nc:
        status_txt = "AUCUN CHANGEMENT (Scène statique)"
        status_col = "#334155"
    elif (not gt_has_chg) and (not pred_is_nc):
        status_txt = f"FAUX POSITIF (GT statique | CD {pred_dens_pct:.1f}%)"
        status_col = "#B91C1C"
    else:
        status_txt = f"CHANGEMENT MANQUÉ (GT {gt_dens_pct:.1f}% | Prédit 'no change')"
        status_col = "#0369A1"

    audit_np = _render_cd_vs_gt_light_overlay(i2_np, cd_bin=cd_bin, gt_bin=gt_2d)  # [H, W, 3]

    if not routed_nc:
        a_i1_raw = np.maximum(_upsample_grid_to_hw(rec["attn_i1"], (H, W)), 0.0)   # [H, W]
        a_i2_raw = np.maximum(_upsample_grid_to_hw(rec["attn_i2"], (H, W)), 0.0)   # [H, W]
        joint_hi = max(float(np.quantile(a_i1_raw, 0.985)), float(np.quantile(a_i2_raw, 0.985)), 1e-6)
        a_i1_joint = np.clip(a_i1_raw / joint_hi, 0.0, 1.0)
        a_i2_joint = np.clip(a_i2_raw / joint_hi, 0.0, 1.0)

        vis_share_pct = float(rec.get("vis_share_mean", 0.0)) * 100.0
        i2_ratio_pct = float(rec.get("i2_share_of_vis", 0.5)) * 100.0
        i1_ratio_pct = max(0.0, 100.0 - i2_ratio_pct)

        vis_union = a_i1_raw + a_i2_raw
        tot_vis_energy = float(vis_union.sum())
        cd_soft_zone = cd_2d >= 0.35
        in_cd_pct = (
            float(vis_union[cd_soft_zone].sum() / tot_vis_energy) * 100.0
            if (tot_vis_energy > 1e-8 and cd_soft_zone.any())
            else 0.0
        )

        attn_t0_np = _render_light_spotlight_map(i1_np, a_i1_joint, floor_thresh=0.24, cd_contour_bin=None)
        attn_t1_np = _render_light_spotlight_map(i2_np, a_i2_joint, floor_thresh=0.24, cd_contour_bin=cd_bin)
        title_t0 = f"4. Attention → Avant t0 ({i1_ratio_pct:.0f}%)"
        title_t1 = f"5. Attention → Après t1 ({i2_ratio_pct:.0f}%)"
        kpi_line = (
            f"IoU CD = {iou_cd:.1f}%   |   Surface CD = {pred_dens_pct:.1f}% (GT = {gt_dens_pct:.1f}%)   |   "
            f"Attention Visuelle = {vis_share_pct:.1f}% (t0 : {i1_ratio_pct:.0f}% / t1 : {i2_ratio_pct:.0f}%)   |   "
            f"Focus dans Masque CD = {in_cd_pct:.1f}%"
        )
    else:
        attn_t0_np = np.clip(0.30 * i1_np.astype(np.float32) + 0.70 * 244.0, 0.0, 255.0).round().astype(np.uint8)
        attn_t1_np = np.clip(0.30 * i2_np.astype(np.float32) + 0.70 * 244.0, 0.0, 255.0).round().astype(np.uint8)
        title_t0 = "4. Attention → Avant t0"
        title_t1 = "5. Attention → Après t1"
        kpi_line = (
            f"IoU CD = {iou_cd:.1f}%   |   Surface CD = {pred_dens_pct:.2f}% (GT = {gt_dens_pct:.1f}%)   |   "
            "Routage Binaire CD → 'there is no change .' (Décodeur VLM non sollicité)"
        )

    pred_clean = re.sub(r"\s+", " ", (pred_caption or "").strip()) or "(vide)"
    gt_clean = re.sub(r"\s+", " ", (gt_caption or "").strip()) or "(vide)"
    pred_lines = textwrap.wrap(pred_clean, width=116) or [pred_clean]
    gt_lines = textwrap.wrap(gt_clean, width=116) or [gt_clean]

    fig_w = 18.6
    wspace = 0.075
    left_m, right_m = 0.020, 0.980
    span_w_in = (right_m - left_m) * fig_w
    panel_h_in = span_w_in / (5.0 + 4.0 * wspace)

    line_h_in = 0.355
    pred_block_in = len(pred_lines) * line_h_in
    gt_block_in = len(gt_lines) * line_h_in
    card_pad_top_in = 0.21
    card_mid_gap_in = 0.27
    card_pad_bot_in = 0.19
    card_h_in = card_pad_top_in + pred_block_in + card_mid_gap_in + gt_block_in + card_pad_bot_in

    bot_margin_in = 0.18
    legend_gap_in = 0.56
    panel_title_in = 0.38
    header_in = 0.80
    top_margin_in = 0.14

    card_y0_in = bot_margin_in
    card_y1_in = card_y0_in + card_h_in
    panels_y0_in = card_y1_in + legend_gap_in
    panels_y1_in = panels_y0_in + panel_h_in
    fig_h = panels_y1_in + panel_title_in + header_in + top_margin_in

    fig = Figure(figsize=(fig_w, fig_h), dpi=120, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)

    title_prefix = f"{sample_id}   —   " if sample_id else ""
    fig.text(
        left_m, (fig_h - top_margin_in - 0.24) / fig_h,
        f"{title_prefix}{status_txt}",
        fontsize=17.5, fontweight="bold", color=status_col, va="center", ha="left",
    )
    fig.text(
        left_m, (fig_h - top_margin_in - 0.62) / fig_h,
        kpi_line,
        fontsize=13.0, color="#334155", va="center", ha="left",
    )

    gs = fig.add_gridspec(
        1, 5,
        left=left_m, right=right_m,
        bottom=panels_y0_in / fig_h, top=panels_y1_in / fig_h,
        wspace=wspace,
    )
    panels_spec = [
        (i1_np, "1. Image Avant (t0)", False),
        (i2_np, "2. Image Après (t1)", False),
        (audit_np, f"3. CD vs GT (IoU = {iou_cd:.1f}%)", False),
        (attn_t0_np, title_t0, routed_nc),
        (attn_t1_np, title_t1, routed_nc),
    ]
    for c_i, (arr_u8, p_title, is_bypassed_panel) in enumerate(panels_spec):
        ax = fig.add_subplot(gs[0, c_i])
        ax.imshow(arr_u8, interpolation="bilinear")
        ax.set_title(p_title, fontsize=13.0, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.3)
        if is_bypassed_panel:
            ax.text(
                0.5, 0.5,
                "Routage Binaire CD\n(VLM non sollicité)",
                transform=ax.transAxes,
                fontsize=12.5, fontweight="bold", color="#334155",
                ha="center", va="center",
                bbox={
                    "boxstyle": "round,pad=0.55",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "#CBD5E1",
                    "linewidth": 1.2,
                    "alpha": 0.94,
                },
            )

    legend_handles = [
        mpatches.Patch(facecolor="#16C65A", edgecolor="#065F46", label="Vrai Positif CD (TP)"),
        mpatches.Patch(facecolor="#EF2B2D", edgecolor="#7F1D1D", label="Faux Positif CD (FP)"),
        mpatches.Patch(facecolor="#00ACED", edgecolor="#0C4A6E", label="Changement manqué CD (FN)"),
        mpatches.Patch(facecolor="#FF7A1A", edgecolor="#9A3412", label="Foyer d'attention VLM (t0 / t1)"),
        mpatches.Patch(facecolor="#E0F7FF", edgecolor="#00B8D9", linewidth=1.8, label="Contour du masque CD prédit"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.5, (card_y1_in + 0.5 * legend_gap_in) / fig_h),
        ncol=5,
        fontsize=12.0,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        handlelength=1.9,
        handleheight=1.15,
        columnspacing=2.0,
        borderpad=0.55,
    )
    leg.get_frame().set_linewidth(1.1)

    card_box = mpatches.FancyBboxPatch(
        (left_m, card_y0_in / fig_h),
        right_m - left_m,
        card_h_in / fig_h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.4,
        zorder=1,
    )
    fig.patches.append(card_box)

    y_pred_top = (card_y1_in - card_pad_top_in) / fig_h
    fig.text(
        left_m + 0.012, y_pred_top,
        "Pred :",
        fontsize=16.5, fontweight="bold", color="#065F46", va="top", ha="left", zorder=3,
    )
    fig.text(
        left_m + 0.064, y_pred_top,
        "\n".join(pred_lines),
        fontsize=16.5, fontweight="medium", color="#0F172A", va="top", ha="left",
        linespacing=1.38, zorder=3,
    )

    y_div = (card_y1_in - card_pad_top_in - pred_block_in - 0.5 * card_mid_gap_in) / fig_h
    div_line = mlines.Line2D(
        [left_m + 0.012, right_m - 0.012], [y_div, y_div],
        transform=fig.transFigure, color="#CBD5E1", linewidth=1.1, zorder=2,
    )
    fig.lines.append(div_line)

    y_gt_top = (card_y0_in + card_pad_bot_in + gt_block_in) / fig_h
    fig.text(
        left_m + 0.012, y_gt_top,
        "GT :",
        fontsize=16.5, fontweight="bold", color="#475569", va="top", ha="left", zorder=3,
    )
    fig.text(
        left_m + 0.064, y_gt_top,
        "\n".join(gt_lines),
        fontsize=16.5, color="#334155", va="top", ha="left",
        linespacing=1.38, zorder=3,
    )

    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())                                          # [H_fig, W_fig, 4]
    out_rgb = buf[:, :, :3].copy()                                                  # [H_fig, W_fig, 3]
    fig.clear()
    return out_rgb


def _render_binary_sieve_overlay(
    base_rgb: np.ndarray,       # [H, W, 3] uint8
    clean_bin: np.ndarray,      # [H, W] bool (composantes >= 64 px conservées)
    raw_bin: Optional[np.ndarray] = None,  # [H, W] bool (optionnel : micro-résidus < 64 px filtrés)
) -> np.ndarray:
    """Superpose le masque strictement BINAIRE filtré (`>= 64 px = 16 m^2`, Corail-Ambre `[255, 115, 70]`) sur `I2`."""
    bg = base_rgb.astype(np.float32) * 0.46
    fg_col = np.array([255.0, 115.0, 70.0], dtype=np.float32).reshape(1, 1, 3)
    rej_col = np.array([130.0, 140.0, 155.0], dtype=np.float32).reshape(1, 1, 3)
    m_keep = clean_bin.astype(np.float32)[..., None]
    out = bg * (1.0 - 0.76 * m_keep) + fg_col * (0.76 * m_keep)
    if raw_bin is not None:
        m_rej = np.logical_and(raw_bin.astype(bool), ~clean_bin.astype(bool)).astype(np.float32)[..., None]
        out = out * (1.0 - 0.45 * m_rej) + rej_col * (0.45 * m_rej)
    return np.clip(out, 0.0, 255.0).round().astype(np.uint8)


def create_v10_distill_verification_strip(
    im1: torch.Tensor,                      # [3, H_src, W_src] in [0, 1]
    im2: torch.Tensor,                      # [3, H_src, W_src] in [0, 1]
    mask_cd_prob: torch.Tensor,             # [2, H, W] `(P_road, P_bldg)` or [1, H, W] in [0, 1]
    mask_gt: Optional[torch.Tensor],        # [H, W] in {0, 1, 2} or [1, H, W] in {0, 1}
    distill_record: Dict[str, Any],
    gt_caption: str = "",
    sample_id: str = "",
    panel_size: int = 320,
) -> np.ndarray:
    """
    Planche d'audit visuel 5-panneaux pour `GT-Routed Binary CD + Homothetic Rectangular FGVP Sub-Images (60px Street Gap)` :
    - Ligne 1 (5 panneaux 320x320 = 1600px) :
      `1. I1 (t0)` | `2. I2 (t1)` | `3. Binary CD (No Filter) + Rect ROI` | `4. Homothetic Rect-FGVP Sub-Images` | `5. GT Binary Ref`.
    - Ligne 2 : Coordonnées agnostiques `[x1,y1,x2,y2]`, `S0_sub` & `S1_sub` (reprojetés dans le repère global), candidats `J_bal`, et `GT`.
    """
    from changen.models.trihead_vlm import (
        FGVP_BLUR_SIGMA,
        apply_fgvp_soft_bokeh_bchw,
        extract_3cls_map_conditioning_batch,
    )

    S = int(panel_size)
    i1_raw = _tensor_rgb_to_uint8(im1)
    i2_raw = _tensor_rgb_to_uint8(im2)
    H_src, W_src, _ = i1_raw.shape
    i1_s = _resize_rgb_np(i1_raw, (S, S))
    i2_s = _resize_rgb_np(i2_raw, (S, S))

    m_t = mask_cd_prob.detach().float().cpu()
    if m_t.dim() == 2:
        m_t = m_t.unsqueeze(0)
    H_cd = int(m_t.size(-2))
    W_cd = int(m_t.size(-1))
    if m_t.size(0) >= 2:
        r_idx, b_idx = (1, 2) if m_t.size(0) == 3 else (0, 1)
        p_tot_cd = (m_t[r_idx] + m_t[b_idx]).clamp(0.0, 1.0).numpy()
    else:
        p_tot_cd = m_t[0].clamp(0.0, 1.0).numpy()

    raw_bin_cd = p_tot_cd > 0.5
    raw_bin_s = _upsample_grid_to_hw(raw_bin_cd.astype(np.float32), (S, S)) > 0.5

    if mask_gt is not None:
        gt_t = mask_gt.detach().cpu()
        gt_np = gt_t.numpy().squeeze()
        gt_thr = 0.5 if gt_t.is_floating_point() else 0
        gt_bin = _upsample_grid_to_hw((gt_np > gt_thr).astype(np.float32), (S, S)) > 0.5
    else:
        gt_bin = raw_bin_s

    inter = float(np.logical_and(raw_bin_s, gt_bin).sum())
    union = float(np.logical_or(raw_bin_s, gt_bin).sum())
    iou_pct = (inter / union * 100.0) if union > 0 else (100.0 if not raw_bin_s.any() else 0.0)
    raw_pct = float(raw_bin_cd.mean()) * 100.0

    cond_vis = extract_3cls_map_conditioning_batch(m_t.unsqueeze(0))[0]
    clean_bin_s = _upsample_grid_to_hw(cond_vis["fg_clean_mask"].squeeze(0).numpy(), (S, S)) > 0.5
    rect_boxes = cond_vis.get("subimg_rect_boxes_yx") or cond_vis["subimg_square_boxes_yx"]
    sq_masks = cond_vis["subimg_focus_masks"]
    G_vis = len(rect_boxes)

    p3_pil = Image.fromarray(_render_binary_sieve_overlay(i2_s, clean_bin=clean_bin_s, raw_bin=raw_bin_s))
    dr3 = ImageDraw.Draw(p3_pil)
    roi_palette = [(85, 235, 255), (135, 255, 130), (255, 210, 90), (245, 145, 255)]
    for idx_roi, r_box in enumerate(rect_boxes[:4]):
        by0_i, bx0_i, by1_i, bx1_i = [int(v) for v in r_box]
        rx0_i = int(round(bx0_i * S / float(max(W_cd, 1))))
        ry0_i = int(round(by0_i * S / float(max(H_cd, 1))))
        rx1_i = min(S - 2, max(rx0_i + 4, int(round(bx1_i * S / float(max(W_cd, 1))))))
        ry1_i = min(S - 2, max(ry0_i + 4, int(round(by1_i * S / float(max(H_cd, 1))))))
        b_col = roi_palette[idx_roi % len(roi_palette)]
        dr3.rectangle([(rx0_i, ry0_i), (rx1_i, ry1_i)], outline=b_col, width=2)
        tag_y = ry0_i + 2 if (ry0_i < 16) else (ry0_i - 14)
        dr3.rectangle([(rx0_i, tag_y), (min(S - 2, rx0_i + 22), tag_y + 13)], fill=(16, 18, 24))
        dr3.text((rx0_i + 3, tag_y + 1), f"G{idx_roi + 1}", fill=b_col)
    p3_rgb = _stamp_hud_badge(
        np.array(p3_pil),
        f"Bin Mask (5m/10% Clean): {raw_pct:.1f}% | G={G_vis} Crop (buf=2.5m/5px, min 128px x2)",
        (255, 225, 130),
    )

    # Rendu exact des sous-images RECTANGULAIRES homothétiques pour TOUS les groupes `G1..G4` (`sharp=5px (2.5m)`, `sigma=7.0`)
    n_show_all = min(4, G_vis)
    im1_cpu = im1.detach().cpu().float().clamp(0.0, 1.0).unsqueeze(0).expand(n_show_all, -1, -1, -1)
    im2_cpu = im2.detach().cpu().float().clamp(0.0, 1.0).unsqueeze(0).expand(n_show_all, -1, -1, -1)
    m_show = torch.stack(sq_masks[:n_show_all], dim=0)
    fg1_show = apply_fgvp_soft_bokeh_bchw(im1_cpu, m_show)
    fg2_show = apply_fgvp_soft_bokeh_bchw(im2_cpu, m_show)

    def _crop_fgvp_homothetic_u8(fg_bchw: torch.Tensor, g_i: int, max_h: int, max_w: int) -> np.ndarray:
        wy0, wx0, wy1, wx1 = [int(v) for v in rect_boxes[g_i]]
        sy0 = min(max(0, int(round(wy0 * H_src / float(max(H_cd, 1))))), H_src - 1)
        sx0 = min(max(0, int(round(wx0 * W_src / float(max(W_cd, 1))))), W_src - 1)
        sy1 = min(H_src, max(sy0 + 2, int(round(wy1 * H_src / float(max(H_cd, 1))))))
        sx1 = min(W_src, max(sx0 + 2, int(round(wx1 * W_src / float(max(W_cd, 1))))))
        u8_patch = _tensor_rgb_to_uint8(fg_bchw[g_i, :, sy0:sy1, sx0:sx1])
        ph, pw = max(1, u8_patch.shape[0]), max(1, u8_patch.shape[1])
        sc = min(float(max_h) / float(ph), float(max_w) / float(pw))
        th = max(16, int(round(ph * sc)))
        tw = max(16, int(round(pw * sc)))
        return _resize_rgb_np(u8_patch, (th, tw))

    def _render_subimage_pair_tile(g_indices: List[int], badge_txt: str, badge_col: Tuple[int, int, int]) -> np.ndarray:
        tile = Image.new("RGB", (S, S), color=(16, 18, 24))
        dr_t = ImageDraw.Draw(tile)
        slot_w_loc = (S - 8) // 2
        if len(g_indices) >= 2:
            n_rows_loc = len(g_indices)
            avail_h = S - 32 - 17 * n_rows_loc
            slot_h_loc = max(36, avail_h // n_rows_loc)
            y_cursor = 3
            for g_id in g_indices:
                g_col = roi_palette[g_id % len(roi_palette)]
                z1_g = _crop_fgvp_homothetic_u8(fg1_show, g_id, slot_h_loc, slot_w_loc)
                z2_g = _crop_fgvp_homothetic_u8(fg2_show, g_id, slot_h_loc, slot_w_loc)
                rh, rw = z1_g.shape[0], z1_g.shape[1]
                y_box = (y_cursor + 14) + (slot_h_loc - rh) // 2
                x_l = 2 + (slot_w_loc - rw) // 2
                x_r = (slot_w_loc + 6) + (slot_w_loc - rw) // 2
                dr_t.text((x_l, y_cursor), f"G{g_id + 1} t0 (Rect-FGVP)", fill=g_col)
                dr_t.text((x_r, y_cursor), f"G{g_id + 1} t1 (Rect-FGVP)", fill=g_col)
                tile.paste(Image.fromarray(z1_g), (x_l, y_box))
                tile.paste(Image.fromarray(z2_g), (x_r, y_box))
                dr_t.rectangle([(x_l, y_box), (x_l + rw - 1, y_box + rh - 1)], outline=g_col, width=1)
                dr_t.rectangle([(x_r, y_box), (x_r + rw - 1, y_box + rh - 1)], outline=g_col, width=1)
                y_cursor += slot_h_loc + 17
        else:
            g_id = g_indices[0]
            g_col = roi_palette[g_id % len(roi_palette)]
            slot_h_loc = S - 56
            z1 = _crop_fgvp_homothetic_u8(fg1_show, g_id, slot_h_loc, slot_w_loc)
            z2 = _crop_fgvp_homothetic_u8(fg2_show, g_id, slot_h_loc, slot_w_loc)
            rh, rw = z1.shape[0], z1.shape[1]
            y_box = 22 + (slot_h_loc - rh) // 2
            x_l = 2 + (slot_w_loc - rw) // 2
            x_r = (slot_w_loc + 6) + (slot_w_loc - rw) // 2
            dr_t.text((x_l, max(4, y_box - 16)), f"G{g_id + 1} t0 Rect-FGVP", fill=g_col)
            dr_t.text((x_r, max(4, y_box - 16)), f"G{g_id + 1} t1 Rect-FGVP", fill=(255, 215, 120))
            tile.paste(Image.fromarray(z1), (x_l, y_box))
            tile.paste(Image.fromarray(z2), (x_r, y_box))
            dr_t.rectangle([(x_l, y_box), (x_l + rw - 1, y_box + rh - 1)], outline=g_col, width=1)
            dr_t.rectangle([(x_r, y_box), (x_r + rw - 1, y_box + rh - 1)], outline=(255, 210, 95), width=1)
        return _stamp_hud_badge(np.array(tile), badge_txt, badge_col)

    cy0, cx0, cy1, cx1 = [int(v) for v in rect_boxes[0]]
    zoom_h = float(H_cd) / float(max(cy1 - cy0, 1))
    zoom_w = float(W_cd) / float(max(cx1 - cx0, 1))

    def _render_global_fgvp_pair_tile() -> np.ndarray:
        glob_m = cond_vis["fg_clean_mask"].unsqueeze(0)
        g_fg1 = apply_fgvp_soft_bokeh_bchw(im1.detach().cpu().float().clamp(0.0, 1.0).unsqueeze(0), glob_m)
        g_fg2 = apply_fgvp_soft_bokeh_bchw(im2.detach().cpu().float().clamp(0.0, 1.0).unsqueeze(0), glob_m)
        tile = Image.new("RGB", (S, S), color=(16, 18, 24))
        dr_t = ImageDraw.Draw(tile)
        sw_l = (S - 8) // 2
        z1 = _resize_rgb_np(_tensor_rgb_to_uint8(g_fg1[0]), (sw_l, sw_l))
        z2 = _resize_rgb_np(_tensor_rgb_to_uint8(g_fg2[0]), (sw_l, sw_l))
        y_b = 22 + (S - 56 - sw_l) // 2
        dr_t.text((2, max(4, y_b - 16)), "Global FGVP t0", fill=(135, 230, 255))
        dr_t.text((sw_l + 6, max(4, y_b - 16)), "Global FGVP t1", fill=(255, 215, 120))
        tile.paste(Image.fromarray(z1), (2, y_b))
        tile.paste(Image.fromarray(z2), (sw_l + 6, y_b))
        dr_t.rectangle([(2, y_b), (2 + sw_l - 1, y_b + sw_l - 1)], outline=(110, 190, 225), width=1)
        dr_t.rectangle([(sw_l + 6, y_b), (sw_l + 6 + sw_l - 1, y_b + sw_l - 1)], outline=(255, 210, 95), width=1)
        return _stamp_hud_badge(np.array(tile), f"Bi-Scale CLIP Global FGVP (buf=2.5m/5px, sig={FGVP_BLUR_SIGMA:.1f})", (185, 235, 255))

    teacher_gt = bool(distill_record.get("teacher_uses_gt_mask", False))
    has_pred_cd = bool(distill_record.get("has_pred_cd", False))
    p3_title = "3. Teacher Bin M_GT + G1..GG TightHBB" if teacher_gt else "3. Binary CD + G1..GG TightHBB"

    # En mode vérification Teacher (`not has_pred_cd`), on évite 100 % de redondance avec le Panneau 3 :
    # - `G == 1` : Panneau 4 = `G1 (t0|t1)` plein cadre | Panneau 5 = `Global FGVP (t0|t1)` (vue Bi-Scale RemoteCLIP).
    # - `G == 2` : Panneau 4 = `G1 (t0|t1)` plein cadre | Panneau 5 = `G2 (t0|t1)` plein cadre.
    # - `G >= 3` : Panneau 4 = `G1, G2 (t0|t1)`         | Panneau 5 = `G3..G4 (t0|t1)`.
    if not has_pred_cd:
        if n_show_all >= 3:
            p4_rgb = _render_subimage_pair_tile(
                [0, 1], f"Sub-Images G1..G2 (of G={G_vis}) | G1 {zoom_w:.1f}x{zoom_h:.1f}", (135, 255, 165)
            )
            rem_idx = list(range(2, n_show_all))
            rem_lbl = "G3" if len(rem_idx) == 1 else "G3..G4"
            p5_rgb = _render_subimage_pair_tile(
                rem_idx, f"Sub-Images {rem_lbl} (of G={G_vis}, 30m Disjoint)", (255, 215, 120)
            )
            p4_title = "4. Rect-FGVP Sub-Images (G1, G2)"
            p5_title = f"5. Rect-FGVP Sub-Images ({rem_lbl})"
        elif n_show_all == 2:
            cy0_2, cx0_2, cy1_2, cx1_2 = [int(v) for v in rect_boxes[1]]
            zh2 = float(H_cd) / float(max(cy1_2 - cy0_2, 1))
            zw2 = float(W_cd) / float(max(cx1_2 - cx0_2, 1))
            p4_rgb = _render_subimage_pair_tile(
                [0], f"G1 Rect-FGVP: {zoom_w:.1f}x{zoom_h:.1f} ({cx1 - cx0}x{cy1 - cy0}px)", roi_palette[0]
            )
            p5_rgb = _render_subimage_pair_tile(
                [1], f"G2 Rect-FGVP: {zw2:.1f}x{zh2:.1f} ({cx1_2 - cx0_2}x{cy1_2 - cy0_2}px)", roi_palette[1]
            )
            p4_title = "4. G1 Rect-FGVP Sub-Image (t0 | t1)"
            p5_title = "5. G2 Rect-FGVP Sub-Image (t0 | t1)"
        else:
            p4_rgb = _render_subimage_pair_tile(
                [0], f"G1 Rect-FGVP: {zoom_w:.1f}x{zoom_h:.1f} ({cx1 - cx0}x{cy1 - cy0}px)", roi_palette[0]
            )
            p5_rgb = _render_global_fgvp_pair_tile()
            p4_title = "4. G1 Rect-FGVP Sub-Image (t0 | t1)"
            p5_title = "5. Bi-Scale Global FGVP (t0 | t1)"
    else:
        p4_idx = list(range(n_show_all))
        p4_badge = (
            f"Rect-FGVP: {zoom_w:.1f}x{zoom_h:.1f} ({cx1 - cx0}x{cy1 - cy0}px)"
            if n_show_all == 1
            else f"Rect-FGVP (G={G_vis}) | G1 {zoom_w:.1f}x{zoom_h:.1f}"
        )
        p4_rgb = _render_subimage_pair_tile(p4_idx, p4_badge, (135, 245, 225))
        p4_title = "4. Homothetic Rect-FGVP Sub-Images"
        p5_rgb = _render_binary_sieve_overlay(i2_s, clean_bin=gt_bin, raw_bin=None)
        p5_badge = f"Student Pred CD: {gt_bin.mean()*100:.1f}% | Bin IoU: {iou_pct:.0f}%"
        p5_rgb = _stamp_hud_badge(p5_rgb, p5_badge, (175, 245, 195))
        p5_title = "5. Student Pred Bin CD (0% Cls)"

    panels = [
        ("1. I1 (t0 - Full 512px)", i1_s, (135, 230, 255)),
        ("2. I2 (t1 - Full 512px)", i2_s, (255, 220, 130)),
        (p3_title, p3_rgb, (255, 215, 125)),
        (p4_title, p4_rgb, (135, 240, 255)),
        (p5_title, p5_rgb, (165, 245, 185)),
    ]

    diff_parts = list(distill_record.get("diff_sub_parts") or [])
    s0_parts = list(distill_record.get("s0_sub_parts") or [])
    s1_parts = list(distill_record.get("s1_sub_parts") or [])
    g_descs = list(distill_record.get("cluster_grid_descs") or cond_vis.get("cluster_grid_descs") or ["in the center"])
    g_weights = list(distill_record.get("cluster_weights") or cond_vis.get("cluster_weights") or [1.0 / max(len(g_descs), 1)] * len(g_descs))

    c_star = distill_record.get("selected_caption", "")
    proto_plan = str(distill_record.get("proto_plan") or "").strip()

    dash_lines: List[Tuple[str, Tuple[int, int, int]]] = []
    dash_lines.append((
        f"ID: {sample_id}  |  Stratum: {distill_record.get('density_bucket', 'mid').upper()} (Mask={raw_pct:.1f}%)  |  "
        f"Groups: G={len(g_descs)} (32m + W/8 Mental Border Ray, min 128px x2, sig={FGVP_BLUR_SIGMA:.1f})  |  C*={len(c_star.split())}w",
        (120, 225, 255),
    ))

    if diff_parts:
        dash_lines.append((
            "--- [STEP 1] PER-GROUP BI-TEMPORAL TRANSITIONS (Delta_S_g on (G_t0, G_t1)) + ANALYTICAL 3x3 LOCUS ---",
            (140, 175, 215),
        ))
        n_g_disp = max(len(g_descs), len(diff_parts))
        for g_i in range(n_g_disp):
            g_col = roi_palette[g_i % len(roi_palette)]
            gd_i = g_descs[g_i] if g_i < len(g_descs) else "in the center"
            w_i = float(g_weights[g_i]) if g_i < len(g_weights) else 1.0
            bx_i = rect_boxes[g_i] if g_i < len(rect_boxes) else rect_boxes[0]
            bw_i, bh_i = int(bx_i[3] - bx_i[1]), int(bx_i[2] - bx_i[0])
            d_i = diff_parts[g_i] if g_i < len(diff_parts) else ""
            dash_lines.append((
                f"  [G{g_i + 1} | salience w={w_i:.2f} | Bi-Crop={bw_i}x{bh_i}px (x2) | Analytical 3x3 Locus: '{gd_i}']",
                g_col,
            ))
            if d_i:
                for ln in _wrap_caption_lines(f"      t0->t1 (Delta_G{g_i + 1}, {len(d_i.split())}w): {d_i}", max_chars=246, max_lines=2):
                    dash_lines.append((ln, (192, 246, 202)))
    else:
        dash_lines.append((
            "--- [STEP 1] PER-GROUP SUB-IMAGE CAPTIONS (S0_g, S1_g) + ANALYTICAL 3x3 GROUP LOCUS ---",
            (140, 175, 215),
        ))
        n_g_disp = max(len(g_descs), len(s0_parts), len(s1_parts))
        for g_i in range(n_g_disp):
            g_col = roi_palette[g_i % len(roi_palette)]
            gd_i = g_descs[g_i] if g_i < len(g_descs) else "in the center"
            w_i = float(g_weights[g_i]) if g_i < len(g_weights) else 1.0
            bx_i = rect_boxes[g_i] if g_i < len(rect_boxes) else rect_boxes[0]
            bw_i, bh_i = int(bx_i[3] - bx_i[1]), int(bx_i[2] - bx_i[0])
            p0_i = s0_parts[g_i] if g_i < len(s0_parts) else ""
            p1_i = s1_parts[g_i] if g_i < len(s1_parts) else ""
            dash_lines.append((
                f"  [G{g_i + 1} | salience w={w_i:.2f} | Crop={bw_i}x{bh_i}px | Analytical 3x3 Locus: '{gd_i}']",
                g_col,
            ))
            if p0_i:
                for ln in _wrap_caption_lines(f"      t0 (S0_G{g_i + 1}, {len(p0_i.split())}w): {p0_i}", max_chars=246, max_lines=2):
                    dash_lines.append((ln, (172, 222, 245)))
            if p1_i:
                for ln in _wrap_caption_lines(f"      t1 (S1_G{g_i + 1}, {len(p1_i.split())}w): {p1_i}", max_chars=246, max_lines=2):
                    dash_lines.append((ln, (192, 246, 202)))

    if proto_plan:
        dash_lines.append((
            "--- [STEP 2] 3x3-INJECTED GROUP PROTO-PLAN (Input -> Merge Trio C0 Full | C1 FGVP | C2 Txt) ---",
            (140, 175, 215),
        ))
        for ln in _wrap_caption_lines(f"  [PROTO-PLAN] {proto_plan}", max_chars=246, max_lines=3):
            dash_lines.append((ln, (218, 205, 255)))

    dash_lines.append((
        "--- [STEP 3] DETERMINISTIC MERGE TRIO (T=0) & J_MBR SELECTION (C0 Full_512 | C1 Global_FGVP_512 | C2 Text_Only) ---",
        (140, 175, 215),
    ))
    cands: List[Dict[str, Any]] = distill_record.get("candidates", [])
    win_idx = int(distill_record.get("best_idx", 0))
    if cands:
        for k_i, c_info in enumerate(cands):
            is_w = k_i == win_idx
            src = str(c_info.get("source", "")).strip()
            tag = f"* WIN C{k_i}:{src}" if is_w else f"  C{k_i}:{src}    "
            mbr_str = f" | MBR={float(c_info['s_mbr']):.2f}" if ("s_mbr" in c_info) else ""
            cap_k = str(c_info.get("caption", ""))
            j_val = float(c_info.get("j_consensus", 0.0))
            hdr = (
                f"  [{tag} | {len(cap_k.split())}w | J={j_val:+.2f} | "
                f"PMI={float(c_info.get('pmi_cf', 0.0)):+.3f} | "
                f"m_bi={float(c_info.get('margin', 0.0)):+.3f}{mbr_str}] {cap_k}"
            )
            col = (120, 255, 145) if is_w else (186, 192, 206)
            for ln in _wrap_caption_lines(hdr, max_chars=246, max_lines=3):
                dash_lines.append((ln, col))
    else:
        for ln in _wrap_caption_lines(f"  [* WIN C*] {c_star}", max_chars=246, max_lines=3):
            dash_lines.append((ln, (120, 255, 145)))

    if gt_caption:
        for ln in _wrap_caption_lines(f"  [HUMAN GT - audit ref only, 0% used] {gt_caption}", max_chars=246, max_lines=2):
            dash_lines.append((ln, (245, 235, 155)))

    header_h = 24
    total_w = S * len(panels)
    row1_h = S + header_h
    dash_h = 20 + 18 * len(dash_lines)
    total_h = row1_h + dash_h

    canvas = Image.new("RGB", (total_w, total_h), color=(14, 16, 21))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (total_w, header_h)], fill=(25, 29, 38))

    for c_idx, (title, arr, t_col) in enumerate(panels):
        x_off = c_idx * S
        canvas.paste(Image.fromarray(arr), (x_off, header_h))
        draw.text((x_off + 7, 5), title, fill=t_col)
        if c_idx > 0:
            draw.line([(x_off, 0), (x_off, row1_h)], fill=(58, 64, 78), width=1)
    draw.line([(0, row1_h), (total_w, row1_h)], fill=(90, 98, 118), width=1)

    y_cur = row1_h + 10
    for txt, col in dash_lines:
        draw.text((12, y_cur), txt, fill=col)
        y_cur += 18

    return np.array(canvas)


def create_v10_verification_overview_panel(summary_stats: Dict[str, Any]) -> np.ndarray:
    """
    Planche récapitulative globale `verification_overview.png` (1400 x 620) pour `LCCC-CD 3-Cls + Pure Context Distillation` :
    1. Longueur adaptative par densité (`Low`, `Mid`, `Dense`, `Global`).
    2. Ancrages spatiaux 2D & voisins relatifs.
    3. Performances `LCCC-CD (MiT-B2)` 3-classes `0%-texte` & comportement `no-change` sans hard-gate.
    4. Synthèse globale diversité / couverture route+bâtiment / métriques NLP vs GT.
    """
    W, H = 1400, 620
    img = Image.new("RGB", (W, H), color=(16, 18, 25))
    dr = ImageDraw.Draw(img)

    dr.rectangle([(0, 0), (W, 44)], fill=(26, 31, 44))
    title = (
        f"V10 OPTION-C (8B TEACHER M_GT -> 2B STUDENT M_CD) + 3B BI-TEMP RECT-FGVP + 3x3 LOCUS + 3-ANGLE MBR "
        f"(n = {summary_stats.get('num_samples', 0)} | split = '{summary_stats.get('split_name', '')}')"
    )
    dr.text((18, 14), title, fill=(135, 235, 255))

    def _draw_hbar_card(
        x0: int, y0: int, w_c: int, h_c: int, card_title: str,
        bars: List[Tuple[str, float, str, Tuple[int, int, int]]], max_val: float
    ):
        dr.rectangle([(x0, y0), (x0 + w_c, y0 + h_c)], fill=(22, 25, 34), outline=(58, 66, 84), width=1)
        dr.text((x0 + 14, y0 + 12), card_title, fill=(255, 218, 125))
        by = y0 + 44
        bar_max_w = w_c - 220
        for label, val, val_txt, col in bars:
            dr.text((x0 + 14, by + 3), label[:20], fill=(220, 226, 238))
            frac = min(1.0, max(0.0, float(val) / max(float(max_val), 1e-6)))
            bx0 = x0 + 145
            bw = int(round(frac * bar_max_w))
            dr.rectangle([(bx0, by), (bx0 + bar_max_w, by + 20)], fill=(34, 38, 50))
            if bw > 0:
                dr.rectangle([(bx0, by), (bx0 + bw, by + 20)], fill=col)
            dr.text((bx0 + bar_max_w + 10, by + 3), val_txt, fill=col)
            by += 36

    w_low = float(summary_stats.get("avg_words_low", 0.0))
    w_mid = float(summary_stats.get("avg_words_mid", 0.0))
    w_den = float(summary_stats.get("avg_words_dense", 0.0))
    w_all = float(summary_stats.get("avg_words_all", 0.0))
    _draw_hbar_card(
        20, 62, 665, 250,
        "1. Adaptive Sentence Length by Empirical Tertile (Words)",
        [
            ("Low (1st tertile)", w_low, f"{w_low:.1f} w", (125, 225, 255)),
            ("Mid (2nd tertile)", w_mid, f"{w_mid:.1f} w", (150, 245, 175)),
            ("Dense (3rd tertile)", w_den, f"{w_den:.1f} w", (255, 195, 115)),
            ("Change Mean", w_all, f"{w_all:.1f} w", (225, 225, 240)),
        ],
        max_val=max(32.0, w_low, w_mid, w_den, w_all),
    )

    sp_dist: Dict[str, float] = summary_stats.get("spatial_mention_pct", {})
    _draw_hbar_card(
        715, 62, 665, 250,
        "2. Global 3x3 Spatial Retention (% of active captions)",
        [
            ("Any Global Locus", float(sp_dist.get("any_global", 0.0)), f"{float(sp_dist.get('any_global', 0.0)):.1f}%", (120, 255, 155)),
            ("Top / Upper", float(sp_dist.get("top_upper", 0.0)), f"{float(sp_dist.get('top_upper', 0.0)):.1f}%", (135, 230, 255)),
            ("Bottom / Lower", float(sp_dist.get("bottom_lower", 0.0)), f"{float(sp_dist.get('bottom_lower', 0.0)):.1f}%", (145, 245, 185)),
            ("Left / Right Sides", float(sp_dist.get("left_right", 0.0)), f"{float(sp_dist.get('left_right', 0.0)):.1f}%", (255, 210, 125)),
            ("Across / Scene-Wide", float(sp_dist.get("scene_wide", 0.0)), f"{float(sp_dist.get('scene_wide', 0.0)):.1f}%", (215, 175, 255)),
        ],
        max_val=100.0,
    )

    cd_m: Dict[str, float] = summary_stats.get("cd_3cls_metrics", {})
    nc_spec = float(summary_stats.get("no_change_specificity_pct", 100.0))
    act_rec = 100.0 - float(summary_stats.get("change_false_no_change_pct", 0.0))
    miou_bin = float(cd_m.get("mIoU_bin", cd_m.get("mIoU_3cls", 100.0)))
    iou_chg = float(cd_m.get("IoU_change", cd_m.get("IoU_bldg", 100.0)))
    iou_bg = float(cd_m.get("IoU_bg", 100.0))
    _draw_hbar_card(
        20, 330, 665, 265,
        "3. Binary-CD (MiT-B2 0%-Class, 0%-Text) & Option-C Routing",
        [
            ("Binary mIoU", miou_bin, f"{miou_bin:.1f}%", (120, 250, 155)),
            ("Change IoU (cls 1)", iou_chg, f"{iou_chg:.1f}%", (255, 210, 95)),
            ("Background IoU", iou_bg, f"{iou_bg:.1f}%", (150, 215, 250)),
            ("Static No-Chg Spec.", nc_spec, f"{nc_spec:.1f}%", (135, 225, 255)),
            ("Active Change Recall", act_rec, f"{act_rec:.1f}%", (175, 245, 185)),
        ],
        max_val=100.0,
    )

    x0, y0, wc, hc = 715, 330, 665, 265
    dr.rectangle([(x0, y0), (x0 + wc, y0 + hc)], fill=(22, 25, 34), outline=(58, 66, 84), width=1)
    dr.text((x0 + 14, y0 + 12), "4. Natural 512px Focus-Attn + Balanced PMI_bal + Bi-Scale CLIP KPIs", fill=(255, 218, 125))
    n_c = int(summary_stats.get("num_change_samples", summary_stats.get("num_samples", 0)))
    vis_w = float(summary_stats.get("vis_win_pct", 100.0))
    txt_w = float(summary_stats.get("txt_win_pct", 0.0))
    s1_a: Dict[str, Any] = summary_stats.get("s1_audit", {})
    s2_a: Dict[str, Any] = summary_stats.get("s2_audit", {})
    kpis: List[Tuple[str, Tuple[int, int, int]]] = []
    if s1_a and s2_a:
        kpis.append((
            f"Group Delta_g & 3x3 Injected  : Raw={s1_a.get('avg_words', 0.0):.1f}w ({s1_a.get('spatial_pct', 0.0):.0f}% crop-loc) | +3x3={s2_a.get('avg_words', 0.0):.1f}w ({s2_a.get('spatial_pct', 0.0):.0f}% loc)",
            (165, 235, 255),
        ))
        kpis.append((
            f"Ensemble & Bias Audit         : Low/Dense={s2_a.get('ensemble_low_pct', 0.0):.0f}%/{s2_a.get('ensemble_dense_pct', 0.0):.0f}% | 'walls'={summary_stats.get('walls_word_pct', 0.0):.1f}% | 'became'={summary_stats.get('became_word_pct', 0.0):.1f}%",
            (175, 250, 195),
        ))
    kpis.extend([
        (f"Consensus Winner Split (J_mbr): Full={summary_stats.get('full_win_pct', vis_w):.1f}% | FGVP={summary_stats.get('fgvp_win_pct', 0.0):.1f}% | TXT={txt_w:.1f}%", (140, 250, 165)),
        (f"Unique Active Captions        : {summary_stats.get('unique_captions', 0)} / {n_c}  (Distinct-2: {summary_stats.get('distinct_2', 0.0):.4f})", (145, 230, 255)),
        (f"Balanced PMI_bal & Bi-CLIP    : PMI_bal={summary_stats.get('mean_pmi_cf', 0.0):+.3f} | m_bi={summary_stats.get('mean_margin', 0.0):+.4f}", (225, 230, 245)),
        (f"Road / t0 Land-Cover Mention  : Road={summary_stats.get('road_mention_pct', 0.0):.1f}% | t0-Replaced={summary_stats.get('t0_replacement_mention_pct', 0.0):.1f}%", (255, 225, 120)),
    ])
    if "METEOR" in summary_stats:
        kpis.append((
            f"Teacher J_mbr vs Branches/Ora : METEOR={summary_stats['METEOR']*100:.2f}% (Full={summary_stats.get('full_METEOR',0)*100:.2f}%, FGVP={summary_stats.get('fgvp_METEOR',0)*100:.2f}%, Txt={summary_stats.get('txt_METEOR',0)*100:.2f}%, Ora={summary_stats.get('oracle_METEOR',0)*100:.2f}%)",
            (255, 235, 145),
        ))
    if "global_all_nlp" in summary_stats:
        ga = summary_stats["global_all_nlp"]
        kpis.append((
            f"Teacher Global-All vs GT      : METEOR={ga.get('METEOR',0)*100:.2f}% | CIDEr={ga.get('CIDEr',0)*100:.2f}% | B4={ga.get('Bleu_4',0)*100:.2f}%",
            (185, 250, 195),
        ))
    step_y = 25 if len(kpis) >= 7 else 28
    ky = y0 + 40
    for txt, col in kpis:
        dr.text((x0 + 16, ky), txt, fill=col)
        ky += step_y

    return np.array(img)
