import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import collections
import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open_clip
from PIL import Image
from scipy import linalg, ndimage
from sklearn.manifold import trustworthiness
import torch
import umap

ATTR_KEYS = ("change_verbs", "colors", "shapes", "quantities", "spatial")
RETRIEVAL_KS = (1, 5, 10, 20, 50)
ELBOW_KS = (2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30)


def load_taxonomy_resources(path: str) -> Dict[str, Any]:
    """Charge la taxonomie hiérarchique et les lexiques depuis resources/rs_taxonomy.json."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    super_map: Dict[str, set] = {}
    fine_map: Dict[str, set] = {}
    for super_cat, sub_dict in raw["taxonomy"].items():
        super_vocab = set()
        for fine_cls, words in sub_dict.items():
            wset = set(words)
            fine_map[fine_cls] = wset
            super_vocab |= wset
        super_map[super_cat] = super_vocab

    return {
        "change_verbs": set(raw["change_verbs"]),
        "no_change_patterns": tuple(raw["no_change_patterns"]),
        "color_terms": set(raw["color_terms"]),
        "shape_terms": set(raw["shape_terms"]),
        "quantity_terms": set(raw["quantity_terms"]),
        "spatial_terms": set(raw["spatial_terms"]),
        "super_map": super_map,
        "fine_map": fine_map,
    }


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]+|\d+", text.lower().strip())


def is_no_change(text: str, res: Dict[str, Any]) -> bool:
    low = text.lower().strip()
    return any(p in low for p in res["no_change_patterns"]) or low.startswith("there is no ")


def longest_caption(caps: List[str]) -> str:
    return max(caps, key=lambda c: len(tokenize(c))) if caps else ""


def jensen_shannon_divergence(p_counts: Dict[str, float], q_counts: Dict[str, float], keys: List[str]) -> float:
    """Divergence de Jensen-Shannon JSD_2(P || Q) in [0, 1] (base 2)."""
    p = np.array([max(float(p_counts.get(k, 0.0)), 0.0) for k in keys], dtype=np.float64)
    q = np.array([max(float(q_counts.get(k, 0.0)), 0.0) for k in keys], dtype=np.float64)
    p /= max(p.sum(), 1e-12)
    q /= max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def _kl2(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 1e-12
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-12))))

    return float(0.5 * _kl2(p, m) + 0.5 * _kl2(q, m))


def compute_single_semantic_metrics(captions: List[str], res: Dict[str, Any]) -> Dict[str, Any]:
    """Taxonomie L1/L2, attributs descriptifs, longueur et diversité lexicale sur N captions."""
    n = len(captions)
    if n == 0:
        return {"count": 0}

    hits = collections.Counter()
    super_counts = collections.Counter()
    fine_counts = collections.Counter()
    lengths: List[int] = []
    unigrams: List[str] = []
    bigrams: List[Tuple[str, str]] = []
    active_caps: List[str] = []

    for cap in captions:
        low = cap.lower().strip()
        toks = tokenize(low)
        toks_set = set(toks)
        lengths.append(len(toks))

        if is_no_change(low, res):
            hits["no_change"] += 1
            continue

        active_caps.append(low)
        unigrams.extend(toks)
        bigrams.extend(zip(toks[:-1], toks[1:]))

        for s_cat, vocab in res["super_map"].items():
            if toks_set & vocab:
                super_counts[s_cat] += 1
        for f_cls, vocab in res["fine_map"].items():
            if toks_set & vocab:
                fine_counts[f_cls] += 1

        hits["change_verbs"] += int(bool(toks_set & res["change_verbs"]))
        hits["colors"] += int(bool(toks_set & res["color_terms"]))
        hits["shapes"] += int(bool(toks_set & res["shape_terms"]) or ("l-shaped" in low))
        hits["quantities"] += int(bool(toks_set & res["quantity_terms"]) or any(t.isdigit() for t in toks))
        hits["spatial"] += int(bool(toks_set & res["spatial_terms"]))

    n_act = max(len(active_caps), 1)
    len_arr = np.array(lengths, dtype=np.float64)
    return {
        "count": n,
        "active_count": len(active_caps),
        "avg_words": round(float(len_arr.mean()), 2),
        "std_words": round(float(len_arr.std()), 2),
        "median_words": round(float(np.median(len_arr)), 1),
        "vocab_size": len(set(unigrams)),
        "distinct_1": round(len(set(unigrams)) / max(len(unigrams), 1), 4),
        "distinct_2": round(len(set(bigrams)) / max(len(bigrams), 1), 4),
        "unique_active_pct": round(100.0 * len(set(active_caps)) / n_act, 2),
        "attributes_pct": {k: round(100.0 * hits[k] / n_act, 2) for k in ATTR_KEYS},
        "taxonomy_l1": {k: float(super_counts.get(k, 0)) for k in res["super_map"].keys()},
        "taxonomy_l2": {k: float(fine_counts.get(k, 0)) for k in res["fine_map"].keys()},
        "num_distinct_fine_classes": float(sum(1 for v in fine_counts.values() if v > 0)),
        "total_fine_classes": len(res["fine_map"]),
        "_lengths": lengths,
    }


def compute_gt_mean_semantic_metrics(gt_lists: List[List[str]], res: Dict[str, Any]) -> Dict[str, Any]:
    """Moyenne équitable (1 vs 1) sur les K=5 annotateurs humains LEVIR-MCI."""
    k_ann = min(len(g) for g in gt_lists)
    per_k = [compute_single_semantic_metrics([g[k] for g in gt_lists], res) for k in range(k_ann)]
    pooled_lengths = [l for m in per_k for l in m["_lengths"]]
    return {
        "count": per_k[0]["count"],
        "active_count": round(float(np.mean([m["active_count"] for m in per_k])), 1),
        "avg_words": round(float(np.mean([m["avg_words"] for m in per_k])), 2),
        "std_words": round(float(np.mean([m["std_words"] for m in per_k])), 2),
        "median_words": round(float(np.mean([m["median_words"] for m in per_k])), 1),
        "vocab_size": round(float(np.mean([m["vocab_size"] for m in per_k])), 1),
        "distinct_1": round(float(np.mean([m["distinct_1"] for m in per_k])), 4),
        "distinct_2": round(float(np.mean([m["distinct_2"] for m in per_k])), 4),
        "unique_active_pct": round(float(np.mean([m["unique_active_pct"] for m in per_k])), 2),
        "attributes_pct": {k: round(float(np.mean([m["attributes_pct"][k] for m in per_k])), 2) for k in ATTR_KEYS},
        "taxonomy_l1": {s: round(float(np.mean([m["taxonomy_l1"][s] for m in per_k])), 1) for s in res["super_map"].keys()},
        "taxonomy_l2": {f: round(float(np.mean([m["taxonomy_l2"][f] for m in per_k])), 1) for f in res["fine_map"].keys()},
        "num_distinct_fine_classes": round(float(np.mean([m["num_distinct_fine_classes"] for m in per_k])), 1),
        "total_fine_classes": len(res["fine_map"]),
        "_lengths": pooled_lengths,
    }


def vendi_score(emb: np.ndarray) -> float:
    """emb: [N, D] L2-normalisé -> nombre effectif de modes sémantiques dans RemoteCLIP."""
    cov = (emb.T @ emb) / float(len(emb))  # [D, D]
    eig = np.linalg.eigvalsh(cov)
    eig = eig[eig > 1e-12]
    eig /= eig.sum()
    return float(np.exp(-np.sum(eig * np.log(eig))))


def hyperspherical_uniformity(emb: np.ndarray, t: float = 2.0) -> float:
    """Wang & Isola (ICML 2020) Uniformity loss sur S^{D-1} (plus bas = meilleur spread)."""
    sim = emb @ emb.T  # [N, N]
    n = sim.shape[0]
    tri = sim[np.triu_indices(n, k=1)]  # [N*(N-1)//2]
    sq_dist = np.maximum(2.0 - 2.0 * tri, 0.0)
    return float(np.log(np.mean(np.exp(-t * sq_dist)) + 1e-12))


def frechet_distance(emb_p: np.ndarray, emb_g: np.ndarray) -> float:
    """Fréchet Embedding Distance (FED) entre Pred [N, D] et GT [N, D] dans RemoteCLIP."""
    mu_p, mu_g = emb_p.mean(axis=0), emb_g.mean(axis=0)
    sig_p = np.cov(emb_p, rowvar=False) + np.eye(emb_p.shape[1]) * 1e-6
    sig_g = np.cov(emb_g, rowvar=False) + np.eye(emb_g.shape[1]) * 1e-6
    covmean = linalg.sqrtm(sig_p @ sig_g)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_p - mu_g
    return float(diff @ diff + np.trace(sig_p + sig_g - 2.0 * covmean))


def compute_retrieval_metrics(sim_mat: np.ndarray, ks: Tuple[int, ...] = RETRIEVAL_KS) -> Dict[str, Any]:
    """Text-to-ImagePair Retrieval à partir de sim_mat [N, N] (lignes=captions, colonnes=paires d'images)."""
    diag = np.diag(sim_mat)[:, None]  # [N, 1]
    ranks = 1 + np.sum(sim_mat > diag, axis=1)  # [N], 1-indexed
    recalls = {f"R@{k}": round(float(np.mean(ranks <= k) * 100.0), 2) for k in ks}
    return {
        "recalls_pct": recalls,
        "median_rank": round(float(np.median(ranks)), 1),
        "mean_rank": round(float(np.mean(ranks)), 1),
    }


def spherical_emeans(
    emb: np.ndarray,
    k: int,
    n_epochs: int = 12,
    batch_size: int = 128,
    alpha_max: float = 0.25,
    revive_every: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Spherical e-means sur S^{D-1} (Bessa et al., Meta FAIR, arXiv:2611.09501) :
    - Mini-batch EMA sur les statistiques suffisantes (S_j, N_j) avec cosine decay de alpha
    - Revival des clusters morts (N_j < 0.1 * mean(N)) par split du plus gros cluster
    emb: [N, D] L2-normalisé -> (centroids [K, D], labels [N], inertia float)
    """
    rng = np.random.default_rng(seed)
    n, d = emb.shape
    bs = min(batch_size, n)
    n_steps = max(n_epochs * max(n // bs, 1), 1)
    alpha_min = 0.1 * alpha_max

    # Initialisation sur K points distincts de S^{D-1}
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = emb[init_idx].astype(np.float64, copy=True)                        # [K, D]
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
    s_ema = centroids.copy()                                                       # [K, D]
    n_ema = np.ones(k, dtype=np.float64)                                           # [K]

    step = 0
    for _ in range(n_epochs):
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            xb = emb[perm[start : start + bs]].astype(np.float64, copy=False)      # [B, D]
            if xb.shape[0] == 0:
                continue
            alpha = alpha_min + 0.5 * (alpha_max - alpha_min) * (1.0 + np.cos(np.pi * min(step, n_steps) / n_steps))
            labels_b = np.argmax(xb @ centroids.T, axis=1)                         # [B] (cosine max sur S^{D-1})

            # Statistiques suffisantes du mini-batch (vectorisé)
            nb = np.bincount(labels_b, minlength=k).astype(np.float64)             # [K]
            sb = np.zeros((k, d), dtype=np.float64)                                # [K, D]
            np.add.at(sb, labels_b, xb)

            s_ema = (1.0 - alpha) * s_ema + alpha * sb
            n_ema = (1.0 - alpha) * n_ema + alpha * nb
            active = n_ema > 1e-8
            centroids[active] = s_ema[active] / n_ema[active, None]
            centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)

            # Dead-cluster revival par split du plus gros cluster
            step += 1
            if step % revive_every == 0:
                dead_ids = np.where(n_ema < 0.1 * float(n_ema.mean()))[0]
                for did in dead_ids:
                    big = int(np.argmax(n_ema))
                    if big == did or n_ema[big] <= 1e-8:
                        continue
                    eps = rng.normal(0.0, 1e-3, size=d)
                    c_big = centroids[big]
                    c1 = c_big + eps
                    c2 = c_big - eps
                    c1 /= max(float(np.linalg.norm(c1)), 1e-8)
                    c2 /= max(float(np.linalg.norm(c2)), 1e-8)
                    half_n = 0.5 * n_ema[big]
                    centroids[big], centroids[did] = c1, c2
                    n_ema[big], n_ema[did] = half_n, half_n
                    s_ema[big], s_ema[did] = c1 * half_n, c2 * half_n

    # Assignation finale & inertie sphérique sum_i ||x_i - c_{z_i}||^2
    labels = np.argmax(emb @ centroids.T, axis=1)                                  # [N]
    inertia = float(np.sum((emb - centroids[labels]) ** 2))
    return centroids, labels, inertia


def compute_spherical_elbow(emb: np.ndarray, ks: Tuple[int, ...] = ELBOW_KS) -> Dict[str, Any]:
    """Spherical e-means (arXiv:2611.09501) sur S^{D-1} avec détection automatique du coude k* (Kneedle)."""
    n = emb.shape[0]
    valid_ks = [k for k in ks if 1 < k < n]
    mu = emb.mean(axis=0, keepdims=True)                                           # [1, D]
    mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
    inertia_1 = float(np.sum((emb - mu) ** 2))
    inertias_norm: List[float] = []
    labels_by_k: Dict[int, np.ndarray] = {}

    for k in valid_ks:
        _, lbls, inertia = spherical_emeans(emb, k=k, seed=42)
        inertias_norm.append(float(inertia / max(inertia_1, 1e-12)))
        labels_by_k[k] = lbls

    # Détection du coude k* par distance perpendiculaire max à la corde (x_norm, y_norm)
    x = np.array(valid_ks, dtype=np.float64)
    y = np.array(inertias_norm, dtype=np.float64)
    x_n = (x - x[0]) / max(x[-1] - x[0], 1e-12)
    y_n = (y - y[-1]) / max(y[0] - y[-1], 1e-12)
    elbow_idx = int(np.argmax(1.0 - x_n - y_n))
    k_star = int(valid_ks[elbow_idx])

    counts = np.bincount(labels_by_k[k_star], minlength=k_star).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    probs = probs[probs > 0]
    norm_entropy = float(-np.sum(probs * np.log(probs)) / max(np.log(k_star), 1e-12))

    return {
        "algorithm": "spherical_e-means (Bessa et al., arXiv:2611.09501)",
        "ks": valid_ks,
        "inertia_norm": [round(v, 4) for v in inertias_norm],
        "k_elbow": k_star,
        "cluster_entropy_at_elbow": round(norm_entropy, 4),
    }


def compute_change_area_ratios(chg_rows: List[Dict[str, Any]], images_dir: str) -> Optional[np.ndarray]:
    """Calcule la fraction de pixels changés [0, 1] par image depuis images_dir/label/ (ou label_rgb/)."""
    mask_dir = os.path.join(images_dir, "label")
    if not os.path.isdir(mask_dir):
        mask_dir = os.path.join(images_dir, "label_rgb")
    if not os.path.isdir(mask_dir):
        return None

    ratios: List[float] = []
    for row in chg_rows:
        p = os.path.join(mask_dir, f"{row['id']}.png")
        if not os.path.exists(p):
            return None
        arr = np.asarray(Image.open(p))
        changed = (arr > 0).any(axis=-1) if arr.ndim == 3 else (arr > 0)
        ratios.append(float(changed.mean()))
    return np.array(ratios, dtype=np.float64)  # [N]


def compute_remoteclip_unified_analysis(
    chg_rows: List[Dict[str, Any]],
    images_dir: str,
    clip_model: str,
    remoteclip_ckpt: Optional[str],
    out_dir: str,
    tag: str,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Espace latent unique RemoteCLIP (strict, zéro fallback) :
    - Fig 1 (Attache visuelle) : S_dir Matched vs Mismatched (0-GT) + Cross-Modal Retrieval R@K
    - Fig 2 (Spread texte-only): 1-NN intra-corpus + All-pairs cosine + Spherical K-Means Elbow + UMAP 2D
    """
    if remoteclip_ckpt:
        if not os.path.exists(remoteclip_ckpt):
            raise FileNotFoundError(
                f"[ERREUR FATALE] Checkpoint RemoteCLIP introuvable : '{remoteclip_ckpt}'. "
                f"Passez un chemin valide via --remoteclip_ckpt ou omettez l'argument pour télécharger "
                f"officiellement chendelong/RemoteCLIP (aucun fallback autorisé)."
            )
    else:
        from huggingface_hub import hf_hub_download
        ckpt_filename = f"RemoteCLIP-{clip_model}.pt"
        print(f"  [RemoteCLIP] Téléchargement / cache HF officiel : chendelong/RemoteCLIP/{ckpt_filename} ...")
        remoteclip_ckpt = hf_hub_download(repo_id="chendelong/RemoteCLIP", filename=ckpt_filename)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(clip_model)
    ckpt = torch.load(remoteclip_ckpt, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(clip_model)

    n = len(chg_rows)
    k_ann = min(len(r["gt_captions"]) for r in chg_rows)
    pred_caps = [r["pred_caption"].strip() for r in chg_rows]
    gt_longest = [longest_caption(r["gt_captions"]).strip() for r in chg_rows]

    def encode_texts(txts: List[str]) -> np.ndarray:
        chunks = []
        with torch.no_grad():
            for s in range(0, len(txts), batch_size * 2):
                toks = tokenizer(txts[s : s + batch_size * 2]).to(device)
                ft = model.encode_text(toks)
                ft = ft / ft.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                chunks.append(ft.float().cpu().numpy())
        return np.vstack(chunks)  # [M, D]

    # 1. Encodage des paires d'images (I1, I2) -> transition visuelle d_img [N, D]
    img1_feats, img2_feats = [], []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = chg_rows[start : start + batch_size]
            t1 = torch.stack([preprocess(Image.open(os.path.join(images_dir, "A", f"{r['id']}.png")).convert("RGB")) for r in batch]).to(device)
            t2 = torch.stack([preprocess(Image.open(os.path.join(images_dir, "B", f"{r['id']}.png")).convert("RGB")) for r in batch]).to(device)
            f1 = model.encode_image(t1)
            f2 = model.encode_image(t2)
            f1 = f1 / f1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            f2 = f2 / f2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            img1_feats.append(f1.float().cpu().numpy())
            img2_feats.append(f2.float().cpu().numpy())

    e_i1, e_i2 = np.vstack(img1_feats), np.vstack(img2_feats)                               # [N, D]
    d_img = e_i2 - e_i1
    d_img /= np.maximum(np.linalg.norm(d_img, axis=-1, keepdims=True), 1e-6)                # [N, D]

    # 2. Encodage texte dans RemoteCLIP
    e_nc = encode_texts(["there is no change"])[0:1]                                        # [1, D]
    e_pred = encode_texts(pred_caps)                                                        # [N, D]
    e_gt_vis = encode_texts(gt_longest)                                                     # [N, D]
    e_gt_k = [encode_texts([r["gt_captions"][k].strip() for r in chg_rows]) for k in range(k_ann)]  # K x [N, D]

    # --- AXE 1 : Attache visuelle (Image Pair <-> Text) ---
    d_pred = e_pred - e_nc
    d_pred /= np.maximum(np.linalg.norm(d_pred, axis=-1, keepdims=True), 1e-6)              # [N, D]
    sim_mat_pred = d_pred @ d_img.T                                                         # [N, N]
    s_dir_pred = np.diag(sim_mat_pred)                                                      # [N]
    off_mask = ~np.eye(n, dtype=bool)
    s_dir_mismatch = sim_mat_pred[off_mask]                                                 # [N*(N-1)]

    s_dir_gt_k, ret_gt_k = [], []
    for e_gk in e_gt_k:
        d_gk = e_gk - e_nc
        d_gk /= np.maximum(np.linalg.norm(d_gk, axis=-1, keepdims=True), 1e-6)              # [N, D]
        sim_gk = d_gk @ d_img.T                                                             # [N, N]
        s_dir_gt_k.append(np.diag(sim_gk))
        ret_gt_k.append(compute_retrieval_metrics(sim_gk))

    s_dir_gt = np.mean(s_dir_gt_k, axis=0)                                                  # [N]
    s_dir_margin = float(s_dir_pred.mean() - s_dir_mismatch.mean())
    temp_dir_acc_pred = float(np.mean(s_dir_pred > 0.0) * 100.0)
    temp_dir_acc_gt = float(np.mean(s_dir_gt > 0.0) * 100.0)
    win_rate = float(np.mean(s_dir_pred >= s_dir_gt) * 100.0)

    ret_pred = compute_retrieval_metrics(sim_mat_pred)
    ret_gt = {
        "recalls_pct": {f"R@{k}": round(float(np.mean([r["recalls_pct"][f"R@{k}"] for r in ret_gt_k])), 2) for k in RETRIEVAL_KS},
        "median_rank": round(float(np.mean([r["median_rank"] for r in ret_gt_k])), 1),
        "mean_rank": round(float(np.mean([r["mean_rank"] for r in ret_gt_k])), 1),
    }

    # Stratification S_dir par taille de changement (Petit / Moyen / Grand)
    s_dir_by_size: Dict[str, Any] = {}
    area_ratios = compute_change_area_ratios(chg_rows, images_dir)
    if area_ratios is not None:
        q1, q2 = np.quantile(area_ratios, [1.0 / 3.0, 2.0 / 3.0])
        masks_sz = {
            "small": area_ratios <= q1,
            "medium": (area_ratios > q1) & (area_ratios <= q2),
            "large": area_ratios > q2,
        }
        for lbl, m in masks_sz.items():
            if np.any(m):
                s_dir_by_size[lbl] = {
                    "count": int(m.sum()),
                    "area_pct_mean": round(float(area_ratios[m].mean() * 100.0), 2),
                    "s_dir_pred": round(float(s_dir_pred[m].mean()), 4),
                    "s_dir_gt": round(float(s_dir_gt[m].mean()), 4),
                }

    # --- AXE 2 : Spread & Occupation de S^{D-1} (Texte-only) ---
    g_pred = e_pred @ e_pred.T                                                              # [N, N]
    np.fill_diagonal(g_pred, -np.inf)
    nn1_pred = np.max(g_pred, axis=1)                                                       # [N]
    tri_idx = np.triu_indices(n, k=1)
    allpairs_pred = (e_pred @ e_pred.T)[tri_idx]                                            # [N*(N-1)//2]

    nn1_gt_list, allpairs_gt_list = [], []
    for e_gk in e_gt_k:
        g_k = e_gk @ e_gk.T
        allpairs_gt_list.append(g_k[tri_idx])
        np.fill_diagonal(g_k, -np.inf)
        nn1_gt_list.append(np.max(g_k, axis=1))
    nn1_gt_pooled = np.concatenate(nn1_gt_list)                                             # [K*N]
    allpairs_gt_pooled = np.concatenate(allpairs_gt_list)                                   # [K*N*(N-1)//2]

    vs_pred = vendi_score(e_pred)
    vs_gt = float(np.mean([vendi_score(e) for e in e_gt_k]))
    unif_pred = hyperspherical_uniformity(e_pred)
    unif_gt = float(np.mean([hyperspherical_uniformity(e) for e in e_gt_k]))
    fed = float(np.mean([frechet_distance(e_pred, e) for e in e_gt_k]))

    elbow_pred = compute_spherical_elbow(e_pred)
    elbow_gt = compute_spherical_elbow(e_gt_vis)

    # UMAP 2D (cosine) joint Pred + GT (sans boîtes de centroïdes)
    X_joint = np.vstack([e_gt_vis, e_pred])                                                 # [2N, D]
    coords = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(X_joint)  # [2N, 2]
    c_gt, c_pred = coords[:n], coords[n:]
    umap_trust_pct = float(trustworthiness(X_joint, coords, n_neighbors=15, metric="cosine") * 100.0)

    # === FIGURE 1 : Attache visuelle (S_dir Matched vs Mismatched + Retrieval R@K) ===
    fig1_path = os.path.join(out_dir, f"fig1_visual_grounding_{tag}.png")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=170)

    lo = min(float(s_dir_pred.min()), float(s_dir_gt.min()), float(np.percentile(s_dir_mismatch, 1)))
    hi = max(float(s_dir_pred.max()), float(s_dir_gt.max()), float(np.percentile(s_dir_mismatch, 99)))
    bins = np.linspace(lo, hi, 36)
    ax1.hist(s_dir_mismatch, bins=bins, density=True, alpha=0.35, color="#8C96A5",
             label=f"Pred Mismatched 0-GT (mean={s_dir_mismatch.mean():.3f})")
    ax1.hist(s_dir_gt, bins=bins, density=True, alpha=0.48, color="#4C78A8",
             label=f"LEVIR GT Matched (mean={s_dir_gt.mean():.3f})")
    ax1.hist(s_dir_pred, bins=bins, density=True, alpha=0.55, color="#E45756",
             label=f"Pred Matched (mean={s_dir_pred.mean():.3f})")
    ax1.axvline(s_dir_mismatch.mean(), color="#555E6B", ls=":", lw=1.4)
    ax1.axvline(s_dir_gt.mean(), color="#1f4e79", ls="--", lw=1.6)
    ax1.axvline(s_dir_pred.mean(), color="#9e1c1b", ls="--", lw=1.6)
    ax1.axvline(0.0, color="#111111", ls="-", lw=0.9, alpha=0.45)
    ax1.set_xlabel("Directional RemoteCLIP Score  $S_{\\mathrm{dir}}(I_1, I_2, c)$")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Visual Grounding ($\\Delta S_{{\\mathrm{{dir}}}}$={s_dir_margin:+.3f} | TempDir={temp_dir_acc_pred:.1f}% | Win={win_rate:.1f}%)")
    ax1.legend(frameon=True, fontsize=8.3, loc="upper left")
    ax1.grid(alpha=0.22)

    ks_x = np.arange(len(RETRIEVAL_KS))
    y_pred_r = [ret_pred["recalls_pct"][f"R@{k}"] for k in RETRIEVAL_KS]
    y_gt_r = [ret_gt["recalls_pct"][f"R@{k}"] for k in RETRIEVAL_KS]
    y_rand_r = [100.0 * k / n for k in RETRIEVAL_KS]
    ax2.plot(ks_x, y_pred_r, marker="o", lw=2.2, color="#E45756",
             label=f"Pred {tag} (MedR={ret_pred['median_rank']:.0f}/{n})")
    ax2.plot(ks_x, y_gt_r, marker="s", lw=2.0, color="#4C78A8",
             label=f"LEVIR GT mean 5 (MedR={ret_gt['median_rank']:.0f}/{n})")
    ax2.plot(ks_x, y_rand_r, ls="--", lw=1.4, color="#7F8C8D", label="Random chance")
    for xi, yp, yg in zip(ks_x, y_pred_r, y_gt_r):
        ax2.annotate(f"{yp:.1f}%", (xi, yp), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#9e1c1b")
        ax2.annotate(f"{yg:.1f}%", (xi, yg), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#1f4e79")
    ax2.set_xticks(ks_x)
    ax2.set_xticklabels([f"R@{k}" for k in RETRIEVAL_KS])
    ax2.set_ylabel("Recall (%)")
    ax2.set_ylim(0, max(max(y_pred_r), max(y_gt_r), 10.0) * 1.18)
    ax2.set_title(f"Cross-Modal Change Retrieval  (Text $\\to$ Image Pair, N={n})")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper left")
    ax2.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(fig1_path)
    plt.close(fig)

    # === FIGURE 2 : Spread & Occupation de S^{D-1} (2x2) ===
    fig2_path = os.path.join(out_dir, f"fig2_latent_spread_{tag}.png")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2), dpi=170)
    (ax_nn, ax_ap), (ax_el, ax_um) = axes

    # (0,0) 1-NN Intra-corpus
    bins_nn = np.linspace(min(float(nn1_pred.min()), float(nn1_gt_pooled.min())), 1.0, 34)
    ax_nn.hist(nn1_gt_pooled, bins=bins_nn, density=True, alpha=0.48, color="#4C78A8",
               label=f"LEVIR GT (mean={nn1_gt_pooled.mean():.3f} | Vendi={vs_gt:.1f})")
    ax_nn.hist(nn1_pred, bins=bins_nn, density=True, alpha=0.55, color="#E45756",
               label=f"Pred {tag} (mean={nn1_pred.mean():.3f} | Vendi={vs_pred:.1f})")
    ax_nn.axvline(nn1_gt_pooled.mean(), color="#1f4e79", ls="--", lw=1.5)
    ax_nn.axvline(nn1_pred.mean(), color="#9e1c1b", ls="--", lw=1.5)
    ax_nn.set_xlabel("Intra-Corpus 1-NN Cosine Similarity  $\\max_{j \\neq i} \\langle e_i, e_j \\rangle$")
    ax_nn.set_ylabel("Density")
    ax_nn.set_title(f"Semantic Uniqueness (Uniformity $\\mathcal{{L}}_{{\\mathrm{{unif}}}}$: Pred={unif_pred:.3f} vs GT={unif_gt:.3f})")
    ax_nn.legend(frameon=True, fontsize=8.3, loc="upper left")
    ax_nn.grid(alpha=0.22)

    # (0,1) All-pairs cosine
    lo_ap = min(float(np.percentile(allpairs_pred, 0.5)), float(np.percentile(allpairs_gt_pooled, 0.5)))
    bins_ap = np.linspace(lo_ap, 1.0, 38)
    ax_ap.hist(allpairs_gt_pooled, bins=bins_ap, density=True, alpha=0.48, color="#4C78A8",
               label=f"LEVIR GT (mean={allpairs_gt_pooled.mean():.3f} ± {allpairs_gt_pooled.std():.3f})")
    ax_ap.hist(allpairs_pred, bins=bins_ap, density=True, alpha=0.55, color="#E45756",
               label=f"Pred {tag} (mean={allpairs_pred.mean():.3f} ± {allpairs_pred.std():.3f})")
    ax_ap.axvline(allpairs_gt_pooled.mean(), color="#1f4e79", ls="--", lw=1.5)
    ax_ap.axvline(allpairs_pred.mean(), color="#9e1c1b", ls="--", lw=1.5)
    ax_ap.set_xlabel("All-Pairs Cosine Similarity  $\\langle e_i, e_j \\rangle_{i < j}$")
    ax_ap.set_ylabel("Density")
    ax_ap.set_title("Global Hypersphere Spread (Lower Mean = Wider Coverage)")
    ax_ap.legend(frameon=True, fontsize=8.3, loc="upper left")
    ax_ap.grid(alpha=0.22)

    # (1,0) Spherical e-means Elbow (Bessa et al., arXiv:2611.09501)
    ax_el.plot(elbow_pred["ks"], elbow_pred["inertia_norm"], marker="o", lw=2.1, color="#E45756",
               label=f"Pred {tag} ($k^*$={elbow_pred['k_elbow']}, H={elbow_pred['cluster_entropy_at_elbow']:.2f})")
    ax_el.plot(elbow_gt["ks"], elbow_gt["inertia_norm"], marker="s", lw=2.0, color="#4C78A8",
               label=f"LEVIR GT ($k^*$={elbow_gt['k_elbow']}, H={elbow_gt['cluster_entropy_at_elbow']:.2f})")
    ax_el.axvline(elbow_pred["k_elbow"], color="#9e1c1b", ls="--", lw=1.3, alpha=0.8)
    ax_el.axvline(elbow_gt["k_elbow"], color="#1f4e79", ls=":", lw=1.3, alpha=0.8)
    ax_el.set_xlabel("Number of Spherical e-means Clusters  $k$")
    ax_el.set_ylabel("Normalized Inertia  $I(k) / I(1)$")
    ax_el.set_title("Spherical e-means Elbow Curve (Mode Structure on $\\mathbb{S}^{D-1}$)")
    ax_el.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax_el.grid(alpha=0.22)

    # (1,1) UMAP 2D propre (sans centroïdes)
    ax_um.scatter(c_gt[:, 0], c_gt[:, 1], s=14, alpha=0.35, c="#4C78A8", edgecolors="none", label="LEVIR GT")
    ax_um.scatter(c_pred[:, 0], c_pred[:, 1], s=14, alpha=0.45, c="#E45756", edgecolors="none", label=f"Pred {tag}")
    ax_um.set_xlabel("UMAP 1")
    ax_um.set_ylabel("UMAP 2")
    ax_um.set_title(f"RemoteCLIP Latent Topology (Trust={umap_trust_pct:.1f}% | FED={fed:.3f})")
    ax_um.legend(frameon=True, fontsize=8.5, markerscale=1.8)
    ax_um.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(fig2_path)
    plt.close(fig)

    return {
        "clip_model": clip_model,
        "remoteclip_ckpt": os.path.abspath(remoteclip_ckpt),
        "grounding": {
            "s_dir_pred_mean": round(float(s_dir_pred.mean()), 4),
            "s_dir_mismatch_mean": round(float(s_dir_mismatch.mean()), 4),
            "s_dir_margin_0gt": round(s_dir_margin, 4),
            "s_dir_gt_mean": round(float(s_dir_gt.mean()), 4),
            "win_rate_vs_gt_pct": round(win_rate, 2),
            "temporal_dir_acc_pred_pct": round(temp_dir_acc_pred, 2),
            "temporal_dir_acc_gt_pct": round(temp_dir_acc_gt, 2),
            "retrieval_pred": ret_pred,
            "retrieval_gt_mean5": ret_gt,
            "s_dir_by_change_size": s_dir_by_size,
        },
        "spread": {
            "nn1_pred_mean": round(float(nn1_pred.mean()), 4),
            "nn1_gt_mean": round(float(nn1_gt_pooled.mean()), 4),
            "allpairs_pred_mean": round(float(allpairs_pred.mean()), 4),
            "allpairs_pred_std": round(float(allpairs_pred.std()), 4),
            "allpairs_gt_mean": round(float(allpairs_gt_pooled.mean()), 4),
            "allpairs_gt_std": round(float(allpairs_gt_pooled.std()), 4),
            "vendi_pred": round(vs_pred, 3),
            "vendi_gt": round(vs_gt, 3),
            "vendi_ratio": round(vs_pred / max(vs_gt, 1e-9), 3),
            "uniformity_pred": round(unif_pred, 4),
            "uniformity_gt": round(unif_gt, 4),
            "fed_vs_gt": round(fed, 4),
            "elbow_pred": elbow_pred,
            "elbow_gt": elbow_gt,
            "umap_trustworthiness_pct": round(umap_trust_pct, 2),
        },
        "fig1_visual_grounding_png": fig1_path,
        "fig2_latent_spread_png": fig2_path,
    }


def save_taxonomy_and_richness_figure(
    pred_m: Dict[str, Any],
    gt_m: Dict[str, Any],
    jsd_l1: float,
    out_path: str,
    tag: str,
):
    """Figure 3 (2x2) : Taxonomie L1 + JSD, Classes fines L2 (/25), 5 Attributs, Longueur & Diversité lexicale."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=170)
    (ax_l1, ax_l2), (ax_at, ax_ln) = axes
    h = 0.36

    # (0,0) Taxonomie L1 (7 Super-catégories)
    l1_keys = list(pred_m["taxonomy_l1"].keys())
    p1 = np.array([pred_m["taxonomy_l1"][k] for k in l1_keys], dtype=np.float64)
    g1 = np.array([gt_m["taxonomy_l1"][k] for k in l1_keys], dtype=np.float64)
    p1_pct = 100.0 * p1 / max(p1.sum(), 1e-9)
    g1_pct = 100.0 * g1 / max(g1.sum(), 1e-9)
    y1 = np.arange(len(l1_keys))
    ax_l1.barh(y1 + h / 2, p1_pct[::-1], h, color="#E45756", alpha=0.88, label=f"Pred {tag}")
    ax_l1.barh(y1 - h / 2, g1_pct[::-1], h, color="#4C78A8", alpha=0.88, label="LEVIR GT (mean 5)")
    ax_l1.set_yticks(y1)
    ax_l1.set_yticklabels(l1_keys[::-1], fontsize=9.2)
    ax_l1.set_xlabel("Share of Category Mentions (%)")
    ax_l1.set_title(f"L1 Super-Categories Distribution — $\\mathrm{{JSD}}_2$ = {jsd_l1:.4f}")
    ax_l1.grid(axis="x", alpha=0.25)
    ax_l1.legend(loc="lower right", fontsize=8.5)

    # (0,1) Classes fines L2 (triées par fréquence combinée)
    n_p_act = max(float(pred_m["active_count"]), 1.0)
    n_g_act = max(float(gt_m["active_count"]), 1.0)
    l2_all = list(pred_m["taxonomy_l2"].keys())
    l2_active = [k for k in l2_all if pred_m["taxonomy_l2"][k] > 0 or gt_m["taxonomy_l2"][k] > 0]
    l2_active.sort(key=lambda k: (pred_m["taxonomy_l2"][k] / n_p_act + gt_m["taxonomy_l2"][k] / n_g_act), reverse=True)
    l2_show = l2_active[:20] if len(l2_active) > 20 else l2_active
    p2_pct = [100.0 * pred_m["taxonomy_l2"][k] / n_p_act for k in l2_show][::-1]
    g2_pct = [100.0 * gt_m["taxonomy_l2"][k] / n_g_act for k in l2_show][::-1]
    y2 = np.arange(len(l2_show))
    ax_l2.barh(y2 + h / 2, p2_pct, h, color="#E45756", alpha=0.88, label=f"Pred ({int(pred_m['num_distinct_fine_classes'])}/{pred_m['total_fine_classes']})")
    ax_l2.barh(y2 - h / 2, g2_pct, h, color="#4C78A8", alpha=0.88, label=f"GT ({gt_m['num_distinct_fine_classes']:.1f}/{gt_m['total_fine_classes']})")
    ax_l2.set_yticks(y2)
    ax_l2.set_yticklabels([k.replace("_", " ") for k in l2_show][::-1], fontsize=8.0)
    ax_l2.set_xlabel("Active Captions Mentioning Fine Class (%)")
    ax_l2.set_title(f"L2 Fine Classes ({int(pred_m['num_distinct_fine_classes'])}/{pred_m['total_fine_classes']} Pred vs {gt_m['num_distinct_fine_classes']:.1f}/{gt_m['total_fine_classes']} GT)")
    ax_l2.grid(axis="x", alpha=0.25)
    ax_l2.legend(loc="lower right", fontsize=8.5)

    # (1,0) 5 Attributs descriptifs
    attr_labels = [("Change Verbs", "change_verbs"), ("Colors", "colors"), ("Shapes", "shapes"), ("Quantities", "quantities"), ("Spatial", "spatial")]
    ya = np.arange(len(attr_labels))
    p_attr = [pred_m["attributes_pct"][k] for _, k in attr_labels][::-1]
    g_attr = [gt_m["attributes_pct"][k] for _, k in attr_labels][::-1]
    ax_at.barh(ya + h / 2, p_attr, h, color="#E45756", alpha=0.88, label=f"Pred {tag}")
    ax_at.barh(ya - h / 2, g_attr, h, color="#4C78A8", alpha=0.88, label="LEVIR GT (mean 5)")
    ax_at.set_yticks(ya)
    ax_at.set_yticklabels([lbl for lbl, _ in attr_labels][::-1], fontsize=9.2)
    ax_at.set_xlim(0, 108)
    ax_at.set_xlabel("Active Captions Containing Attribute (%)")
    ax_at.set_title(f"Descriptive Richness (Change Only, N={pred_m['count']})")
    ax_at.grid(axis="x", alpha=0.25)
    ax_at.legend(loc="lower right", fontsize=8.5)

    # (1,1) Longueur des captions + encart diversité lexicale
    p_lens = np.array(pred_m["_lengths"], dtype=np.int32)
    g_lens = np.array(gt_m["_lengths"], dtype=np.int32)
    max_len = int(max(np.percentile(p_lens, 99), np.percentile(g_lens, 99), 20)) + 2
    bins_l = np.arange(0, max_len + 2, 1) - 0.5
    ax_ln.hist(g_lens, bins=bins_l, density=True, alpha=0.48, color="#4C78A8",
               label=f"LEVIR GT (mean={gt_m['avg_words']:.1f} ± {gt_m['std_words']:.1f})")
    ax_ln.hist(p_lens, bins=bins_l, density=True, alpha=0.55, color="#E45756",
               label=f"Pred {tag} (mean={pred_m['avg_words']:.1f} ± {pred_m['std_words']:.1f})")
    ax_ln.axvline(gt_m["avg_words"], color="#1f4e79", ls="--", lw=1.5)
    ax_ln.axvline(pred_m["avg_words"], color="#9e1c1b", ls="--", lw=1.5)
    stats_box = (
        f"Vocab size : {pred_m['vocab_size']} (GT: {gt_m['vocab_size']:.0f})\n"
        f"Distinct-1 : {pred_m['distinct_1']:.4f} (GT: {gt_m['distinct_1']:.4f})\n"
        f"Distinct-2 : {pred_m['distinct_2']:.4f} (GT: {gt_m['distinct_2']:.4f})\n"
        f"Unique (%) : {pred_m['unique_active_pct']:.1f}% (GT: {gt_m['unique_active_pct']:.1f}%)"
    )
    ax_ln.text(
        0.97, 0.70, stats_box, transform=ax_ln.transAxes, ha="right", va="top", fontsize=8.3,
        family="monospace", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_ln.set_xlabel("Caption Length (Words)")
    ax_ln.set_ylabel("Density")
    ax_ln.set_title("Caption Length & Lexical Diversity")
    ax_ln.legend(loc="upper right", fontsize=8.5)
    ax_ln.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def compute_structural_delta_p95(im_a_path: str, im_b_path: str, patch: int = 32) -> float:
    a = np.asarray(Image.open(im_a_path).convert("L"), dtype=np.float32)  # [H, W]
    b = np.asarray(Image.open(im_b_path).convert("L"), dtype=np.float32)  # [H, W]
    a = (a - a.mean()) / (a.std() + 1e-5)
    b = (b - b.mean()) / (b.std() + 1e-5)
    ga = np.hypot(ndimage.sobel(a, axis=0), ndimage.sobel(a, axis=1))
    gb = np.hypot(ndimage.sobel(b, axis=0), ndimage.sobel(b, axis=1))
    h, w = ga.shape
    nh, nw = h // patch, w // patch
    ga_p = ga[: nh * patch, : nw * patch].reshape(nh, patch, nw, patch).transpose(0, 2, 1, 3).reshape(nh * nw, -1)
    gb_p = gb[: nh * patch, : nw * patch].reshape(nh, patch, nw, patch).transpose(0, 2, 1, 3).reshape(nh * nw, -1)
    num = 2.0 * np.sum(ga_p * gb_p, axis=1) + 1e-4
    den = np.sum(ga_p * ga_p, axis=1) + np.sum(gb_p * gb_p, axis=1) + 1e-4
    return float(np.percentile(1.0 - (num / den), 95))


def audit_no_change_hallucinations(nochg_rows: List[Dict[str, Any]], chg_rows: List[Dict[str, Any]], images_dir: str, res: Dict[str, Any]) -> Dict[str, Any]:
    """Axe 4 : Fiabilité sur NO-CHANGE (False Alarm Rate stratifié Saisonnier vs Hors-GT)."""
    n_nc = len(nochg_rows)
    if n_nc == 0:
        return {"count": 0}

    chg_deltas = []
    for row in chg_rows[:300]:
        pa, pb = os.path.join(images_dir, "A", f"{row['id']}.png"), os.path.join(images_dir, "B", f"{row['id']}.png")
        if os.path.exists(pa) and os.path.exists(pb):
            chg_deltas.append(compute_structural_delta_p95(pa, pb))
    tau = float(np.percentile(chg_deltas, 25)) if chg_deltas else 0.35

    correct_nc, false_alarms = 0, []
    for row in nochg_rows:
        pred = row["pred_caption"].strip()
        if is_no_change(pred, res):
            correct_nc += 1
            continue
        pa, pb = os.path.join(images_dir, "A", f"{row['id']}.png"), os.path.join(images_dir, "B", f"{row['id']}.png")
        d_s = compute_structural_delta_p95(pa, pb) if (os.path.exists(pa) and os.path.exists(pb)) else 0.0
        false_alarms.append({"id": row["id"], "delta_struct_p95": round(d_s, 4), "pred_caption": pred})

    seasonal = [x for x in false_alarms if x["delta_struct_p95"] < tau]
    unannot = [x for x in false_alarms if x["delta_struct_p95"] >= tau]
    return {
        "count": n_nc,
        "no_change_recall_pct": round(100.0 * correct_nc / n_nc, 2),
        "false_alarm_rate_pct": round(100.0 * len(false_alarms) / n_nc, 2),
        "structural_threshold_tau": round(tau, 4),
        "likely_seasonal_hallucination_pct": round(100.0 * len(seasonal) / n_nc, 2),
        "possible_unannotated_change_pct": round(100.0 * len(unannot) / n_nc, 2),
    }


def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    parser = argparse.ArgumentParser(description="Analyse sémantique & RemoteCLIP (3 figures PNG + JSON, zéro HTML)")
    parser.add_argument("--predictions_json", default="../output/qwen/v4_specific_vlm/predictions.json")
    parser.add_argument("--images_dir", default="../datasets/LEVIR-MCI/images/test")
    parser.add_argument("--taxonomy_json", default=os.path.join(REPO_ROOT, "resources", "rs_taxonomy.json"))
    parser.add_argument("--remoteclip_ckpt", default=None, help="Chemin local vers RemoteCLIP .pt (si omis : télécharge strictement depuis HF chendelong/RemoteCLIP)")
    parser.add_argument("--clip_model", default="ViT-L-14", help="Architecture RemoteCLIP (ViT-L-14, ViT-B-32, RN50)")
    parser.add_argument("--output_dir", default=None, help="Dossier de sortie (défaut : <dirname(predictions_json)>/semantic_analysis)")
    parser.add_argument("--no_change_cc_th", type=float, default=0.0, help="Gating post-hoc 0-label (calibré sur VAL) : si pred_largest_cc_pct/100 < th, force 'there is no change .' (0 = désactivé)")
    args = parser.parse_args()

    res = load_taxonomy_resources(args.taxonomy_json)
    with open(args.predictions_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Gating post-hoc optionnel sur la plus grande composante connexe P1 (inactif si == 0.0)
    gated_chg, gated_nochg = 0, 0
    if args.no_change_cc_th > 0.0:
        for row in data:
            if "pred_largest_cc_pct" not in row:
                raise KeyError("[ERREUR FATALE] 'pred_largest_cc_pct' absent de predictions.json (relancez evaluator.py à jour).")
            if (float(row["pred_largest_cc_pct"]) / 100.0) < args.no_change_cc_th:
                row["pred_caption"] = "there is no change ."
                if row.get("subset") == "change":
                    gated_chg += 1
                else:
                    gated_nochg += 1

    pred_dir = os.path.dirname(os.path.abspath(args.predictions_json))
    tag = os.path.basename(pred_dir)
    out_dir = args.output_dir if args.output_dir else os.path.join(pred_dir, "semantic_analysis")
    os.makedirs(out_dir, exist_ok=True)

    chg_rows = [x for x in data if x.get("subset") == "change"]
    nochg_rows = [x for x in data if x.get("subset") == "no_change"]

    # Axe 3 : Taxonomie L1/L2, Attributs & Diversité lexicale (Change Only, 1-vs-1 moy. 5 GT)
    chg_pred = compute_single_semantic_metrics([x["pred_caption"] for x in chg_rows], res)
    chg_gt = compute_gt_mean_semantic_metrics([x["gt_captions"] for x in chg_rows], res)
    jsd_l1 = jensen_shannon_divergence(chg_pred["taxonomy_l1"], chg_gt["taxonomy_l1"], list(res["super_map"].keys()))

    fig3_path = os.path.join(out_dir, f"fig3_taxonomy_and_richness_{tag}.png")
    save_taxonomy_and_richness_figure(chg_pred, chg_gt, jsd_l1, fig3_path, tag)

    # Axes 1 & 2 : Espace Latent RemoteCLIP (Grounding + Spread)
    lat = compute_remoteclip_unified_analysis(chg_rows, args.images_dir, args.clip_model, args.remoteclip_ckpt, out_dir, tag)

    # Axe 4 : Audit NO-CHANGE
    nochg_audit = audit_no_change_hallucinations(nochg_rows, chg_rows, args.images_dir, res)

    report = {
        "tag": tag,
        "predictions_json": os.path.abspath(args.predictions_json),
        "output_dir": os.path.abspath(out_dir),
        "gating": {
            "no_change_cc_th": args.no_change_cc_th,
            "gated_change_fn": gated_chg,
            "gated_no_change_tn": gated_nochg,
        },
        "axe1_2_remoteclip": lat,
        "axe3_taxonomy_and_richness": {
            "pred": _strip_private(chg_pred),
            "gt_levir_mean5": _strip_private(chg_gt),
            "taxonomy_l1_jsd2": round(jsd_l1, 4),
            "fig3_taxonomy_and_richness_png": fig3_path,
        },
        "axe4_no_change_audit": nochg_audit,
    }

    g, sp = lat["grounding"], lat["spread"]
    print(f"\n{'='*76}\n  RAPPORT SÉMANTIQUE & REMOTECLIP — {tag} (Change N={len(chg_rows)} | No-Change N={len(nochg_rows)})\n{'='*76}")
    print(f"  [Axe 1 — Attache Visuelle RemoteCLIP ({args.clip_model})]")
    print(f"    S_dir Matched     : Pred={g['s_dir_pred_mean']:.4f} | Mismatched(0-GT)={g['s_dir_mismatch_mean']:.4f} | Delta={g['s_dir_margin_0gt']:+.4f}")
    print(f"    vs LEVIR GT       : GT={g['s_dir_gt_mean']:.4f} | Win-Rate={g['win_rate_vs_gt_pct']:.1f}% | TempDir(>0): Pred={g['temporal_dir_acc_pred_pct']:.1f}% vs GT={g['temporal_dir_acc_gt_pct']:.1f}%")
    rp, rg = g["retrieval_pred"], g["retrieval_gt_mean5"]
    print(f"    Retrieval (T->I)  : Pred R@1={rp['recalls_pct']['R@1']:.1f}% R@5={rp['recalls_pct']['R@5']:.1f}% R@10={rp['recalls_pct']['R@10']:.1f}% (MedR={rp['median_rank']:.0f}) | GT R@10={rg['recalls_pct']['R@10']:.1f}% (MedR={rg['median_rank']:.0f})")
    if g["s_dir_by_change_size"]:
        sz = g["s_dir_by_change_size"]
        parts = [f"{k}({sz[k]['area_pct_mean']:.1f}%): Pred={sz[k]['s_dir_pred']:.3f}/GT={sz[k]['s_dir_gt']:.3f}" for k in ("small", "medium", "large") if k in sz]
        print(f"    S_dir par taille  : " + " | ".join(parts))

    print(f"  [Axe 2 — Spread & Occupation de S^(D-1) (Texte-only RemoteCLIP)]")
    print(f"    1-NN Intra-Corpus : Pred={sp['nn1_pred_mean']:.4f} | GT={sp['nn1_gt_mean']:.4f}  (plus bas = plus unique)")
    print(f"    All-Pairs Cosine  : Pred={sp['allpairs_pred_mean']:.4f} ± {sp['allpairs_pred_std']:.4f} | GT={sp['allpairs_gt_mean']:.4f} ± {sp['allpairs_gt_std']:.4f}")
    print(f"    Vendi / Uniformity: Vendi Pred={sp['vendi_pred']:.2f} vs GT={sp['vendi_gt']:.2f} (ratio={sp['vendi_ratio']:.2f}) | L_unif Pred={sp['uniformity_pred']:.3f} vs GT={sp['uniformity_gt']:.3f}")
    print(f"    e-means Elbow k*  : Pred k*={sp['elbow_pred']['k_elbow']} (H={sp['elbow_pred']['cluster_entropy_at_elbow']:.2f}) | GT k*={sp['elbow_gt']['k_elbow']} (H={sp['elbow_gt']['cluster_entropy_at_elbow']:.2f}) | FED={sp['fed_vs_gt']:.4f} | UMAP Trust={sp['umap_trustworthiness_pct']:.1f}%")

    print(f"  [Axe 3 — Classes Distinctes, Taxonomie & Lexical (JSD_2 L1 = {jsd_l1:.4f})]")
    print(f"    Classes fines L2  : Pred={int(chg_pred['num_distinct_fine_classes'])}/{chg_pred['total_fine_classes']} | GT={chg_gt['num_distinct_fine_classes']:.1f}/{chg_gt['total_fine_classes']}")
    print(f"    Lexical / Length  : Words Pred={chg_pred['avg_words']:.1f}±{chg_pred['std_words']:.1f} (GT={chg_gt['avg_words']:.1f}) | Vocab={chg_pred['vocab_size']} (GT={chg_gt['vocab_size']:.0f}) | Dist-2={chg_pred['distinct_2']:.4f} | Unique={chg_pred['unique_active_pct']:.1f}%")
    for k, lbl in (("change_verbs", "Verbes chg."), ("colors", "Couleurs"), ("shapes", "Formes"), ("quantities", "Quantités"), ("spatial", "Spatial")):
        print(f"    {lbl:<14}    : Pred={chg_pred['attributes_pct'][k]:5.1f}% | LEVIR GT={chg_gt['attributes_pct'][k]:5.1f}%")

    if nochg_audit.get("count", 0) > 0:
        print(f"  [Axe 4 — Fiabilité NO-CHANGE (tau_struct={nochg_audit['structural_threshold_tau']:.3f})]")
        print(f"    No-Change Recall  : {nochg_audit['no_change_recall_pct']:.2f}% | False Alarm: {nochg_audit['false_alarm_rate_pct']:.2f}% (Saisonnier: {nochg_audit['likely_seasonal_hallucination_pct']:.2f}% | Hors-GT: {nochg_audit['possible_unannotated_change_pct']:.2f}%)")

    report_path = os.path.join(out_dir, f"semantic_analysis_{tag}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Fig 1 (Grounding)  : {lat['fig1_visual_grounding_png']}")
    print(f"  Fig 2 (Spread)     : {lat['fig2_latent_spread_png']}")
    print(f"  Fig 3 (Taxonomy)   : {fig3_path}")
    print(f"  Rapport JSON       : {report_path}")


if __name__ == "__main__":
    main()
