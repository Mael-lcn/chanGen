import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from changen.eval_func.bleu.bleu import Bleu
from changen.eval_func.cider.cider import Cider
from changen.eval_func.cider.cider_scorer import CiderScorer, cook_refs
from changen.eval_func.rouge.rouge import Rouge

_METEOR_BACKEND_LOGGED = False


def normalize_caption_for_eval(text) -> str:
    """
    Normalisation standard MS COCO / LEVIR-CC (équivalent PTBTokenizer) :
    minuscules, suppression des balises spéciales et de la ponctuation isolée.
    """
    if isinstance(text, list):
        s = " ".join(str(w) for w in text if str(w) not in {"<START>", "<END>", "<NULL>"})
    else:
        s = str(text).replace("<START>", "").replace("<END>", "").replace("<NULL>", "")
    s = s.lower()
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _compute_meteor_exact(hypothesis: str, references: List[str]) -> float:
    """Implémentation analytique exacte de METEOR (Lavie & Agarwal, 2007) sur tokens normalisés."""
    hyp_tokens = hypothesis.split()
    if not hyp_tokens:
        return 0.0

    best_score = 0.0
    for ref in references:
        ref_tokens = ref.split()
        if not ref_tokens:
            continue

        matched_ref = [False] * len(ref_tokens)
        matches: List[Tuple[int, int]] = []
        for i, h_tok in enumerate(hyp_tokens):
            for j, r_tok in enumerate(ref_tokens):
                if not matched_ref[j] and h_tok == r_tok:
                    matched_ref[j] = True
                    matches.append((i, j))
                    break

        m = len(matches)
        if m == 0:
            continue

        p = m / float(len(hyp_tokens))
        r = m / float(len(ref_tokens))
        f_mean = (10.0 * p * r) / (r + 9.0 * p)

        matches.sort(key=lambda x: x[0])
        chunks = 1
        for k in range(1, len(matches)):
            if matches[k][1] != matches[k - 1][1] + 1:
                chunks += 1

        frag_penalty = 0.5 * ((chunks / float(m)) ** 3)
        score = f_mean * (1.0 - frag_penalty)
        if score > best_score:
            best_score = score

    return float(best_score)


def compute_meteor_per_sample(gts: Dict[int, List[str]], res: Dict[int, List[str]]) -> Tuple[float, List[float]]:
    """Calcule METEOR par échantillon (`nltk.translate.meteor_score` avec WordNet si disponible, sinon Lavie & Agarwal)."""
    global _METEOR_BACKEND_LOGGED
    n = len(res)
    use_nltk = False
    try:
        from nltk.translate.meteor_score import meteor_score as nltk_meteor_score
        _ = nltk_meteor_score([["a", "house"]], ["a", "house"])
        use_nltk = True
    except Exception:
        use_nltk = False

    if not _METEOR_BACKEND_LOGGED:
        backend_name = (
            "nltk.translate.meteor_score (WordNet)"
            if use_nltk
            else "exact Lavie & Agarwal (2007) [nltk/wordnet indisponible]"
        )
        print(f"[NLP Eval] METEOR backend actif : {backend_name}")
        _METEOR_BACKEND_LOGGED = True

    if use_nltk:
        scores = [
            float(nltk_meteor_score([r.split() for r in gts[i]], res[i][0].split()))
            for i in range(n)
        ]
    else:
        scores = [_compute_meteor_exact(res[i][0], gts[i]) for i in range(n)]

    return (float(np.mean(scores)) if scores else 0.0), scores


def _compute_cider_with_optional_corpus_idf(
    gts: Dict[int, List[str]],
    res: Dict[int, List[str]],
    cider_idf_refs: Optional[List[List[str]]] = None,
) -> Tuple[float, np.ndarray]:
    if cider_idf_refs is None:
        return Cider().compute_score(gts, res)

    scorer = CiderScorer(n=4, sigma=6.0)
    for i in range(len(res)):
        scorer += (res[i][0], gts[i])

    scorer.document_frequency.clear()
    for refs_c in cider_idf_refs:
        cooked = cook_refs([normalize_caption_for_eval(r) for r in refs_c], n=4)
        for ngram in set(ng for ref in cooked for ng in ref.keys()):
            scorer.document_frequency[ngram] += 1.0

    n_corpus = max(len(cider_idf_refs), 1)
    scorer.ref_len = np.log(float(n_corpus)) if n_corpus > 1 else 1.0

    orig_crefs_len = len(scorer.crefs)
    if n_corpus != orig_crefs_len:
        ref_len_global = scorer.ref_len

        def counts2vec(cnts):
            vec = [{} for _ in range(scorer.n)]
            length = 0
            norm = [0.0 for _ in range(scorer.n)]
            for (ngram, term_freq) in cnts.items():
                df = np.log(max(1.0, scorer.document_frequency[ngram]))
                n_idx = len(ngram) - 1
                w = float(term_freq) * max(0.0, ref_len_global - df)
                vec[n_idx][ngram] = w
                norm[n_idx] += w * w
                if n_idx == 1:
                    length += term_freq
            return vec, [np.sqrt(v) for v in norm], length

        def sim(vec_h, vec_r, norm_h, norm_r, len_h, len_r):
            delta = float(len_h - len_r)
            val = np.zeros(scorer.n, dtype=np.float64)
            for n_idx in range(scorer.n):
                for ng, c_h in vec_h[n_idx].items():
                    c_r = vec_r[n_idx].get(ng, 0.0)
                    if c_r > 0.0:
                        val[n_idx] += min(c_h, c_r) * c_r
                if norm_h[n_idx] != 0.0 and norm_r[n_idx] != 0.0:
                    val[n_idx] /= (norm_h[n_idx] * norm_r[n_idx])
                val[n_idx] *= np.exp(-(delta ** 2) / (2.0 * scorer.sigma ** 2))
            return val

        scores = []
        for test_c, refs_c in zip(scorer.ctest, scorer.crefs):
            vec_h, norm_h, len_h = counts2vec(test_c)
            sc = np.zeros(scorer.n, dtype=np.float64)
            for ref_c in refs_c:
                vec_r, norm_r, len_r = counts2vec(ref_c)
                sc += sim(vec_h, vec_r, norm_h, norm_r, len_h, len_r)
            scores.append(float(np.mean(sc) / len(refs_c) * 10.0))
        scores_arr = np.asarray(scores, dtype=np.float64)
        return float(np.mean(scores_arr)), scores_arr

    scores = scorer.compute_cider()
    scores_arr = np.asarray(scores, dtype=np.float64)
    return float(np.mean(scores_arr)), scores_arr


def compute_caption_metrics(
    references: List[List[str]],
    hypotheses: List[str],
    cider_idf_refs: Optional[List[List[str]]] = None,
) -> Dict[str, float]:
    """Calcule BLEU-1..4, ROUGE-L, CIDEr, METEOR et le score composite officiel `S_m*`."""
    if len(hypotheses) == 0:
        raise ValueError("[ERREUR FATALE] Liste d'hypothèses vide passée à compute_caption_metrics.")
    if len(references) != len(hypotheses):
        raise ValueError(
            f"[ERREUR FATALE] Mismatch du nombre d'échantillons NLP : "
            f"{len(references)} références vs {len(hypotheses)} hypothèses."
        )

    gts: Dict[int, List[str]] = {}
    res: Dict[int, List[str]] = {}
    for i in range(len(hypotheses)):
        res[i] = [normalize_caption_for_eval(hypotheses[i])]
        refs_i = references[i]
        if not refs_i or refs_i == ["N/A"]:
            raise ValueError(f"[ERREUR FATALE] Échantillon {i} sans référence GT valide pour le calcul NLP.")
        gts[i] = [normalize_caption_for_eval(r) for r in refs_i]

    results: Dict[str, float] = {}
    score_bleu, _ = Bleu(4).compute_score(gts, res)
    results["Bleu_1"] = float(score_bleu[0])
    results["Bleu_2"] = float(score_bleu[1])
    results["Bleu_3"] = float(score_bleu[2])
    results["Bleu_4"] = float(score_bleu[3])

    score_rouge, _ = Rouge().compute_score(gts, res)
    results["ROUGE_L"] = float(score_rouge)

    score_cider, _ = _compute_cider_with_optional_corpus_idf(gts, res, cider_idf_refs=cider_idf_refs)
    results["CIDEr"] = float(score_cider)

    score_meteor, _ = compute_meteor_per_sample(gts, res)
    results["METEOR"] = float(score_meteor)

    results["S_m*"] = float(
        np.mean([results["Bleu_4"], results["METEOR"], results["ROUGE_L"], results["CIDEr"]])
    )
    return results


def compute_cd_metrics(pred_masks, gt_masks) -> Dict[str, float]:
    """Calcule les métriques de Change Detection binaire (micro-agrégation sur le split)."""
    pred = (np.array(pred_masks) > 0.5).astype(bool)
    gt = (np.array(gt_masks) > 0.5).astype(bool)

    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    tn = np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum()

    iou_change = tp / max(tp + fp + fn, 1)
    iou_nochange = tn / max(tn + fp + fn, 1)
    miou = (iou_change + iou_nochange) / 2.0

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    oa = (tp + tn) / max(tp + tn + fp + fn, 1)

    return {
        "mIoU": float(miou),
        "IoU_change": float(iou_change),
        "IoU_no_change": float(iou_nochange),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "OA": float(oa),
    }
