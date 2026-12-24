#!/usr/bin/env python
# rouge.py
# Longest Common Subsequence (LCS) based ROUGE-L metric.
# Reference: MS COCO Caption Evaluation (Vedantam et al.)

import numpy as np


class Rouge:
    """
    Class for computing ROUGE-L score for a set of candidate sentences.
    Standard implementation conforming to MS COCO Caption evaluation benchmark.
    """
    def __init__(self):
        # Standard beta value for ROUGE-L
        self.beta = 1.2

    def my_lcs(self, string, sub):
        """
        Calculates longest common subsequence for a pair of tokenized strings.
        :param string: list of str : tokens from reference
        :param sub: list of str : tokens from candidate
        :return: length of LCS between string and sub
        """
        n, m = len(string), len(sub)
        if n == 0 or m == 0:
            return 0

        lengths = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n):
            for j in range(m):
                if string[i] == sub[j]:
                    lengths[i + 1][j + 1] = lengths[i][j] + 1
                else:
                    lengths[i + 1][j + 1] = max(lengths[i + 1][j], lengths[i][j + 1])
        return lengths[n][m]

    def calc_score(self, candidate, refs):
        """
        Compute ROUGE-L score given one candidate and references for an image.
        :param candidate: list of str : [candidate_sentence]
        :param refs: list of str : reference sentences
        :return score: float (ROUGE-L score)
        """
        assert len(candidate) == 1, "Candidate must be a list containing 1 string"
        assert len(refs) > 0, "References must be non-empty"

        token_c = candidate[0].split()
        if len(token_c) == 0:
            return 0.0

        prec = []
        rec = []

        for reference in refs:
            token_r = reference.split()
            if len(token_r) == 0:
                continue
            lcs = self.my_lcs(token_r, token_c)
            prec.append(lcs / float(len(token_c)))
            rec.append(lcs / float(len(token_r)))

        if not prec or not rec:
            return 0.0

        prec_max = max(prec)
        rec_max = max(rec)

        if prec_max != 0 and rec_max != 0:
            score = ((1 + self.beta ** 2) * prec_max * rec_max) / float(rec_max + (self.beta ** 2) * prec_max)
        else:
            score = 0.0
        return score

    def compute_score(self, gts, res):
        """
        Computes ROUGE-L score given a set of reference and candidate sentences.
        :param gts: dict of {img_id: [ref_str_1, ref_str_2, ...]}
        :param res: dict of {img_id: [hyp_str]}
        :return: (average_score, scores_list)
        """
        assert sorted(list(gts.keys())) == sorted(list(res.keys())), "Keys mismatch between gts and res"
        imgIds = list(gts.keys())

        score = []
        for img_id in imgIds:
            hypo = res[img_id]
            ref = gts[img_id]

            assert isinstance(hypo, list) and len(hypo) == 1
            assert isinstance(ref, list) and len(ref) > 0

            score.append(self.calc_score(hypo, ref))

        average_score = float(np.mean(score)) if score else 0.0
        return average_score, score

    def method(self):
        return "Rouge"

