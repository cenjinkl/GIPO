"""stats.py -- nonparametric comparisons and critical-difference computation."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def wilcoxon_pair(a, b):
    """Two-sided Wilcoxon signed-rank test with the matched-pairs rank-biserial effect size."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return 1.0, 0.0
    try:
        stat, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return 1.0, 0.0
    n = len(d)
    # rank-biserial correlation from the signed ranks
    r = stats.rankdata(np.abs(d))
    rp, rn = r[d > 0].sum(), r[d < 0].sum()
    effect = (rp - rn) / (rp + rn) if (rp + rn) > 0 else 0.0
    return float(p), float(effect)


def cliffs_delta(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def friedman(matrix):
    """matrix: (n_datasets, n_methods) -> Friedman statistic and p-value."""
    stat, p = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    return float(stat), float(p)


def average_ranks(matrix):
    """Average rank of each method across datasets (lower is better)."""
    return np.mean(stats.rankdata(-matrix, axis=1), axis=0)


def nemenyi_cd(n_methods, n_datasets, alpha=0.05):
    """Critical difference for the Nemenyi post-hoc test (Demšar, 2006)."""
    # Studentised range statistic q_alpha for an infinite number of groups,
    # retrieved from the standard table via an approximation valid for k <= 20.
    q_table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
               13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458,
               18: 3.489, 19: 3.517, 20: 3.544}
    q = q_table.get(n_methods, 3.6)
    return q * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets))


def rank_matrix_table(scores):
    """scores: dict method -> list over datasets."""
    methods = list(scores)
    mat = np.array([scores[m] for m in methods]).T  # datasets x methods
    ranks = stats.rankdata(-mat, axis=1)
    out = {m: {"mean": float(np.mean(mat[:, j])),
               "std": float(np.std(mat[:, j], ddof=1)) if mat.shape[0] > 1 else 0.0,
               "avg_rank": float(np.mean(ranks[:, j]))}
           for j, m in enumerate(methods)}
    return out, mat
