"""Significance tests over per-query scores (Smucker, Allan & Carterette, CIKM 2007).

* paired_randomization_test: Fisher's randomization test for paired data. Under H0 the two
  systems are exchangeable per query, so each per-query difference keeps or flips its sign.
* grouped_randomization_test: the same, but all queries of one group (snippet) flip
  together; more conservative when queries from one snippet are correlated.
* bootstrap_ci: percentile CI of the mean difference, resampling queries or groups.
* holm: Holm-Bonferroni adjusted p-values for a family of secondary tests.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _diffs(a: dict[str, float], b: dict[str, float]) -> tuple[list[str], np.ndarray]:
    qids = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError("both systems must be scored on the same queries")
    return qids, np.array([a[q] - b[q] for q in qids], dtype=np.float64)


def paired_randomization_test(a: dict[str, float], b: dict[str, float], n_perm: int = 10_000,
                              seed: int = 0) -> dict:
    """Two-sided test of mean(a - b) = 0. p = (#{|perm| >= |obs|} + 1) / (n_perm + 1)."""
    _, d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(d)))
    perm = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return {"mean_diff": float(obs), "p_value": float(p), "n_queries": int(len(d)), "n_perm": n_perm}


def grouped_randomization_test(a: dict[str, float], b: dict[str, float], groups: dict[str, str],
                               n_perm: int = 10_000, seed: int = 0) -> dict:
    """Like paired_randomization_test, but signs flip per group of queries."""
    qids, d = _diffs(a, b)
    labels = sorted({groups[q] for q in qids})
    gidx = np.array([labels.index(groups[q]) for q in qids])
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(labels)))[:, gidx]
    perm = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return {"mean_diff": float(obs), "p_value": float(p), "n_queries": int(len(d)),
            "n_groups": len(labels), "n_perm": n_perm}


def bootstrap_ci(a: dict[str, float], b: dict[str, float], groups: dict[str, str] | None = None,
                 n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile CI for mean(a - b); resamples groups (cluster bootstrap) when given."""
    qids, d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        stats = d[idx].mean(axis=1)
    else:
        by: dict[str, list[int]] = defaultdict(list)
        for i, q in enumerate(qids):
            by[groups[q]].append(i)
        clusters = [np.array(v) for v in by.values()]
        sums = np.array([d[c].sum() for c in clusters])
        sizes = np.array([len(c) for c in clusters])
        pick = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
        stats = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "alpha": alpha}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out
