"""Ranking metrics. One implementation for every system; ranx is only a cross-check.

Conventions (frozen):
  * a run is {qid: [(clip_id, score), ...]}; ties are broken by clip_id (io.sort_run);
  * a query with no retrieved relevant clip in the cut-off scores 0;
  * every query in the qrels counts, even if the run has no line for it;
  * macro-averaging over queries.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .io import Run, sort_run

Qrels = dict[str, set[str]]


def _ranked(run: Run, qid: str) -> list[str]:
    return [cid for cid, _ in run.get(qid, [])]


def rr_at_k(ranked: list[str], rel: set[str], k: int = 10) -> float:
    for i, cid in enumerate(ranked[:k], 1):
        if cid in rel:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], rel: set[str], k: int = 5) -> float:
    return len(set(ranked[:k]) & rel) / len(rel) if rel else 0.0


def precision_at_k(ranked: list[str], rel: set[str], k: int = 5) -> float:
    return len(set(ranked[:k]) & rel) / k


def hit_at_k(ranked: list[str], rel: set[str], k: int = 20) -> float:
    """1 if any relevant clip is in the top k (used for candidate Recall@k of S2's pool)."""
    return float(bool(set(ranked[:k]) & rel))


METRICS: dict[str, Callable[[list[str], set[str]], float]] = {
    "mrr@10": lambda r, g: rr_at_k(r, g, 10),
    "recall@5": lambda r, g: recall_at_k(r, g, 5),
    "precision@5": lambda r, g: precision_at_k(r, g, 5),
    "recall@20": lambda r, g: recall_at_k(r, g, 20),
    "hit@20": lambda r, g: hit_at_k(r, g, 20),
}


def per_query(run: Run, qrels: Qrels, metric: str = "mrr@10") -> dict[str, float]:
    run = sort_run(run)
    fn = METRICS[metric]
    return {qid: fn(_ranked(run, qid), rel) for qid, rel in qrels.items()}


def evaluate(run: Run, qrels: Qrels, metrics=("mrr@10", "recall@5", "precision@5", "recall@20")) -> dict[str, float]:
    out = {}
    for m in metrics:
        vals = list(per_query(run, qrels, m).values())
        out[m] = float(np.mean(vals)) if vals else 0.0
    out["n_queries"] = len(qrels)
    return out


def breakdown(run: Run, qrels: Qrels, groups: dict[str, str], metric: str = "mrr@10") -> dict[str, tuple[float, int]]:
    """Metric per group label (e.g. query length, gender): {label: (mean, n)}."""
    pq = per_query(run, qrels, metric)
    by: dict[str, list[float]] = {}
    for qid, v in pq.items():
        by.setdefault(groups.get(qid, "?"), []).append(v)
    return {g: (float(np.mean(v)), len(v)) for g, v in sorted(by.items())}
