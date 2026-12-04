"""Score fusion for S2: a linear model over a few per-(query, clip) features.

Default objective is pairwise logistic loss (linear RankNet): for every query, each relevant
candidate is compared with each non-relevant one, so per-query score offsets cancel and the
model learns to *rank*. ``pairwise=False`` gives plain pointwise logistic regression (ablation).
Trained with SGD on EG-dev only, so every epoch logs train/validation log-loss and
validation MRR@10 (these are training curves for the report).
Only the top-k (default 20) stage-1 candidates are re-ranked; the rest keep their order.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

from .metrics import rr_at_k

DEFAULT_FEATURES = ("s1", "delta", "best_hyp_rank")


def to_matrix(rows: Sequence[dict], features: Sequence[str]) -> np.ndarray:
    return np.array([[float(r[f]) if r.get(f) is not None else np.nan for f in features] for r in rows],
                    dtype=np.float64)


def _mrr(rows: Sequence[dict], scores: np.ndarray, k: int = 10) -> float:
    by: dict[str, list[tuple[float, str, int]]] = {}
    for r, s in zip(rows, scores):
        by.setdefault(r["qid"], []).append((-s, r["clip_id"], int(r["label"])))
    vals = []
    for items in by.values():
        items.sort()
        ranked = [c for _, c, _ in items]
        rel = {c for _, c, l in items if l}
        vals.append(rr_at_k(ranked, rel, k))
    return float(np.mean(vals)) if vals else 0.0


def _pairs(Xs: np.ndarray, rows: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    by: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for i, r in enumerate(rows):
        by[r["qid"]][int(r["label"])].append(i)
    diffs = [Xs[i] - Xs[j] for neg, pos in by.values() for i in pos for j in neg]
    if not diffs:
        return np.zeros((0, Xs.shape[1])), np.zeros(0)
    D = np.array(diffs)
    return np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))]


@dataclass
class Fusion:
    features: tuple[str, ...] = DEFAULT_FEATURES
    epochs: int = 30
    alpha: float = 1e-4
    eta0: float = 0.01
    seed: int = 0
    pairwise: bool = True
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    fill_: np.ndarray | None = None
    clf: SGDClassifier | None = None
    history: list[dict] = field(default_factory=list)

    def _prep(self, rows: Sequence[dict]) -> np.ndarray:
        X = to_matrix(rows, self.features)
        X = np.where(np.isnan(X), self.fill_, X)
        return (X - self.mean_) / self.std_

    def _xy(self, Xs: np.ndarray, rows: Sequence[dict]):
        if self.pairwise:
            return _pairs(Xs, rows)
        return Xs, np.array([int(r["label"]) for r in rows])

    def fit(self, rows: Sequence[dict], val_rows: Sequence[dict] | None = None) -> list[dict]:
        X = to_matrix(rows, self.features)
        fill = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(self.features))
        self.fill_ = np.where(np.isnan(fill), 0.0, fill)
        X = np.where(np.isnan(X), self.fill_, X)
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0) + 1e-9
        Xs = (X - self.mean_) / self.std_
        Xt, yt = self._xy(Xs, rows)
        self.clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=self.alpha, learning_rate="constant",
                                 eta0=self.eta0, random_state=self.seed, fit_intercept=not self.pairwise)
        rng = np.random.default_rng(self.seed)
        Xv = self._prep(val_rows) if val_rows else None
        Xvt, yvt = self._xy(Xv, val_rows) if val_rows else (None, None)
        self.history = []
        for ep in range(1, self.epochs + 1):
            order = rng.permutation(len(yt))
            self.clf.partial_fit(Xt[order], yt[order], classes=np.array([0, 1]))
            rec = {"epoch": ep, "train_logloss": float(log_loss(yt, self.clf.predict_proba(Xt)[:, 1], labels=[0, 1])),
                   "train_mrr@10": _mrr(rows, self.clf.decision_function(Xs))}
            if Xv is not None:
                if len(yvt):
                    rec["val_logloss"] = float(log_loss(yvt, self.clf.predict_proba(Xvt)[:, 1], labels=[0, 1]))
                rec["val_mrr@10"] = _mrr(val_rows, self.clf.decision_function(Xv))
            self.history.append(rec)
        return self.history

    def score(self, rows: Sequence[dict]) -> np.ndarray:
        return self.clf.decision_function(self._prep(rows))

    def weights(self) -> dict[str, float]:
        return dict(zip(self.features, map(float, self.clf.coef_[0])))


def rerank(stage1_run: dict[str, list[tuple[str, float]]], fused: dict[tuple[str, str], float],
           k: int = 20) -> dict[str, list[tuple[str, float]]]:
    """Re-order each query's top-k by fused score; keep the tail in stage-1 order below it."""
    out = {}
    for qid, items in stage1_run.items():
        head = items[:k]
        tail = items[k:]
        head_scored = sorted(((cid, fused.get((qid, cid), -1e9)) for cid, _ in head), key=lambda t: (-t[1], t[0]))
        floor = min((s for _, s in head_scored), default=0.0)
        out[qid] = head_scored + [(cid, floor - 1.0 - i) for i, (cid, _) in enumerate(tail)]
    return out


def grouped_folds(rows: Sequence[dict], groups: dict[str, str], n_folds: int = 5, seed: int = 0):
    """Yield (train_rows, val_rows) with all candidates of one query group in the same fold."""
    labels = sorted({groups[r["qid"]] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(labels)
    fold_of = {g: i % n_folds for i, g in enumerate(labels)}
    for f in range(n_folds):
        tr = [r for r in rows if fold_of[groups[r["qid"]]] != f]
        va = [r for r in rows if fold_of[groups[r["qid"]]] == f]
        yield tr, va
