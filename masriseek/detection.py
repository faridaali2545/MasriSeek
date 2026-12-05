"""v2 trust layer, part 2: decisions per clip (clip-level TWV) and per query (risk against coverage).

Clip-level term-weighted value, one trial per (query, clip), after MATERIAL's AQWV with no time collar:

  TWV(q) = 1 - P_miss(q) - beta * P_FA(q),  P_miss = 1 - hits / N_true,  P_FA = FA / (|C| - N_true)

Only the candidates a system scores (S2: the verified top 20) can be a YES; a relevant clip outside them
is a miss. Queries with N_true = 0 are left out, as in NIST's ATWV. The decision rule is the QST
threshold on calibrated probabilities, so it carries over to an index of any size:

  YES if p >= beta * N / (|C| + (beta - 1) * N),  N = the sum of p over the query's candidates
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

Cands = dict[str, list[tuple[str, float]]]   # qid -> [(clip_id, probability)]


def twv(yes: Iterable[str], rel: set[str], n_clips: int, beta: float = 40.0) -> float | None:
    if not rel:
        return None
    yes = set(yes)
    hits, fa = len(yes & rel), len(yes - rel)
    return 1.0 - (1.0 - hits / len(rel)) - beta * fa / (n_clips - len(rel))


def qst_threshold(probs: Iterable[float], n_clips: int, beta: float = 40.0) -> float:
    n = max(float(sum(probs)), 1e-12)
    return beta * n / (n_clips + (beta - 1) * n)


def atwv(cands: Cands, qrels: dict[str, set[str]], n_clips: int, beta: float = 40.0) -> tuple[float, dict]:
    """Mean TWV with the QST rule, and the per-query values (for paired tests)."""
    per = {}
    for qid, items in cands.items():
        t = qst_threshold([p for _, p in items], n_clips, beta)
        v = twv([c for c, p in items if p >= t], qrels.get(qid, set()), n_clips, beta)
        if v is not None:
            per[qid] = v
    return float(np.mean(list(per.values()))), per


def _twv_grid(cands: Cands, qrels: dict[str, set[str]], n_clips: int, beta: float, grid: np.ndarray):
    """TWV of every query at every global threshold in ``grid`` (rows: queries with N_true > 0)."""
    rows = []
    for qid, items in cands.items():
        rel = qrels.get(qid, set())
        if not rel:
            continue
        p = np.array([s for _, s in items])
        r = np.array([c in rel for c, _ in items])
        yes = p[None, :] >= grid[:, None]
        hits, fa = (yes & r).sum(1), (yes & ~r).sum(1)
        rows.append(1.0 - (1.0 - hits / len(rel)) - beta * fa / (n_clips - len(rel)))
    return np.array(rows)


def mtwv_otwv(cands: Cands, qrels: dict[str, set[str]], n_clips: int, beta: float = 40.0) -> dict:
    """MTWV (best single global threshold) and OTWV (best threshold per query, an oracle)."""
    grid = np.unique(np.concatenate([[np.inf]] + [[s for _, s in it] for it in cands.values()]))
    m = _twv_grid(cands, qrels, n_clips, beta, grid)
    by_thr = m.mean(0)
    i = int(np.argmax(by_thr))
    return {"mtwv": float(by_thr[i]), "mtwv_threshold": float(grid[i]), "otwv": float(m.max(1).mean())}


def det_points(cands: Cands, qrels: dict[str, set[str]], n_clips: int, n_points: int = 200) -> dict:
    """Term-weighted DET: mean P_miss against mean P_FA over a grid of global thresholds."""
    allp = np.concatenate([[s for _, s in it] for it in cands.values()])
    grid = np.unique(np.quantile(allp, np.linspace(0, 1, n_points)))
    pm, pf = [], []
    for t in grid:
        ms, fs = [], []
        for qid, items in cands.items():
            rel = qrels.get(qid, set())
            if not rel:
                continue
            yes = {c for c, p in items if p >= t}
            ms.append(1 - len(yes & rel) / len(rel))
            fs.append(len(yes - rel) / (n_clips - len(rel)))
        pm.append(float(np.mean(ms)))
        pf.append(float(np.mean(fs)))
    return {"threshold": grid.tolist(), "p_miss": pm, "p_fa": pf}


def risk_coverage(conf: Iterable[float], loss: Iterable[float]) -> dict:
    """Selective risk against coverage when queries are answered in order of confidence.

    AURC = mean selective risk over coverage levels; E-AURC = AURC minus the oracle's (queries ordered by
    their true loss); AUGRC = mean generalized risk (answered and wrong, over all queries).
    """
    conf, loss = np.asarray(list(conf), float), np.asarray(list(loss), float)
    n = len(conf)
    cov = np.arange(1, n + 1) / n

    def curve(order):
        cum = np.cumsum(loss[order])
        return cum / np.arange(1, n + 1), cum / n

    risk, grisk = curve(np.argsort(-conf, kind="stable"))
    oracle, _ = curve(np.argsort(loss, kind="stable"))
    out = {"aurc": float(risk.mean()), "e_aurc": float(risk.mean() - oracle.mean()),
           "augrc": float(grisk.mean()), "error_all": float(loss.mean())}
    for r in (0.05, 0.10):
        ok = cov[risk <= r]
        out[f"coverage_at_{int(r * 100)}pct_risk"] = float(ok.max()) if len(ok) else 0.0
    out["curve"] = {"coverage": cov.tolist(), "risk": risk.tolist(), "oracle": oracle.tolist()}
    return out
