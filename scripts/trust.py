"""v2 trust layer: candidate lists and score features shared by 17_calibrate.py and 18_detect.py."""
import json

import numpy as np
from common import CFG, p, queries

from masriseek.calibrate import from_dict, posterior
from masriseek.fusion import Fusion, grouped_folds
from masriseek.io import read_jsonl, read_run

TOP = 20


def s2_candidates(split: str, oof: bool) -> list[tuple[str, str, float]]:
    """(qid, clip_id, fused score) for S2's verified top 20 of every query."""
    rows = read_jsonl(p("cache", "verify", f"{split}.jsonl"))
    for r in rows:
        r["delta"] = r.get(CFG["verify"]["feature"])
    fc = CFG["fusion"]
    feats = tuple(fc["features"])
    scores = np.zeros(len(rows))
    if oof:
        groups = {q["qid"]: q["group"] for q in queries(split)}
        index = {id(r): i for i, r in enumerate(rows)}
        for tr, va in grouped_folds(rows, groups, fc["folds"], CFG["seed"]):
            f = Fusion(feats, fc["epochs"], fc["alpha"], fc["eta0"], CFG["seed"], fc.get("pairwise", True))
            f.fit(tr)
            scores[[index[id(r)] for r in va]] = f.score(va)
    else:
        fz = json.loads(p("models", "fusion.json").read_text())
        X = np.array([[r[f] if r.get(f) is not None else np.nan for f in fz["features"]] for r in rows], float)
        X = np.where(np.isnan(X), fz["fill"], X)
        Xs = (X - np.array(fz["mean"])) / np.array(fz["std"])
        scores = Xs @ np.array([fz["weights"][f] for f in fz["features"]]) + fz["intercept"]
    return [(r["qid"], r["clip_id"], float(s)) for r, s in zip(rows, scores)]


def run_candidates(split: str, system: str) -> list[tuple[str, str, float]]:
    return [(q, c, s) for q, items in read_run(p("runs", split, f"{system}.tsv")).items() for c, s in items[:TOP]]


def table(cands, rel, qlen):
    """Arrays per candidate: query id, score features, label.

    Fused and fuzzy scores are comparable inside a query but not across queries (their level moves with
    query length), so besides the raw score each candidate gets its within-query log-softmax and its gap
    to the query's best candidate, plus the query's length in characters.
    """
    q = np.array([c[0] for c in cands])
    raw = np.array([c[2] for c in cands])
    lsm, gap = np.zeros(len(raw)), np.zeros(len(raw))
    for qid in np.unique(q):
        m = q == qid
        x = raw[m]
        lsm[m] = x - np.logaddexp.reduce(x)
        gap[m] = x - x.max()
    feats = {"score": raw, "lsm": lsm, "gap": gap, "loglen": np.log([qlen[c[0]] for c in cands])}
    y = np.array([c[1] in rel.get(c[0], set()) for c in cands])
    return q, feats, y


def by_query(q, clips, probs):
    out = {}
    for qid, cid, pr in zip(q, clips, probs):
        out.setdefault(qid, []).append((cid, float(pr)))
    return {k: sorted(v, key=lambda t: -t[1]) for k, v in out.items()}


def absent_name(split: str) -> str:
    corpus, sp = split.split("_", 1)
    return f"{corpus}_absent_{sp}"


def absent_candidates(split: str, system: str):
    """The system's top 20 for the absent queries of ``split``'s index, or None before they are run."""
    name = absent_name(split)
    if system == "S2":
        if not p("cache", "verify", f"{name}.jsonl").exists():
            return None
        return s2_candidates(name, oof=False)  # absent queries never trained the fusion
    return run_candidates(name, system) if p("runs", name, f"{system}.tsv").exists() else None


def columns(F, cols):
    X = np.column_stack([F[c] for c in cols])
    return X[:, 0] if X.shape[1] == 1 else X


def probabilities(cands, rel, qtexts, cal):
    qlen = {q: max(len(t.replace(" ", "")), 1) for q, t in qtexts.items()}
    q, F, y = table(cands, rel, qlen)
    prob = posterior(from_dict(cal).llr(columns(F, cal["features"])), cal["prior"])
    return by_query(q, np.array([c[1] for c in cands]), prob)


def top1(cands_by_q, qids, rel):
    p1 = [cands_by_q[q][0][1] if q in cands_by_q else 0.0 for q in qids]   # no candidate: p = 0
    ok = [bool(q in cands_by_q and cands_by_q[q][0][0] in rel.get(q, set())) for q in qids]
    return np.array(p1), np.array(ok)
