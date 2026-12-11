"""Demo back end (no UI): B2 keyword search vs MasriSeek on one index, with highlighted spans.

Kept separate from the web server, so the search logic stands on its own.
"""
from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass

from masriseek.editmodel import EditModel
from masriseek.normalize import normalize, normalize_with_map
from masriseek.search import ClipHyps, EditSearcher, FuzzySearcher


@dataclass
class Hit:
    rank: int
    clip_id: str
    score: float
    html: str
    hyp: str = ""                         # the normalized hypothesis the match is in (v2: for the aligner)
    span: tuple[int, int] = (0, 0)        # matched characters of hyp


def highlight(raw: str, norm_span: tuple[int, int]) -> str:
    """Raw hypothesis with the matched span wrapped in <mark>, right-to-left."""
    norm, idx = normalize_with_map(raw)
    s, e = norm_span
    if not norm or e <= s or s >= len(idx):
        return f'<div dir="rtl">{html.escape(raw)}</div>'
    rs, re_ = idx[s], idx[min(e, len(idx)) - 1] + 1
    return (f'<div dir="rtl">{html.escape(raw[:rs])}<mark>{html.escape(raw[rs:re_])}</mark>'
            f'{html.escape(raw[re_:])}</div>')


def match_edits(model: EditModel, query: str, hyp: str) -> list[str]:
    """The learned rewrites on the best substring match (same Viterbi as EditModel.best_span):
    'ث→س' for a substitution, 'ق→∅' when a query letter is missing from the hypothesis, '∅→ه' for an
    extra hypothesis letter. Spaces and identical letters are left out."""
    import numpy as np
    x, y = model.encode(query), model.encode(hyp)
    T, V = len(x), len(y)
    if T == 0 or V == 0:
        return []
    S, D, I = model.S, model.D, model.I
    A = np.full((T + 1, V + 1), -1e30)
    bp = np.zeros((T + 1, V + 1), dtype=np.int8)
    A[0, :] = 0.0
    for t in range(1, T + 1):
        A[t, 0] = A[t - 1, 0] + D[x[t - 1]]
        bp[t, 0] = 1
        for v in range(1, V + 1):
            c = (A[t - 1, v] + D[x[t - 1]], A[t, v - 1] + I[y[v - 1]], A[t - 1, v - 1] + S[x[t - 1], y[v - 1]])
            k = int(np.argmax(c))
            A[t, v], bp[t, v] = c[k], k + 1
    t, v, ops = T, int(np.argmax(A[T])), []
    while t > 0:
        k = bp[t, v]
        if k == 1:
            ops.append(f"{query[t - 1]}→∅")
            t -= 1
        elif k == 2:
            ops.append(f"∅→{hyp[v - 1]}")
            v -= 1
        else:
            if query[t - 1] != hyp[v - 1]:
                ops.append(f"{query[t - 1]}→{hyp[v - 1]}")
            t, v = t - 1, v - 1
    return [o for o in reversed(ops) if " " not in o]


class Engine:
    def __init__(self, index: list[ClipHyps], model: EditModel, b2_params: dict | None = None,
                 n_show: int = 5, fusion: dict | None = None, verifier=None):
        self.index = index
        self.by_id = {c.clip_id: c for c in index}
        self.model = model
        bp = b2_params or {"lam": 0.5, "k1": 1.2, "b": 0.75}
        self.b2 = FuzzySearcher(index, 5, bp["lam"], bp["k1"], bp["b"])
        self.s1 = EditSearcher(model, index, 5, False, "lse", 1.0)
        self.n_show = n_show
        self.fusion = fusion          # dict from models/fusion.json, used only with a verifier
        self.verifier = verifier      # callable(query_norm, query_raw, [(clip_id, s1, best_rank)]) -> {clip_id: delta} or None

    def _hits(self, query_norm: str, items: list[tuple[str, float]], best_rank: dict | None = None) -> list[Hit]:
        out = []
        for r, (cid, score) in enumerate(items[:self.n_show], 1):
            c = self.by_id[cid]
            b = (best_rank or {}).get(cid, 0)
            _, s, e = self.model.best_span(query_norm, c.hyps[b]) if c.hyps else (0, 0, 0)
            raw = c.raws[b] if c.raws else c.hyps[b]
            out.append(Hit(r, cid, float(score), highlight(raw, (s, e)), c.hyps[b] if c.hyps else "", (s, e)))
        return out

    def search(self, query: str) -> dict:
        qn = normalize(query)
        t0 = time.perf_counter()
        b2 = sorted(self.b2.search(qn), key=lambda t: (-t[1], t[0]))
        t1 = time.perf_counter()
        s1 = sorted(self.s1.search(qn), key=lambda t: (-t[1], t[0]))
        best = dict(self.s1.last_best_rank)
        mode = "S1 (fast mode)"
        deltas = None
        if self.verifier is not None and self.fusion is not None:
            top = [(cid, sc, best[cid]) for cid, sc in s1[:20]]
            deltas = self.verifier(qn, query, top)
            if deltas is None:
                mode = "S1 (no verification for this query)"
        if deltas is not None:
            w, mu, sd, fill = (self.fusion[k] for k in ("weights", "mean", "std", "fill"))
            feats = self.fusion["features"]

            def fused(cid, sc, br):
                vals = {"s1": sc, "delta": deltas.get(cid, fill[feats.index("delta")]), "best_hyp_rank": br}
                return sum(w[f] * (vals[f] - mu[i]) / sd[i] for i, f in enumerate(feats))
            head = sorted(((cid, fused(cid, sc, br)) for cid, sc, br in top), key=lambda t: (-t[1], t[0]))
            s1 = head + s1[20:]
            mode = "S2 (with Whisper verification)"
        t2 = time.perf_counter()
        return {"query_norm": qn, "mode": mode,
                "b2": self._hits(qn, b2), "masriseek": self._hits(qn, s1, best),
                "ms_b2": round((t1 - t0) * 1000), "ms_masriseek": round((t2 - t1) * 1000),
                # v2 (trust layer and why-panel): the top 20 each calibrator sees, and the verification
                "b2_top": b2[:20], "masriseek_top": s1[:20], "verified": deltas is not None,
                "deltas": deltas or {}, "best_rank": best}


def load_b2_params(path: str) -> dict | None:
    try:
        return json.load(open(path))["B2-5b"]
    except (OSError, KeyError):
        return None
