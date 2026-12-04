"""Stage 2: ask Whisper whether the query fits the audio better than its own words.

For a candidate (query q, clip c):
  1. take the hypothesis h of c that contributed most to the stage-1 score;
  2. find the best-matching span of h (Viterbi on normalized text) and map it back to the
     raw hypothesis with normalize_with_map;
  3. splice the raw query into that span: h' = h[:start] + q + h[end:];
  4. score h and h' with Whisper teacher forcing on c's audio.
Features: delta_sum = lp(h') - lp(h); delta_tok = lp(h')/n(h') - lp(h)/n(h);
delta_q = delta_sum / n_tokens(q). Pick one on EG-dev and freeze it.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

from .editmodel import EditModel
from .normalize import normalize_with_map
from .search import ClipHyps


def splice(raw_hyp: str, norm_start: int, norm_end: int, query_raw: str) -> str:
    """Replace the raw characters behind normalized span [norm_start, norm_end) by query_raw."""
    norm, idx = normalize_with_map(raw_hyp)
    if not norm:
        return query_raw
    if norm_end <= norm_start:  # empty span: insert before the normalized position
        pos = idx[norm_start] if norm_start < len(idx) else len(raw_hyp)
        return (raw_hyp[:pos] + " " + query_raw + " " + raw_hyp[pos:]).strip()
    while norm_start < norm_end and norm[norm_start] == " ":
        norm_start += 1
    while norm_end > norm_start and norm[norm_end - 1] == " ":
        norm_end -= 1
    rs, re_ = idx[norm_start], idx[norm_end - 1] + 1
    return raw_hyp[:rs] + query_raw + raw_hyp[re_:]


def plan_candidates(stage1_run: dict[str, list[tuple[str, float]]], queries: dict[str, dict],
                    index: dict[str, ClipHyps], best_rank: dict[tuple[str, str], int],
                    model: EditModel, k: int = 20) -> list[dict]:
    """CPU part: one row per (qid, clip) in the top-k with the text to splice and score."""
    rows = []
    for qid, items in stage1_run.items():
        q = queries[qid]
        q_norm = q["text"]
        q_raw = q.get("text_raw") or q_norm
        rel = set(q.get("relevant", []))
        for rank, (cid, s1) in enumerate(items[:k], 1):
            c = index[cid]
            if not c.hyps:
                continue
            b = min(best_rank.get((qid, cid), 0), len(c.hyps) - 1)
            _, s, e = model.best_span(q_norm, c.hyps[b])
            raw = c.raws[b] if c.raws else c.hyps[b]
            rows.append({"qid": qid, "clip_id": cid, "s1": s1, "s1_rank": rank, "best_hyp_rank": b,
                         "span": [s, e], "hyp_raw": raw, "spliced": splice(raw, s, e, q_raw),
                         "query_raw": q_raw, "label": int(cid in rel)})
    return rows


def score_candidates(rows: list[dict], asr, get_audio: Callable[[str], object],
                     log_every: int = 50) -> list[dict]:
    """GPU part: one encoder pass per clip, then batched teacher-forced scoring."""
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)
    for n, (cid, rs) in enumerate(sorted(by_clip.items()), 1):
        enc = asr.encode(asr.features([get_audio(cid)]))
        originals = sorted({r["hyp_raw"] for r in rs})
        orig_scores = dict(zip(originals, asr.score_texts(enc, originals)))
        spliced_scores = asr.score_texts(enc, [r["spliced"] for r in rs])
        q_tok = {r["query_raw"]: len(asr.tok.encode(" " + r["query_raw"].strip(), add_special_tokens=False))
                 for r in rs}
        for r, (lp_s, n_s) in zip(rs, spliced_scores):
            lp_o, n_o = orig_scores[r["hyp_raw"]]
            r["lp_orig"], r["lp_spliced"] = lp_o, lp_s
            r["delta_sum"] = lp_s - lp_o
            r["delta_tok"] = lp_s / max(n_s, 1) - lp_o / max(n_o, 1)
            r["delta_q"] = (lp_s - lp_o) / max(q_tok[r["query_raw"]], 1)
        if log_every and n % log_every == 0:
            print(f"verified {n}/{len(by_clip)} clips")
    return rows
