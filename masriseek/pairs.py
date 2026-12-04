"""Error-model training pairs: (human transcript, Whisper 1-best) cut into short aligned chunks."""
from __future__ import annotations

import random
from typing import Iterable

from .align import chunk_pairs


def transcript_pairs(manifest: dict[str, dict], nbest: dict[str, dict], clip_ids: Iterable[str],
                     skip_flagged: bool = True) -> list[tuple[str, str]]:
    """Whole-utterance (ref_norm, 1-best text_norm) pairs for the given clips."""
    out = []
    for cid in clip_ids:
        if cid not in manifest or cid not in nbest:
            continue
        rec = nbest[cid]
        if skip_flagged and "known_phrase" in rec.get("flags", []):
            continue
        hyps = sorted(rec["hyps"], key=lambda h: h["rank"])
        if hyps and manifest[cid]["ref_norm"]:
            out.append((manifest[cid]["ref_norm"], hyps[0]["text_norm"]))
    return out


def em_pairs(utterance_pairs: Iterable[tuple[str, str]], max_len: int = 60) -> list[tuple[str, str]]:
    out = []
    for ref, hyp in utterance_pairs:
        out.extend(chunk_pairs(ref, hyp, max_len))
    return out


def char_budget(pairs: list[tuple[str, str]]) -> int:
    return sum(len(x) + len(y) for x, y in pairs)


def subsample_to_budget(pairs: list[tuple[str, str]], budget: int, seed: int = 13) -> list[tuple[str, str]]:
    """Random utterance-level subsample whose character count is closest to ``budget`` (Q3)."""
    rng = random.Random(seed)
    items = list(pairs)
    rng.shuffle(items)
    out, total = [], 0
    for x, y in items:
        c = len(x) + len(y)
        if total + c > budget and total > 0:
            if abs(total + c - budget) < abs(total - budget):
                out.append((x, y))
            break
        out.append((x, y))
        total += c
    return out
