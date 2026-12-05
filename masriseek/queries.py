"""Automatic query generation and relevance labels (clitic-tolerant).

Relevance rule (frozen in spec-v1): clip c is relevant to query q = (w1..wn) if the
normalized human transcript of c contains tokens t_i..t_{i+n-1} with
  * t_i == w1, or t_i == proclitic + w1 with proclitic in (و|ف)?(ب|ل|ك)?, or
    t_i == (و|ف)?لل + X when w1 == ال + X;
  * t_{i+j} == w_{j+1} exactly for j >= 1.

Implementation: every clip contributes keys (base(t_i), t_{i+1}, ..., t_{i+n-1}) for all
base forms of t_i, so relevance and document frequency are one dictionary lookup.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .normalize import is_arabic_text, normalize
from .stopwords import FILLERS, is_content, is_stop

PROCLITIC_1 = ("", "و", "ف")
PROCLITIC_2 = ("", "ب", "ل", "ك")


def base_forms(tok: str, min_base_len: int = 3) -> set[str]:
    """All forms ``tok`` can stand for after removing allowed proclitics (tok included)."""
    forms = {tok}
    for p1 in PROCLITIC_1:
        for p2 in PROCLITIC_2:
            pre = p1 + p2
            if pre and tok.startswith(pre) and len(tok) - len(pre) >= min_base_len:
                forms.add(tok[len(pre):])
        pre = p1 + "لل"
        if tok.startswith(pre) and len(tok) - len(pre) >= 2:
            forms.add("ال" + tok[len(pre):])
    return forms


def phrase_in(q_words: Sequence[str], doc_words: Sequence[str]) -> bool:
    """Slow reference check of the relevance rule for a query of any length."""
    n = len(q_words)
    if n == 0 or n > len(doc_words):
        return False
    for i in range(len(doc_words) - n + 1):
        if q_words[0] in base_forms(doc_words[i]) and list(doc_words[i + 1:i + n]) == list(q_words[1:]):
            return True
    return False


@dataclass
class ClipText:
    clip_id: str
    raw: str
    words: list[str] = field(default_factory=list)       # normalized tokens
    raw_words: list[str] = field(default_factory=list)   # raw whitespace tokens
    norm_to_raw: list[int] = field(default_factory=list)  # normalized token -> raw token index

    @classmethod
    def from_raw(cls, clip_id: str, raw: str, level: str = "standard") -> "ClipText":
        raw_words = (raw or "").split()
        words, n2r = [], []
        for j, rw in enumerate(raw_words):
            for w in normalize(rw, level).split():
                words.append(w)
                n2r.append(j)
        return cls(clip_id, raw or "", words, raw_words, n2r)

    def raw_span(self, i: int, n: int) -> str:
        js = self.norm_to_raw[i:i + n]
        return " ".join(self.raw_words[min(js):max(js) + 1]) if js else ""


class PhraseIndex:
    """n-gram keys (first word in base form) -> set of clip ids, for one split."""

    def __init__(self, clips: Iterable[ClipText], max_n: int = 3):
        self.max_n = max_n
        self.clips = {c.clip_id: c for c in clips}
        self.key_clips: dict[tuple, set[str]] = defaultdict(set)
        # occurrences: key -> list of (clip_id, position, exact_first_word)
        self.key_occ: dict[tuple, list[tuple[str, int, bool]]] = defaultdict(list)
        self.vocab: set[str] = set()
        for c in self.clips.values():
            self.vocab.update(c.words)
            for i, tok in enumerate(c.words):
                forms = base_forms(tok)
                for n in range(1, max_n + 1):
                    if i + n > len(c.words):
                        break
                    tail = tuple(c.words[i + 1:i + n])
                    for b in forms:
                        key = (b,) + tail
                        self.key_clips[key].add(c.clip_id)
                        self.key_occ[key].append((c.clip_id, i, b == tok))

    def relevant(self, query: str | Sequence[str]) -> set[str]:
        q = normalize(query).split() if isinstance(query, str) else list(query)
        if not q:
            return set()
        if len(q) <= self.max_n:
            return set(self.key_clips.get(tuple(q), set()))
        return {cid for cid, c in self.clips.items() if phrase_in(q, c.words)}


@dataclass
class QueryConfig:
    min_n: int = 1
    max_n: int = 3
    min_df: int = 1
    max_df: int = 5
    min_content_letters: int = 3
    no_stop_edges: bool = True
    max_anchored_per_clip: int = 3
    length_mix: tuple[float, float, float] = (0.4, 0.4, 0.2)
    target: int = 300
    seed: int = 13
    arabic_only: bool = True
    require_vocab_first_word: bool = True


def _is_candidate(key: tuple, df: int, idx: PhraseIndex, cfg: QueryConfig) -> bool:
    n = len(key)
    if not (cfg.min_n <= n <= cfg.max_n and cfg.min_df <= df <= cfg.max_df):
        return False
    text = " ".join(key)
    if cfg.arabic_only and not is_arabic_text(text):
        return False
    if any(w in FILLERS for w in key):
        return False
    if not any(is_content(w, cfg.min_content_letters) for w in key):
        return False
    if cfg.no_stop_edges and (is_stop(key[0]) or is_stop(key[-1])):
        return False
    if cfg.require_vocab_first_word and key[0] not in idx.vocab:
        return False
    return True


def _is_subphrase(a: tuple, b: tuple) -> bool:
    """True if a is a contiguous sub-sequence of b (or equal)."""
    la, lb = len(a), len(b)
    return la <= lb and any(b[i:i + la] == a for i in range(lb - la + 1))


def generate_queries(clips: Sequence[ClipText], split: str, cfg: QueryConfig | None = None,
                     group_of=lambda cid: cid.split("_")[0], rel_of=None, anchors_of=None) -> list[dict]:
    """Build the automatic query set for one split. Deterministic for a given seed.

    v2 (several references per clip): ``rel_of(key)`` gives the relevant clips under the chosen rule and
    ``anchors_of(key)`` the clips a query may be drawn from; both default to the one-reference rule.
    """
    cfg = cfg or QueryConfig()
    idx = PhraseIndex(clips, max_n=cfg.max_n)
    rel_of = rel_of or (lambda key: idx.key_clips[key])
    anchors_of = anchors_of or rel_of
    rng = random.Random(cfg.seed)
    buckets: dict[int, list[tuple]] = defaultdict(list)
    for key in sorted(idx.key_clips):  # sorted -> deterministic before shuffling
        if _is_candidate(key, len(rel_of(key)), idx, cfg):
            buckets[len(key)].append(key)
    for n in buckets:
        rng.shuffle(buckets[n])

    anchored = Counter()
    chosen_by_clip: dict[str, list[tuple]] = defaultdict(list)
    selected: list[tuple[tuple, str]] = []

    def try_add(key: tuple) -> bool:
        rel = rel_of(key)
        anchors = anchors_of(key)
        if not anchors:
            return False
        for c in rel:
            for s in chosen_by_clip[c]:
                if _is_subphrase(s, key) or _is_subphrase(key, s):
                    return False
        anchor = min(sorted(anchors), key=lambda c: anchored[c])
        if anchored[anchor] >= cfg.max_anchored_per_clip:
            return False
        anchored[anchor] += 1
        for c in rel:
            chosen_by_clip[c].append(key)
        selected.append((key, anchor))
        return True

    targets = {n: round(cfg.target * frac) for n, frac in zip(range(1, 4), cfg.length_mix)}
    leftovers: list[tuple] = []
    for n in range(cfg.min_n, cfg.max_n + 1):
        got = 0
        for key in buckets.get(n, []):
            if got >= targets.get(n, 0):
                leftovers.append(key)
                continue
            if try_add(key):
                got += 1
    for key in leftovers:  # top up if some length bucket ran short
        if len(selected) >= cfg.target:
            break
        try_add(key)

    out = []
    for k, (key, anchor) in enumerate(sorted(selected, key=lambda t: (len(t[0]), t[0]))):
        exact = [(cid, i) for cid, i, ex in idx.key_occ[key] if ex]
        text_raw = idx.clips[exact[0][0]].raw_span(exact[0][1], len(key)) if exact else None
        rel = sorted(rel_of(key))
        out.append({
            "qid": f"{split}-{k:04d}",
            "split": split,
            "text": " ".join(key),
            "text_raw": text_raw,
            "n_words": len(key),
            "relevant": rel,
            "df": len(rel),
            "anchor": anchor,
            "group": group_of(anchor),
            "source": "auto",
        })
    return out


def qrels_from_queries(queries: Iterable[dict]) -> dict[str, set[str]]:
    return {q["qid"]: set(q["relevant"]) for q in queries}
