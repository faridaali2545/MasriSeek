"""Levenshtein alignment, WER/CER, and error-model training pairs.

``align`` returns the edit operations between a reference and a hypothesis (lists of
characters or words). It uses rapidfuzz's C++ editops when installed and a pure-Python
dynamic programme otherwise; both give a minimum-cost alignment (ties may differ).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

try:  # optional fast path
    from rapidfuzz.distance import Levenshtein as _RFLev
except Exception:  # pragma: no cover - exercised only when rapidfuzz is missing
    _RFLev = None

Op = tuple[str, Hashable | None, Hashable | None]  # ("=", r, h) | ("S", r, h) | ("D", r, None) | ("I", None, h)


def _align_py(ref: Sequence, hyp: Sequence) -> list[Op]:
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            sub = prev[j - 1] + (ri != hyp[j - 1])
            row[j] = min(sub, prev[j] + 1, row[j - 1] + 1)
    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _align_rf(ref: Sequence, hyp: Sequence) -> list[Op]:
    ops: list[Op] = []
    i = j = 0
    for tag, si, dj in _RFLev.editops(ref, hyp).as_list():
        while i < si and j < dj:
            ops.append(("=", ref[i], hyp[j]))
            i, j = i + 1, j + 1
        if tag == "replace":
            ops.append(("S", ref[i], hyp[j]))
            i, j = i + 1, j + 1
        elif tag == "delete":
            ops.append(("D", ref[i], None))
            i += 1
        else:  # insert
            ops.append(("I", None, hyp[j]))
            j += 1
    while i < len(ref) and j < len(hyp):
        ops.append(("=", ref[i], hyp[j]))
        i, j = i + 1, j + 1
    ops.extend(("D", ref[k], None) for k in range(i, len(ref)))
    ops.extend(("I", None, hyp[k]) for k in range(j, len(hyp)))
    return ops


def align(ref: Sequence, hyp: Sequence, fast: bool = True) -> list[Op]:
    """Minimum-edit alignment of two sequences (strings or token lists)."""
    if fast and _RFLev is not None:
        return _align_rf(list(ref), list(hyp))
    return _align_py(list(ref), list(hyp))


@dataclass
class ErrorCounts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    n_ref: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        return self.errors / self.n_ref if self.n_ref else 0.0

    def __iadd__(self, other: "ErrorCounts") -> "ErrorCounts":
        self.sub += other.sub
        self.dele += other.dele
        self.ins += other.ins
        self.n_ref += other.n_ref
        return self


def count_errors(ref: Sequence, hyp: Sequence) -> ErrorCounts:
    c = ErrorCounts(n_ref=len(ref))
    for op, _, _ in align(ref, hyp):
        if op == "S":
            c.sub += 1
        elif op == "D":
            c.dele += 1
        elif op == "I":
            c.ins += 1
    return c


def wer(refs: Sequence[str], hyps: Sequence[str]) -> ErrorCounts:
    """Corpus WER counts over already-normalized strings: sum(S+D+I) / sum(N)."""
    tot = ErrorCounts()
    for r, h in zip(refs, hyps):
        tot += count_errors(r.split(), h.split())
    return tot


def cer(refs: Sequence[str], hyps: Sequence[str], ignore_spaces: bool = False) -> ErrorCounts:
    """Corpus CER counts over already-normalized strings (spaces count unless ignored)."""
    tot = ErrorCounts()
    for r, h in zip(refs, hyps):
        if ignore_spaces:
            r, h = r.replace(" ", ""), h.replace(" ", "")
        tot += count_errors(list(r), list(h))
    return tot


def chunk_pairs(ref: str, hyp: str, max_len: int = 60) -> list[tuple[str, str]]:
    """Cut a (human, Whisper) transcript pair into short aligned pairs for EM.

    Word-align first; each matched word becomes its own pair (w, w), and each maximal
    run of non-matching operations becomes one pair of space-joined word strings (either
    side may be empty). Pairs longer than ``max_len`` characters on either side are
    dropped (they are rare and slow the EM down).
    """
    pairs: list[tuple[str, str]] = []
    run_r: list[str] = []
    run_h: list[str] = []

    def flush():
        if run_r or run_h:
            r, h = " ".join(run_r), " ".join(run_h)
            if len(r) <= max_len and len(h) <= max_len:
                pairs.append((r, h))
            run_r.clear()
            run_h.clear()

    for op, r, h in align(ref.split(), hyp.split()):
        if op == "=":
            flush()
            pairs.append((r, h))
        else:
            if r is not None:
                run_r.append(r)
            if h is not None:
                run_h.append(h)
    flush()
    return pairs
