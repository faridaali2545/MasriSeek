"""Index and all retrieval systems: B0 exact, B1 word BM25, B2 char n-gram BM25 + fuzzy,
S1 learned edit model (and S1-U with uniform costs). Every searcher returns
[(clip_id, score), ...] for one normalized query; ``run_queries`` turns that into a run.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .editmodel import EditModel, _logsumexp

try:
    from rapidfuzz.distance import Levenshtein as _RFLev
    from rapidfuzz.process import cdist as _rf_cdist
except Exception:  # pragma: no cover
    _RFLev = None
    _rf_cdist = None


# ---------------------------------------------------------------- index
@dataclass
class ClipHyps:
    clip_id: str
    hyps: list[str]                 # normalized, unique, best first
    logprobs: list[float]           # total log P(hyp | audio) per hyp (merged for duplicates)
    n_tokens: list[int] = field(default_factory=list)
    raws: list[str] = field(default_factory=list)  # raw text of the first hypothesis behind each entry

    @property
    def confidence(self) -> float:
        """Average log-prob per token of the 1-best (used only to break ties)."""
        if not self.hyps:
            return -1e9
        n = self.n_tokens[0] if self.n_tokens else max(len(self.hyps[0].split()), 1)
        return self.logprobs[0] / max(n, 1)


def build_index(nbest_records: Iterable[dict], n_best: int = 5, dedupe: bool = True) -> list[ClipHyps]:
    """Turn nbest.jsonl records into ClipHyps, merging hypotheses that normalize identically."""
    index = []
    for rec in nbest_records:
        hyps = sorted(rec["hyps"], key=lambda h: h["rank"])[:n_best]
        texts: list[str] = []
        lps: list[float] = []
        ntok: list[int] = []
        raws: list[str] = []
        for h in hyps:
            t = h["text_norm"]
            if dedupe and t in texts:
                k = texts.index(t)
                lps[k] = float(np.logaddexp(lps[k], h["logprob"]))
                continue
            texts.append(t)
            lps.append(float(h["logprob"]))
            ntok.append(int(h.get("n_tokens", 0)))
            raws.append(h.get("text_raw", t))
        index.append(ClipHyps(rec["clip_id"], texts, lps, ntok, raws))
    return index


def index_from_texts(items: Iterable[tuple[str, str]]) -> list[ClipHyps]:
    """Single-'hypothesis' index from (clip_id, normalized text), e.g. human transcripts for O1."""
    return [ClipHyps(cid, [t], [0.0], [max(len(t.split()), 1)], [t]) for cid, t in items]


def _doc_text(c: ClipHyps, n_best: int) -> list[str]:
    return c.hyps[:n_best]


# ---------------------------------------------------------------- B0
class ExactSearcher:
    """B0: whole-word exact phrase match in the 1-best; ties broken by Whisper confidence."""

    def __init__(self, index: Sequence[ClipHyps], n_best: int = 1):
        self.index = index
        self.n_best = n_best
        self.words = [[h.split() for h in _doc_text(c, n_best)] for c in index]

    def search(self, query: str) -> list[tuple[str, float]]:
        q = query.split()
        out = []
        for c, hyps_words in zip(self.index, self.words):
            if any(_contains(hw, q) for hw in hyps_words):
                out.append((c.clip_id, 1.0 + 1e-6 * math.tanh(c.confidence)))
        return out


def _contains(words: Sequence[str], q: Sequence[str]) -> bool:
    n = len(q)
    return any(list(words[i:i + n]) == list(q) for i in range(len(words) - n + 1)) if n else False


# ---------------------------------------------------------------- BM25
def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    s = f" {text} "
    return [s[i:i + n] for n in range(n_min, n_max + 1) for i in range(len(s) - n + 1)]


class BM25:
    """Okapi BM25 with Lucene-style idf. Documents are token lists."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avg = float(self.len.mean()) if self.N else 0.0
        post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for tok, tf in Counter(d).items():
                post[tok].append((i, tf))
        self.post = {t: (np.array([p[0] for p in v]), np.array([p[1] for p in v], dtype=np.float64))
                     for t, v in post.items()}

    def idf(self, tok: str) -> float:
        df = len(self.post[tok][0]) if tok in self.post else 0
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def scores(self, q_tokens: Sequence[str]) -> np.ndarray:
        s = np.zeros(self.N)
        if not self.N:
            return s
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for tok, qtf in Counter(q_tokens).items():
            if tok not in self.post:
                continue
            idx, tf = self.post[tok]
            s[idx] += qtf * self.idf(tok) * tf * (self.k1 + 1) / (tf + norm[idx])
        return s


class BM25Searcher:
    """B1 (tokens='word') or the BM25 half of B2 (tokens='char'). n_best=1 or 5 (hyps concatenated)."""

    def __init__(self, index: Sequence[ClipHyps], tokens: str = "word", n_best: int = 1,
                 k1: float = 1.2, b: float = 0.75, n_min: int = 3, n_max: int = 5):
        self.index = index
        self.tok = (lambda t: t.split()) if tokens == "word" else (lambda t: char_ngrams(t, n_min, n_max))
        docs = [[tok for h in _doc_text(c, n_best) for tok in self.tok(h)] for c in index]
        self.bm25 = BM25(docs, k1, b)

    def raw_scores(self, query: str) -> np.ndarray:
        return self.bm25.scores(self.tok(query))

    def search(self, query: str) -> list[tuple[str, float]]:
        s = self.raw_scores(query)
        return [(c.clip_id, float(v)) for c, v in zip(self.index, s) if v > 0]


# ---------------------------------------------------------------- fuzzy token similarity
def _norm_sim_py(a: str, b: str) -> float:
    from .align import _align_py
    if not a and not b:
        return 1.0
    dist = sum(op != "=" for op, _, _ in _align_py(list(a), list(b)))
    return 1.0 - dist / max(len(a), len(b))


class FuzzyTokens:
    """For each query word, the best normalized Levenshtein similarity to any word of a doc."""

    def __init__(self, index: Sequence[ClipHyps], n_best: int = 1):
        vocab: dict[str, int] = {}
        flat: list[int] = []
        starts: list[int] = []
        for c in index:
            starts.append(len(flat))
            ids = {vocab.setdefault(w, len(vocab)) for h in _doc_text(c, n_best) for w in h.split()}
            flat.extend(sorted(ids) or [-1])
        self.vocab = list(vocab)
        self.flat = np.array(flat)
        self.starts = np.array(starts)

    def word_sims(self, w: str) -> np.ndarray:
        if _rf_cdist is not None:
            return _rf_cdist([w], self.vocab, scorer=_RFLev.normalized_similarity)[0].astype(np.float64)
        return np.array([_norm_sim_py(w, v) for v in self.vocab])

    def scores(self, query: str) -> np.ndarray:
        q = query.split()
        if not q:
            return np.zeros(len(self.starts))
        total = np.zeros(len(self.starts))
        for w in q:
            sims = np.append(self.word_sims(w), 0.0)  # index -1 -> 0 for empty docs
            per_doc = np.maximum.reduceat(sims[self.flat], self.starts)
            total += per_doc
        return total / len(q)


class FuzzySearcher:
    """B2: max-normalized char 3-5-gram BM25 + lam * mean best fuzzy token similarity."""

    def __init__(self, index: Sequence[ClipHyps], n_best: int = 1, lam: float = 0.5,
                 k1: float = 1.2, b: float = 0.75, min_sim: float = 0.0):
        self.index = index
        self.lam = lam
        self.min_sim = min_sim
        self.bm25 = BM25Searcher(index, "char", n_best, k1, b)
        self.fuzzy = FuzzyTokens(index, n_best)

    def search(self, query: str) -> list[tuple[str, float]]:
        s = self.bm25.raw_scores(query)
        top = s.max() if len(s) else 0.0
        s = s / top if top > 0 else s
        f = self.fuzzy.scores(query)
        f = np.where(f >= self.min_sim, f, 0.0)
        total = s + self.lam * f
        return [(c.clip_id, float(v)) for c, v in zip(self.index, total) if v > 0]


# ---------------------------------------------------------------- S1
class EditSearcher:
    """S1 (EM model) / S1-U (EditModel.from_costs). Combines a clip's hypotheses by
    'max' or by 'lse' = log sum_k w_k exp(score_k), with w = softmax(logprob / tau)."""

    def __init__(self, model: EditModel, index: Sequence[ClipHyps], n_best: int = 5,
                 viterbi: bool = False, combine: str = "lse", tau: float = 1.0, normalize: bool = True):
        self.model, self.index = model, index
        self.viterbi, self.combine, self.tau, self.normalize = viterbi, combine, tau, normalize
        self.flat: list[str] = []
        logw: list[float] = []
        self.groups: list[tuple[int, int, int]] = []  # (clip position, start, end) in self.flat
        for ci, c in enumerate(index):
            hyps = c.hyps[:n_best]
            if not hyps:
                continue
            lps = np.array(c.logprobs[:len(hyps)], dtype=np.float64) / tau
            lw = lps - _logsumexp(lps)
            start = len(self.flat)
            self.flat.extend(hyps)
            logw.extend(float(w) for w in lw)
            self.groups.append((ci, start, len(self.flat)))
        self.logw_arr = np.array(logw)
        self.starts = np.array([g[1] for g in self.groups], dtype=np.int64)
        self.clip_pos = np.array([g[0] for g in self.groups], dtype=np.int64)
        self.last_best_rank: dict[str, int] = {}

    def clip_scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-clip score and the rank (0-based) of the hypothesis that contributed most."""
        n = len(self.index)
        out = np.full(n, -np.inf)
        best = np.zeros(n, dtype=np.int64)
        if not self.flat:
            return out, best
        s = self.model.score(query, self.flat, viterbi=self.viterbi)
        # lse = log sum_k w_k p(q | h_k): combine raw log-scores, normalise only afterwards
        contrib = s + (self.logw_arr if self.combine == "lse" else 0.0)
        reduce = np.maximum if self.combine == "max" else np.logaddexp
        with np.errstate(invalid="ignore"):
            out[self.clip_pos] = reduce.reduceat(contrib, self.starts)
        for ci, start, end in self.groups:
            best[ci] = int(np.argmax(contrib[start:end]))
        if self.normalize and len(query):
            out = out / len(query)  # per query character, comparable across queries for fusion
        return out, best

    def search(self, query: str) -> list[tuple[str, float]]:
        s, best = self.clip_scores(query)
        self.last_best_rank = {c.clip_id: int(b) for c, b in zip(self.index, best)}
        return [(c.clip_id, float(v)) for c, v in zip(self.index, s) if np.isfinite(v)]


# ---------------------------------------------------------------- runs
def run_queries(searcher, queries: Iterable[dict], depth: int = 100,
                text_key: str = "text") -> dict[str, list[tuple[str, float]]]:
    run = {}
    for q in queries:
        items = searcher.search(q[text_key])
        run[q["qid"]] = sorted(items, key=lambda t: (-t[1], t[0]))[:depth]
    return run
