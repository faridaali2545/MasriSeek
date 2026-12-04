"""Learned Egyptian "mishearing" model: a stochastic edit transducer trained with EM.

Model (Ristad & Yianilos, 1998, "Learning string-edit distance", IEEE TPAMI 20(5)):
a memoryless pair-HMM over edit operations. One probability table delta covers
substitutions/identities (a -> b), deletions (a -> eps), insertions (eps -> b) and a
termination symbol #, and all of them sum to 1. For a human string x (length T) and a
Whisper string y (length V):

    alpha[0, 0] = 1
    alpha[t, v] = delta(x_t -> eps) * alpha[t-1, v]
                + delta(eps -> y_v) * alpha[t, v-1]
                + delta(x_t -> y_v) * alpha[t-1, v-1]
    p(x, y)     = alpha[T, V] * delta(#)

EM (Baum-Welch on the edit lattice) re-estimates delta from expected operation counts.
Everything runs in log space. The row recursion is vectorised with the identity

    alpha[t, v] = C[v] + logcumsumexp_k( base[t, k] - C[k] ),   C[v] = sum_{j<=v} log delta(eps -> y_j)

where base holds the deletion and substitution terms, so a whole row costs a few numpy
calls and a batch of pairs is processed at once.

Search uses the same recursion with a free start and a free end in the hypothesis
(the query may match any substring), either summed ("forward") or maximised ("viterbi").
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

UNK = "\u0000"
NEG = -np.inf
LOG_FLOOR = -1e4  # log-probability used for impossible operations inside the DP


def _logsumexp(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)) + m_safe
    return np.squeeze(out, axis=axis) if axis is not None else out.reshape(())


def _row_recursion(A: np.ndarray, X: np.ndarray, Y: np.ndarray, S: np.ndarray, D: np.ndarray,
                   I: np.ndarray, viterbi: bool, free_start: bool, keep_all: bool):
    """Fill the DP for a batch. A must be (B, T+1, V+1) if keep_all else unused.

    Returns the full lattice (keep_all) or only the last row (B, V+1).
    """
    B, T = X.shape
    V = Y.shape[1]
    # A finite floor instead of -inf keeps the cumulative-sum trick free of (-inf) - (-inf).
    S, D, I = np.maximum(S, LOG_FLOOR), np.maximum(D, LOG_FLOOR), np.maximum(I, LOG_FLOOR)
    insY = I[Y]  # (B, V)
    C = np.concatenate([np.zeros((B, 1)), np.cumsum(insY, axis=1)], axis=1)  # (B, V+1)
    acc = np.maximum.accumulate if viterbi else np.logaddexp.accumulate
    comb = np.maximum if viterbi else np.logaddexp
    # Row 0: free start lets the match begin anywhere; otherwise only insertions reach (0, v).
    prev = np.zeros((B, V + 1)) if free_start else C.copy()
    if keep_all:
        A[:, 0, :] = prev
    for t in range(1, T + 1):
        xt = X[:, t - 1]
        base = prev + D[xt][:, None]
        base[:, 1:] = comb(base[:, 1:], prev[:, :-1] + S[xt[:, None], Y])
        cur = C + acc(base - C, axis=1)
        if keep_all:
            A[:, t, :] = cur
        prev = cur
    return A if keep_all else prev


@dataclass
class EMStep:
    iteration: int
    train_ll_per_char: float
    dev_ll_per_char: float | None
    train_pairs: int


class EditModel:
    """Stochastic edit transducer over characters. Index 0 is the unknown symbol."""

    def __init__(self, alphabet: Sequence[str], log_sub: np.ndarray, log_del: np.ndarray,
                 log_ins: np.ndarray, log_term: float, normalized: bool = True):
        self.alphabet = list(alphabet)
        if not self.alphabet or self.alphabet[0] != UNK:
            raise ValueError("alphabet[0] must be the UNK symbol")
        self.index = {c: i for i, c in enumerate(self.alphabet)}
        self.S = np.asarray(log_sub, dtype=np.float64)
        self.D = np.asarray(log_del, dtype=np.float64)
        self.I = np.asarray(log_ins, dtype=np.float64)
        self.term = float(log_term)
        self.normalized = normalized
        K = len(self.alphabet)
        assert self.S.shape == (K, K) and self.D.shape == (K,) and self.I.shape == (K,)

    # ---------- construction ----------
    @staticmethod
    def build_alphabet(pairs: Iterable[tuple[str, str]]) -> list[str]:
        chars = set()
        for x, y in pairs:
            chars.update(x)
            chars.update(y)
        chars.discard(UNK)
        return [UNK] + sorted(chars)

    @classmethod
    def from_costs(cls, alphabet: Sequence[str], match: float = 0.0, sub: float = -1.0,
                   ins: float = -1.0, dele: float = -1.0) -> "EditModel":
        """Hand-set log-weights (not probabilities). S1-U uses match=0 and -1 for edits."""
        K = len(alphabet)
        S = np.full((K, K), sub, dtype=np.float64)
        np.fill_diagonal(S, match)
        return cls(alphabet, S, np.full(K, dele), np.full(K, ins), 0.0, normalized=False)

    @classmethod
    def init_flat(cls, pairs: Iterable[tuple[str, str]], alphabet: Sequence[str] | None = None,
                  identity_share: float = 0.5) -> "EditModel":
        """Uninformed start: ``identity_share`` of the mass on identities (spread by character
        frequency), the rest spread evenly over all other operations. EM then learns everything,
        which gives a full, honest training curve."""
        pairs = list(pairs)
        alphabet = list(alphabet) if alphabet else cls.build_alphabet(pairs)
        idx = {c: i for i, c in enumerate(alphabet)}
        K = len(alphabet)
        freq = np.ones(K)
        for x, _ in pairs:
            for ch in x:
                freq[idx.get(ch, 0)] += 1
        n_other = K * K - K + 2 * K + 1
        other = (1 - identity_share) / n_other
        S = np.full((K, K), other)
        np.fill_diagonal(S, identity_share * freq / freq.sum())
        return cls(alphabet, np.log(S), np.log(np.full(K, other)), np.log(np.full(K, other)), math.log(other))

    @classmethod
    def init_from_pairs(cls, pairs: Iterable[tuple[str, str]], alphabet: Sequence[str] | None = None,
                        smoothing: float = 0.1) -> "EditModel":
        """Informed start from hard counts of unit-cost Levenshtein alignments ("Viterbi init")."""
        from .align import align
        pairs = list(pairs)
        alphabet = list(alphabet) if alphabet else cls.build_alphabet(pairs)
        idx = {c: i for i, c in enumerate(alphabet)}
        K = len(alphabet)
        sub = np.zeros((K, K))
        de = np.zeros(K)
        ins = np.zeros(K)
        for x, y in pairs:
            for op, r, h in align(list(x), list(y)):
                if op in ("=", "S"):
                    sub[idx.get(r, 0), idx.get(h, 0)] += 1
                elif op == "D":
                    de[idx.get(r, 0)] += 1
                else:
                    ins[idx.get(h, 0)] += 1
        model = cls(alphabet, np.zeros((K, K)), np.zeros(K), np.zeros(K), 0.0)
        model._mstep(sub, de, ins, float(len(pairs)), smoothing)
        return model

    # ---------- encoding ----------
    def encode(self, s: str) -> np.ndarray:
        return np.fromiter((self.index.get(c, 0) for c in s), dtype=np.int64, count=len(s))

    def _pad(self, seqs: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        lens = np.array([len(s) for s in seqs], dtype=np.int64)
        M = np.zeros((len(seqs), max(int(lens.max()) if len(seqs) else 0, 1)), dtype=np.int64)
        for i, s in enumerate(seqs):
            if s:
                M[i, :len(s)] = self.encode(s)
        return M, lens

    # ---------- likelihood and EM ----------
    def _batches(self, pairs: Sequence[tuple[str, str]], weights: np.ndarray, batch_size: int):
        order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i][0]), len(pairs[i][1])))
        for s in range(0, len(order), batch_size):
            sel = order[s:s + batch_size]
            X, Tx = self._pad([pairs[i][0] for i in sel])
            Y, Vy = self._pad([pairs[i][1] for i in sel])
            yield X, Tx, Y, Vy, weights[sel]

    def _forward_full(self, X, Y):
        B, T = X.shape
        V = Y.shape[1]
        A = np.empty((B, T + 1, V + 1))
        return _row_recursion(A, X, Y, self.S, self.D, self.I, viterbi=False, free_start=False, keep_all=True)

    @staticmethod
    def _reverse(M: np.ndarray, lens: np.ndarray) -> np.ndarray:
        B, L = M.shape
        idx = lens[:, None] - 1 - np.arange(L)[None, :]
        out = M[np.arange(B)[:, None], np.clip(idx, 0, None)]
        return np.where(idx >= 0, out, 0)

    def _estep_batch(self, X, Tx, Y, Vy, w, counts):
        B, T = X.shape
        V = Y.shape[1]
        K = len(self.alphabet)
        A = self._forward_full(X, Y)
        Ar = self._forward_full(self._reverse(X, Tx), self._reverse(Y, Vy))
        bidx = np.arange(B)
        logp = A[bidx, Tx, Vy] + self.term  # (B,)
        ti = Tx[:, None] - np.arange(T + 1)[None, :]
        vi = Vy[:, None] - np.arange(V + 1)[None, :]
        Bt = Ar[bidx[:, None, None], np.clip(ti, 0, None)[:, :, None], np.clip(vi, 0, None)[:, None, :]] + self.term
        valid = (ti >= 0)[:, :, None] & (vi >= 0)[:, None, :]
        Bt = np.where(valid, Bt, NEG)
        lp = logp[:, None, None]
        wb = w[:, None, None]
        with np.errstate(invalid="ignore", over="ignore"):
            # substitutions (t>=1, v>=1)
            e = A[:, :-1, :-1] + self.S[X[:, :, None], Y[:, None, :]] + Bt[:, 1:, 1:] - lp
            post = np.where(np.isfinite(e), np.exp(e), 0.0) * wb
            counts["sub"] += np.bincount((X[:, :, None] * K + Y[:, None, :]).ravel(),
                                         weights=post.ravel(), minlength=K * K).reshape(K, K)
            # deletions (t>=1, v>=0)
            e = A[:, :-1, :] + self.D[X][:, :, None] + Bt[:, 1:, :] - lp
            post = np.where(np.isfinite(e), np.exp(e), 0.0) * wb
            counts["del"] += np.bincount(np.broadcast_to(X[:, :, None], post.shape).ravel(),
                                         weights=post.ravel(), minlength=K)
            # insertions (t>=0, v>=1)
            e = A[:, :, :-1] + self.I[Y][:, None, :] + Bt[:, :, 1:] - lp
            post = np.where(np.isfinite(e), np.exp(e), 0.0) * wb
            counts["ins"] += np.bincount(np.broadcast_to(Y[:, None, :], post.shape).ravel(),
                                         weights=post.ravel(), minlength=K)
        counts["term"] += float(w.sum())
        return float((logp * w).sum())

    def _mstep(self, sub, de, ins, term, smoothing):
        sub = sub + smoothing
        de = de + smoothing
        ins = ins + smoothing
        total = sub.sum() + de.sum() + ins.sum() + term
        with np.errstate(divide="ignore"):
            self.S = np.log(sub / total)
            self.D = np.log(de / total)
            self.I = np.log(ins / total)
            self.term = math.log(term / total) if term > 0 else NEG
        self.normalized = True

    @staticmethod
    def _dedupe(pairs: Iterable[tuple[str, str]]):
        c = Counter((x, y) for x, y in pairs)
        uniq = list(c.keys())
        return uniq, np.array([c[p] for p in uniq], dtype=np.float64)

    def loglik(self, pairs: Iterable[tuple[str, str]], batch_size: int = 256) -> tuple[float, int]:
        """Total log-likelihood (nats) and total characters (|x| + |y|) of the pairs."""
        uniq, w = self._dedupe(pairs)
        if not uniq:
            return 0.0, 0
        total = 0.0
        for X, Tx, Y, Vy, wb in self._batches(uniq, w, batch_size):
            A = self._forward_full(X, Y)
            total += float(((A[np.arange(len(Tx)), Tx, Vy] + self.term) * wb).sum())
        chars = int(sum((len(x) + len(y)) * k for (x, y), k in zip(uniq, w)))
        return total, chars

    def fit(self, train_pairs: Iterable[tuple[str, str]], dev_pairs: Iterable[tuple[str, str]] | None = None,
            n_iter: int = 15, smoothing: float = 0.1, batch_size: int = 256, tol: float = 1e-5,
            callback: Callable[[int, "EditModel", EMStep], None] | None = None) -> list[EMStep]:
        """Run EM. Logs the likelihood of the parameters *before* each update, plus a final row.

        The callback receives the model in the same state as the logged numbers, so a
        caller can compute dev MRR@10 for the training curve.
        """
        uniq, w = self._dedupe(train_pairs)
        dev = list(dev_pairs) if dev_pairs is not None else None
        chars = sum((len(x) + len(y)) * k for (x, y), k in zip(uniq, w))
        history: list[EMStep] = []
        prev = None
        K = len(self.alphabet)
        for it in range(n_iter + 1):
            counts = {"sub": np.zeros((K, K)), "del": np.zeros(K), "ins": np.zeros(K), "term": 0.0}
            ll = 0.0
            for X, Tx, Y, Vy, wb in self._batches(uniq, w, batch_size):
                ll += self._estep_batch(X, Tx, Y, Vy, wb, counts)
            dev_ll = None
            if dev:
                d_ll, d_chars = self.loglik(dev, batch_size)
                dev_ll = d_ll / max(d_chars, 1)
            step = EMStep(it, ll / max(chars, 1), dev_ll, int(w.sum()))
            history.append(step)
            if callback:
                callback(it, self, step)
            if it == n_iter or (prev is not None and abs(step.train_ll_per_char - prev) < tol):
                break
            prev = step.train_ll_per_char
            self._mstep(counts["sub"], counts["del"], counts["ins"], counts["term"], smoothing)
        return history

    # ---------- search-time scoring ----------
    def score(self, query: str, hyps: Sequence[str], viterbi: bool = False, end: str | None = None,
              bucket: int = 512) -> np.ndarray:
        """Log-score of ``query`` matching any substring of each hypothesis.

        forward (default): log sum over start, end and alignments; viterbi: best path.
        ``end`` = "sum" or "max" over end positions (defaults: sum for forward, max for viterbi).
        Empty hypotheses score -inf.
        """
        end = end or ("max" if viterbi else "sum")
        out = np.full(len(hyps), NEG)
        x = self.encode(query)
        if len(x) == 0 or len(hyps) == 0:
            return out
        order = sorted(range(len(hyps)), key=lambda i: len(hyps[i]))
        for s in range(0, len(order), bucket):
            sel = [i for i in order[s:s + bucket] if hyps[i]]
            if not sel:
                continue
            Y, Vy = self._pad([hyps[i] for i in sel])
            X = np.broadcast_to(x, (len(sel), len(x)))
            last = _row_recursion(None, X, Y, self.S, self.D, self.I, viterbi=viterbi,
                                  free_start=True, keep_all=False)
            last = np.where(np.arange(Y.shape[1] + 1)[None, :] <= Vy[:, None], last, NEG)
            vals = last.max(axis=1) if end == "max" else _logsumexp(last, axis=1)
            out[sel] = vals
        return out

    def best_span(self, query: str, hyp: str) -> tuple[float, int, int]:
        """Viterbi substring match with backtrace: (score, start, end) with hyp[start:end] matched."""
        x, y = self.encode(query), self.encode(hyp)
        T, V = len(x), len(y)
        if T == 0 or V == 0:
            return float(NEG), 0, 0
        S, D, I = self.S, self.D, self.I
        A = np.full((T + 1, V + 1), NEG)
        bp = np.zeros((T + 1, V + 1), dtype=np.int8)  # 0 start, 1 del, 2 ins, 3 sub
        A[0, :] = 0.0
        for t in range(1, T + 1):
            A[t, 0] = A[t - 1, 0] + D[x[t - 1]]
            bp[t, 0] = 1
            for v in range(1, V + 1):
                cands = (A[t - 1, v] + D[x[t - 1]], A[t, v - 1] + I[y[v - 1]],
                         A[t - 1, v - 1] + S[x[t - 1], y[v - 1]])
                k = int(np.argmax(cands))
                A[t, v] = cands[k]
                bp[t, v] = k + 1
        v_end = int(np.argmax(A[T]))
        t, v = T, v_end
        while t > 0:
            k = bp[t, v]
            if k == 1:
                t -= 1
            elif k == 2:
                v -= 1
            else:
                t, v = t - 1, v - 1
        return float(A[T, v_end]), v, v_end

    def self_score(self, query: str, viterbi: bool = False) -> float:
        """Score of the query against itself; used to normalise scores across queries."""
        return float(self.score(query, [query], viterbi=viterbi)[0])

    # ---------- inspection and persistence ----------
    def top_confusions(self, k: int = 20, min_count_prob: float = 0.0) -> list[tuple[str, str, float]]:
        """Most likely non-identity rewrites a -> b as P(b | a) (b == '' means deletion)."""
        K = len(self.alphabet)
        rows = []
        for a in range(1, K):
            denom = _logsumexp(np.concatenate([self.S[a], [self.D[a]]]))
            for b in range(1, K):
                if a != b:
                    rows.append((self.alphabet[a], self.alphabet[b], float(np.exp(self.S[a, b] - denom))))
            rows.append((self.alphabet[a], "", float(np.exp(self.D[a] - denom))))
        rows = [r for r in rows if r[2] >= min_count_prob]
        return sorted(rows, key=lambda r: -r[2])[:k]

    def save(self, path: str) -> None:
        np.savez(path, alphabet=np.array(json.dumps(self.alphabet, ensure_ascii=False)),
                 S=self.S, D=self.D, I=self.I, term=np.array(self.term), normalized=np.array(self.normalized))

    @classmethod
    def load(cls, path: str) -> "EditModel":
        z = np.load(path, allow_pickle=False)
        return cls(json.loads(str(z["alphabet"])), z["S"], z["D"], z["I"], float(z["term"]),
                   bool(z["normalized"]))


def forward_reference(model: EditModel, x: str, y: str) -> float:
    """Slow, obviously-correct log p(x, y) for tests."""
    xs, ys = model.encode(x), model.encode(y)
    T, V = len(xs), len(ys)
    A = [[NEG] * (V + 1) for _ in range(T + 1)]
    A[0][0] = 0.0
    for t in range(T + 1):
        for v in range(V + 1):
            if t == 0 and v == 0:
                continue
            terms = []
            if t > 0:
                terms.append(A[t - 1][v] + model.D[xs[t - 1]])
            if v > 0:
                terms.append(A[t][v - 1] + model.I[ys[v - 1]])
            if t > 0 and v > 0:
                terms.append(A[t - 1][v - 1] + model.S[xs[t - 1], ys[v - 1]])
            A[t][v] = float(np.logaddexp.reduce(terms))
    return A[T][V] + model.term
