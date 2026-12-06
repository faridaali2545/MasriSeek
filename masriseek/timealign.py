"""v2 workstream B (L5): where in the clip the match is said, so the demo can play from that second.

The matched span is a character range of the normalized Whisper hypothesis (EditModel.best_span). A
character-level CTC acoustic model (wav2vec2 with an Arabic letter vocabulary) gives frame posteriors;
a CTC Viterbi alignment of the whole hypothesis to the clip gives every character a start and end
frame (20 ms each), and the span's seconds follow. Characters the model's vocabulary lacks are skipped
and take their neighbours' times.

Baseline for the evaluation: the proportional guess, span position in the text x clip duration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALIGN_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
FRAME_S = 0.02   # wav2vec2: one frame per 320 samples at 16 kHz


@dataclass
class CharTimes:
    text: str
    start: np.ndarray   # seconds, one per character of text (spaces included)
    end: np.ndarray

    def span(self, s: int, e: int) -> tuple[float, float]:
        """Seconds of characters s..e-1 (e exclusive), ignoring spaces at the edges."""
        idx = [i for i in range(s, e) if not self.text[i].isspace()] or list(range(s, e))
        return float(self.start[idx[0]]), float(self.end[idx[-1]])


def ctc_viterbi(log_probs: np.ndarray, tokens: list[int], blank: int) -> list[tuple[int, int]]:
    """CTC forced alignment: (first frame, last frame) of every token, in order.

    States interleave blanks: b t1 b t2 ... tN b. A token may follow itself only through a blank.
    """
    T, n = log_probs.shape[0], len(tokens)
    if n == 0:
        return []
    S = 2 * n + 1
    lab = np.full(S, blank)
    lab[1::2] = tokens
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), dtype=np.int8)   # 0 stay, 1 from s-1, 2 from s-2
    dp[0, 0] = log_probs[0, blank]
    if S > 1:
        dp[0, 1] = log_probs[0, lab[1]]
    skip_ok = np.zeros(S, bool)
    skip_ok[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate([[NEG], prev[:-1]])
        c2 = np.where(skip_ok, np.concatenate([[NEG, NEG], prev[:-2]]), NEG)
        stack = np.stack([c0, c1, c2])
        bp[t] = np.argmax(stack, axis=0)
        dp[t] = stack[bp[t], np.arange(S)] + log_probs[t, lab]
    if max(dp[T - 1, S - 1], dp[T - 1, S - 2]) < NEG / 2:   # more tokens than frames: no valid path
        return [(-1, -1)] * n
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= bp[t, s]
    out = []
    for k in range(n):
        frames = np.flatnonzero(path == 2 * k + 1)
        out.append((int(frames[0]), int(frames[-1])) if len(frames) else (-1, -1))
    return out


class Aligner:
    def __init__(self, model_id: str = ALIGN_MODEL, device: str = "cpu"):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.torch = torch
        self.proc = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()
        self.device = device
        vocab = self.proc.tokenizer.get_vocab()
        self.vocab = vocab
        self.blank = self.proc.tokenizer.pad_token_id
        self.space = vocab.get("|", vocab.get(" "))

    def log_probs(self, audio: np.ndarray, sr: int = 16_000) -> np.ndarray:
        x = self.proc(audio, sampling_rate=sr, return_tensors="pt").input_values.to(self.device)
        with self.torch.inference_mode():
            logits = self.model(x).logits[0]
        return self.torch.log_softmax(logits, dim=-1).cpu().numpy()

    def align(self, audio: np.ndarray, text: str, sr: int = 16_000, lp: np.ndarray | None = None) -> CharTimes:
        lp = self.log_probs(audio, sr) if lp is None else lp
        keep, toks = [], []
        for i, ch in enumerate(text):
            tid = self.space if ch.isspace() else self.vocab.get(ch)
            if tid is not None:
                keep.append(i)
                toks.append(tid)
        frames = ctc_viterbi(lp, toks, self.blank)
        start = np.full(len(text), np.nan)
        end = np.full(len(text), np.nan)
        for i, (a, b) in zip(keep, frames):
            if a >= 0:
                start[i], end[i] = a * FRAME_S, (b + 1) * FRAME_S
        idx = np.arange(len(text))
        ok = np.isfinite(start)
        if ok.any():
            start = np.interp(idx, idx[ok], start[ok])
            end = np.interp(idx, idx[ok], end[ok])
        else:  # nothing alignable: fall back to the proportional guess
            dur = len(audio) / sr
            start, end = proportional(text, dur)
        return CharTimes(text, start, end)


def proportional(text: str, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Baseline: characters spread evenly over the clip."""
    n = max(len(text), 1)
    edges = np.linspace(0, duration, n + 1)
    return edges[:-1], edges[1:]


def span_hit(sys_span: tuple[float, float], true_span: tuple[float, float], tol: float = 0.5) -> bool:
    """NIST-style hit: the system span's midpoint lies within tol seconds of the true span."""
    mid = (sys_span[0] + sys_span[1]) / 2
    return true_span[0] - tol <= mid <= true_span[1] + tol


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)
