"""v2 workstream C: does the pitch tell the question? Labels from punctuation, pitch features per clip.

Labels come from the human transcript's punctuation and never feed a detector's inputs:
Q = the last sentence mark is "؟" (or "?"); S = "."; E = "!"; no mark = unlabelled. A Q is "lexical"
when its last sentence holds a question word or particle, otherwise "unmarked" (only the voice can tell).

Pitch (Parselmouth autocorrelation, 10 ms step) runs in two passes: a range by gender first, then a
per-clip range from 0.75 x the 25th to 1.5 x the 75th percentile of the first pass. F0 is converted to
semitones from the clip median and median-filtered over 5 voiced frames. Clips with under 30% voiced
frames get no pitch features. librosa's pYIN cross-checks the track.

Features look at the end of speech: the last voiced frame, not the end of the file, which may hold
silence. Each pitch feature comes in three units (Hz, semitones, z-scores per clip) for the ablation.
Detector inputs come only from audio and Whisper's 1-best (its speaking rate uses the 1-best's characters).
"""
from __future__ import annotations

import re

import numpy as np

from .normalize import normalize

QUESTION_MARKS = "؟?"
SENTENCE_MARKS = "؟?.!"

# Question words and particles after normalize() (alef/ya/ta-marbuta unified), matched as whole tokens
# or after a clitic "و"/"ف"/"ب". Egyptian list from the plan, plus MSA forms common in the transcripts.
QWORDS_EG = {"ايه", "ايش", "مين", "فين", "منين", "امتي", "امته", "ازاي", "ليه", "كام", "انهي", "انهو", "هل",
             "ياتري", "لماذا", "ماذا", "متي", "اين", "كيف", "كم", "لمين", "عشان ايه"}
QWORDS_MA = {"شنو", "اش", "اشنو", "شني", "فين", "علاش", "كيفاش", "كيف", "شحال", "واش", "منين", "امتي", "فوقاش",
             "شكون", "اشكون", "مالك", "هل", "اين", "ماذا", "لماذا", "متي", "كم"}
TWO_WORD = ("يا تري", "عشان ايه")


def last_mark(text: str) -> str | None:
    marks = [c for c in text or "" if c in SENTENCE_MARKS]
    return marks[-1] if marks else None


def last_sentence(text: str) -> str:
    """The text after the last-but-one sentence mark (the sentence the last mark closes)."""
    parts = [s for s in re.split(f"[{SENTENCE_MARKS}]", text or "") if s.strip()]
    return parts[-1] if parts else ""


def has_question_word(text: str, qwords: set[str]) -> bool:
    norm = normalize(text or "")
    if any(t in norm for t in TWO_WORD):
        return True
    for tok in norm.split():
        if tok in qwords or (len(tok) > 3 and tok[0] in "وفب" and tok[1:] in qwords):
            return True
    return False


def question_label(ref_raw: str, qwords: set[str] = QWORDS_EG) -> dict:
    """{'label': Q/S/E/None, 'qtype': lexical/unmarked/None} from the human transcript."""
    m = last_mark(ref_raw)
    label = {"؟": "Q", "?": "Q", ".": "S", "!": "E"}.get(m)
    qtype = None
    if label == "Q":
        qtype = "lexical" if has_question_word(last_sentence(ref_raw), qwords) else "unmarked"
    return {"label": label, "qtype": qtype}


def text_features(hyp_raw: str, qwords: set[str] = QWORDS_EG) -> dict:
    """From Whisper's 1-best only."""
    return {"txt_ends_q": float((last_mark(hyp_raw) or "") in tuple(QUESTION_MARKS)),
            "txt_any_q": float(any(c in QUESTION_MARKS for c in hyp_raw or "")),
            "txt_qword": float(has_question_word(hyp_raw, qwords)),
            "txt_qword_last": float(has_question_word(last_sentence(hyp_raw), qwords))}


# ------------------------------------------------------------------ pitch
def pitch_track(x: np.ndarray, sr: int, first_pass: tuple[float, float], floor_factor: float = 0.75,
                ceiling_factor: float = 1.5, step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass Parselmouth pitch: times (s) and F0 (Hz, NaN where unvoiced)."""
    import parselmouth
    snd = parselmouth.Sound(np.asarray(x, float), sampling_frequency=sr)

    def run(lo, hi):
        pt = snd.to_pitch_ac(time_step=step, pitch_floor=lo, pitch_ceiling=hi)
        f = pt.selected_array["frequency"].astype(float)
        f[f <= 0] = np.nan
        return pt.xs(), f

    t, f = run(*first_pass)
    v = f[np.isfinite(f)]
    if len(v) >= 10:
        lo, hi = floor_factor * np.quantile(v, 0.25), ceiling_factor * np.quantile(v, 0.75)
        if hi > lo + 20:
            t, f = run(max(lo, 30.0), min(hi, 800.0))
    return np.asarray(t), f


def intensity_track(x: np.ndarray, sr: int, step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    import parselmouth
    it = parselmouth.Sound(np.asarray(x, float), sampling_frequency=sr).to_intensity(time_step=step)
    return np.asarray(it.xs()), it.values[0].astype(float)


def pyin_disagreement(x: np.ndarray, sr: int, t: np.ndarray, f: np.ndarray, fmin: float = 60, fmax: float = 500,
                      frame_length: int = 1024, hop_length: int = 160) -> dict:
    """Share of frames voiced in both tracks whose F0 differs by more than 20% (pYIN as the reference)."""
    import librosa
    fp, _, _ = librosa.pyin(np.asarray(x, float), fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length,
                            hop_length=hop_length)
    tp = librosa.times_like(fp, sr=sr, hop_length=hop_length)
    fi = np.interp(tp, t, np.nan_to_num(f, nan=0.0), left=0.0, right=0.0)
    both = np.isfinite(fp) & (fi > 0)
    if not both.any():
        return {"pyin_frames_both": 0, "pyin_diff20": None}
    d = np.abs(fi[both] - fp[both]) / fp[both]
    return {"pyin_frames_both": int(both.sum()), "pyin_diff20": float(np.mean(d > 0.2))}


def _medfilt_voiced(v: np.ndarray, k: int = 5) -> np.ndarray:
    from scipy.signal import medfilt
    return medfilt(v, k) if len(v) >= k else v


def _slope(t: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(y)
    if ok.sum() < 3 or np.ptp(t[ok]) <= 0:
        return None
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def pitch_features(t: np.ndarray, f: np.ndarray, ti: np.ndarray | None = None, db: np.ndarray | None = None,
                   windows=(0.2, 0.3, 0.5), min_voiced: float = 0.30) -> dict:
    """Clip features in three units. Returns {'voiced_ratio', 'pitch_ok'} only when too little is voiced."""
    voiced = np.isfinite(f)
    out = {"voiced_ratio": float(voiced.mean()) if len(f) else 0.0}
    out["pitch_ok"] = bool(out["voiced_ratio"] >= min_voiced and voiced.sum() >= 10)
    if not out["pitch_ok"]:
        return out
    tv, hz = t[voiced], _medfilt_voiced(f[voiced])
    med = float(np.median(hz))
    units = {"hz": hz, "st": 12 * np.log2(hz / med), "z": (hz - hz.mean()) / (hz.std() + 1e-9)}
    end = tv[-1]
    out["f0_median_hz"] = med
    for u, y in units.items():
        for w in windows:
            m = tv >= end - w
            out[f"{u}_slope_{int(w * 1000)}"] = _slope(tv[m], y[m])
        last = tv >= end - 0.2
        out[f"{u}_final_minus_median"] = float(np.mean(y[last]) - np.median(y))
        out[f"{u}_range_90_10"] = float(np.quantile(y, 0.9) - np.quantile(y, 0.1))
        # top-line and baseline: maxima and minima of 250 ms windows, each fitted with a line
        edges = np.arange(tv[0], end + 0.25, 0.25)
        hi, lo, tc = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (tv >= a) & (tv < b)
            if m.sum() >= 3:
                hi.append(y[m].max())
                lo.append(y[m].min())
                tc.append((a + b) / 2)
        tc = np.array(tc)
        out[f"{u}_topline_slope"] = _slope(tc, np.array(hi)) if len(tc) >= 3 else None
        out[f"{u}_baseline_slope"] = _slope(tc, np.array(lo)) if len(tc) >= 3 else None
        # rise-fall (Moroccan questions): where the last 500 ms peaks, and the slope after the peak
        m = tv >= end - 0.5
        k = int(np.argmax(y[m]))
        out[f"{u}_peak_pos_500"] = float((tv[m][k] - (end - 0.5)) / 0.5)
        out[f"{u}_slope_after_peak"] = _slope(tv[m][k:], y[m][k:]) if len(y[m]) - k >= 3 else 0.0
    if ti is not None and db is not None:
        m = (ti >= end - 0.5) & (ti <= end) & np.isfinite(db)
        out["energy_slope_500"] = _slope(ti[m], db[m])
    out["speech_end_s"] = float(end)
    return out


def question_probability(model: dict, row: dict) -> float | None:
    """P(question) from a stored detector (models/question_<code>.json, one of its parts such as
    'text_pitch') and a clip's features (cache/prosody); None when the clip has no usable pitch."""
    if not row or not row.get("pitch_ok"):
        return None
    x = np.array([np.nan if row.get(c) is None else row[c] for c in model["cols"]], float)
    x = np.where(np.isnan(x), np.array(model["median"]), x)
    z = float(((x - np.array(model["mu"])) / np.array(model["sd"])) @ np.array(model["w"]) + model["b"])
    return 1.0 / (1.0 + np.exp(-z))
