"""Train-only audio perturbations (numpy/scipy only, 16 kHz mono float32 in [-1, 1]).

Conditions (frozen): noise at 20, 10 and 5 dB SNR (white or babble), speed 0.9 and 1.1
(resampling, which changes tempo and pitch like Kaldi/sox speed perturbation; Ko et al.,
Interspeech 2015), and a phone band (16k -> 8k -> 16k, 300-3400 Hz, 8-bit mu-law).
Never apply these to dev or test audio.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16_000


def _rms2(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64))) + 1e-12


def _limit(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x / peak * 0.99 if peak > 0.99 else x).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, noise: np.ndarray | None = None,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Mix ``noise`` (white if None; looped or cropped to length) at the given SNR."""
    rng = rng or np.random.default_rng(0)
    if noise is None:
        noise = rng.standard_normal(len(x))
    elif len(noise) < len(x):
        noise = np.tile(noise, int(np.ceil(len(x) / max(len(noise), 1))))[:len(x)]
    else:
        start = int(rng.integers(0, len(noise) - len(x) + 1))
        noise = noise[start:start + len(x)]
    scale = np.sqrt(_rms2(x) / (_rms2(noise) * 10 ** (snr_db / 10)))
    return _limit(x + scale * noise)


def make_babble(others: Sequence[np.ndarray], length: int, n_talkers: int = 4,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Sum ``n_talkers`` random other train clips (looped to ``length``), RMS-equalized."""
    rng = rng or np.random.default_rng(0)
    out = np.zeros(length)
    for k in rng.choice(len(others), size=min(n_talkers, len(others)), replace=False):
        o = np.asarray(others[k], dtype=np.float64)
        if len(o) == 0:
            continue
        o = np.tile(o, int(np.ceil(length / len(o))))[:length]
        out += o / np.sqrt(_rms2(o))
    return out


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Speed perturbation by resampling: factor 1.1 -> 10% shorter and higher pitch."""
    fr = Fraction(factor).limit_denominator(100)
    return _limit(resample_poly(x, fr.denominator, fr.numerator))


def mu_law(x: np.ndarray, bits: int = 8) -> np.ndarray:
    mu = 2 ** bits - 1
    y = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def phone_band(x: np.ndarray, sr: int = SR, bits: int = 8) -> np.ndarray:
    """Telephone channel: down to 8 kHz, 300-3400 Hz band-pass, mu-law, back up to 16 kHz."""
    assert sr == SR, "expects 16 kHz input"
    y = resample_poly(x, 1, 2)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    y = sosfiltfilt(sos, y)
    y = mu_law(np.clip(y, -1, 1), bits)
    return _limit(resample_poly(y, 2, 1)[:len(x)])


CONDITIONS = ("snr20", "snr10", "snr5", "speed0.9", "speed1.1", "phone")


def perturb(x: np.ndarray, condition: str, noise: np.ndarray | None = None,
            rng: np.random.Generator | None = None) -> np.ndarray:
    if condition.startswith("snr"):
        return add_noise(x, float(condition[3:]), noise, rng)
    if condition.startswith("speed"):
        return speed(x, float(condition[5:]))
    if condition == "phone":
        return phone_band(x)
    raise ValueError(f"unknown condition {condition!r}; use one of {CONDITIONS}")
