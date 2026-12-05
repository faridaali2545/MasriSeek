"""v2 trust layer, part 3: per-clip covariates for "who does it fail for" (L1, spec-v2 workstream A).

* WADA-SNR (Kim and Stern, 2008): blind SNR from the amplitude distribution. Clean speech amplitude is
  modelled as Gamma with shape 0.4, noise as Gaussian; the statistic G = log E|z| - E log|z| of the
  noisy signal rises with SNR and is inverted through a lookup table. The original table ships as a
  MATLAB file; here it is rebuilt by simulation under the same model (fixed seed), which gives the same
  curve up to Monte-Carlo error.
* Speaking rate: characters of the normalised reference (spaces removed) per second.
* Duration, gender, code-switching (Latin script in the reference) and genre come from the manifest;
  median F0 comes from workstream C.

Strata are tertiles of each numeric covariate, with cut-points fixed on eg_dev.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

EPS = 1e-10
GAMMA_SHAPE = 0.4
SNR_GRID = np.arange(-20, 101, 1.0)   # dB, the range of the original table


@lru_cache(maxsize=1)
def wada_table(n: int = 400_000, seed: int = 13) -> np.ndarray:
    """G(SNR) on SNR_GRID for Gamma(0.4) speech in Gaussian noise (monotone by construction)."""
    rng = np.random.default_rng(seed)
    speech = rng.gamma(GAMMA_SHAPE, 1.0, n) * rng.choice([-1.0, 1.0], n)
    speech /= speech.std()
    noise = rng.standard_normal(n)
    g = []
    for snr in SNR_GRID:
        z = np.abs(speech + noise * 10 ** (-snr / 20))
        z = np.maximum(z, EPS)
        g.append(np.log(z.mean()) - np.log(z).mean())
    return np.maximum.accumulate(np.array(g))


def wada_snr(x: Sequence[float]) -> float:
    """Blind SNR in dB of a waveform; NaN for silence."""
    x = np.asarray(x, float)
    peak = np.abs(x).max() if len(x) else 0.0
    if peak <= EPS:
        return float("nan")
    z = np.maximum(np.abs(x / peak), EPS)
    g = np.log(z.mean()) - np.log(z).mean()
    table = wada_table()
    if g <= table[0]:
        return float(SNR_GRID[0])
    if g >= table[-1]:
        return float(SNR_GRID[-1])
    return float(np.interp(g, table, SNR_GRID))


def speaking_rate(ref_norm: str, duration: float) -> float:
    """Reference characters per second (spaces removed); NaN without a duration or a reference."""
    chars = len((ref_norm or "").replace(" ", ""))
    return chars / duration if duration and duration > 0 and chars else float("nan")


def tertile_cuts(values: Sequence[float]) -> list[float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    return [float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))]


def stratum(value: float | None, cuts: Sequence[float], labels=("low", "mid", "high")) -> str:
    if value is None or not np.isfinite(value):
        return "missing"
    return labels[int(np.searchsorted(cuts, value, side="right"))]
