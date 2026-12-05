"""v2 trust layer, part 1: turn fused scores into probabilities and check them (spec-v2, workstream A).

Two maps from a score s to a log-likelihood ratio (LLR, natural log):

* Platt: a logistic regression on s, i.e. a linear LLR.
* GMM back-end (L6): one Gaussian mixture per class (relevant / not relevant) on s, each with 1 to
  ``max_k`` components chosen by BIC; LLR(s) = log p(s | rel) - log p(s | non). With one equal-variance
  Gaussian per class it reduces to Platt.

Both store the LLR and the training prior separately, so the posterior can be re-based on another prior:
P(rel | s) = sigmoid(LLR(s) + logit(prior)). Quality is measured with Cllr (lower is better; 1.0 = a
system that always says the prior), minCllr (Cllr after the best monotone map, from PAV) and their gap
Cllr_cal = Cllr - minCllr, the loss due to calibration alone.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist

LN2 = math.log(2)
EPS = 1e-6


def cllr(llr: Sequence[float], y: Sequence[bool]) -> float:
    """Log-likelihood-ratio cost in bits (Brümmer): 0.5 * (mean over targets + mean over non-targets)."""
    llr, y = np.asarray(llr, float), np.asarray(y, bool)
    tar = np.logaddexp(0.0, -llr[y]).mean() / LN2
    non = np.logaddexp(0.0, llr[~y]).mean() / LN2
    return float(0.5 * (tar + non))


def pav_llr(scores: Sequence[float], y: Sequence[bool]) -> np.ndarray:
    """LLRs of the best monotone (isotonic, PAV) map from score to posterior, on the same data."""
    from sklearn.isotonic import IsotonicRegression
    y = np.asarray(y, float)
    post = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit_transform(scores, y)
    return logit(post) - logit(y.mean())


def min_cllr(scores: Sequence[float], y: Sequence[bool]) -> float:
    return cllr(pav_llr(scores, y), y)


def posterior(llr: Sequence[float], prior: float) -> np.ndarray:
    return expit(np.asarray(llr, float) + logit(prior))


class Platt:
    name = "platt"

    def fit(self, s: Sequence[float], y: Sequence[bool]) -> "Platt":
        from sklearn.linear_model import LogisticRegression
        s, y = np.asarray(s, float).reshape(-1, 1), np.asarray(y, int)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(s, y)
        self.prior = float(y.mean())
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def llr(self, s: Sequence[float]) -> np.ndarray:
        return self.a * np.asarray(s, float) + self.b - logit(self.prior)

    def to_dict(self) -> dict:
        return {"map": self.name, "a": self.a, "b": self.b, "prior": self.prior}


class GMMBackend:
    name = "gmm_bic"

    def __init__(self, max_k: int = 4, seed: int = 13):
        self.max_k, self.seed = max_k, seed

    def _fit_class(self, x: np.ndarray) -> dict:
        from sklearn.mixture import GaussianMixture
        best = None
        for k in range(1, self.max_k + 1):
            if len(x) < 5 * k:
                break
            g = GaussianMixture(n_components=k, covariance_type="full", random_state=self.seed).fit(x)
            bic = g.bic(x)
            if best is None or bic < best[0]:
                best = (bic, g)
        g = best[1]
        return {"k": int(g.n_components), "weights": g.weights_.tolist(), "means": g.means_[:, 0].tolist(),
                "vars": g.covariances_[:, 0, 0].tolist(), "bic": float(best[0])}

    def fit(self, s: Sequence[float], y: Sequence[bool]) -> "GMMBackend":
        s, y = np.asarray(s, float).reshape(-1, 1), np.asarray(y, bool)
        self.prior = float(y.mean())
        self.tar, self.non = self._fit_class(s[y]), self._fit_class(s[~y])
        return self

    @staticmethod
    def _logpdf(s: np.ndarray, c: dict) -> np.ndarray:
        w, m, v = (np.asarray(c[k], float) for k in ("weights", "means", "vars"))
        comp = np.log(w) - 0.5 * (np.log(2 * np.pi * v) + (s[:, None] - m) ** 2 / v)
        return np.logaddexp.reduce(comp, axis=1)

    def llr(self, s: Sequence[float]) -> np.ndarray:
        s = np.asarray(s, float)
        return self._logpdf(s, self.tar) - self._logpdf(s, self.non)

    def to_dict(self) -> dict:
        return {"map": self.name, "tar": self.tar, "non": self.non, "prior": self.prior}


class LogReg:
    """Pointwise logistic regression on several score features (a multi-feature Platt map)."""
    name = "logreg"

    def fit(self, X, y) -> "LogReg":
        from sklearn.linear_model import LogisticRegression
        X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, int)
        X = X.reshape(len(y), -1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - self.mu) / self.sd, y)
        self.prior = float(y.mean())
        self.w, self.b = lr.coef_[0], float(lr.intercept_[0])
        return self

    def llr(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, len(self.w))
        return (X - self.mu) / self.sd @ self.w + self.b - logit(self.prior)

    def to_dict(self) -> dict:
        return {"map": self.name, "w": self.w.tolist(), "b": self.b, "mu": self.mu.tolist(),
                "sd": self.sd.tolist(), "prior": self.prior}


def from_dict(d: dict):
    """Rebuild a stored calibrator from models/calibrator.json."""
    if d["map"] == "platt":
        c = Platt()
        c.a, c.b, c.prior = d["a"], d["b"], d["prior"]
    elif d["map"] == "logreg":
        c = LogReg()
        c.w, c.b, c.mu, c.sd, c.prior = (np.array(d["w"]), d["b"], np.array(d["mu"]), np.array(d["sd"]),
                                          d["prior"])
    else:
        c = GMMBackend()
        c.tar, c.non, c.prior = d["tar"], d["non"], d["prior"]
    return c


def cv_llr(make, s: Sequence[float], y: Sequence[bool], groups: Sequence[str], folds: int = 5) -> np.ndarray:
    """Out-of-fold LLRs with GroupKFold over ``groups`` (queries), so no query calibrates itself."""
    from sklearn.model_selection import GroupKFold
    s, y = np.asarray(s, float), np.asarray(y, bool)
    out = np.zeros(len(s))
    for tr, te in GroupKFold(n_splits=folds).split(s, y, groups):
        out[te] = make().fit(s[tr], y[tr]).llr(s[te])
    return out


def cp_lower(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson lower bound on a proportion k/n."""
    return 0.0 if k == 0 else float(beta_dist.ppf(1 - conf, k, n - k + 1))


@lru_cache(maxsize=None)
def _critical_k(n: int, target: float, level: float) -> int:
    """Fewest correct badges out of n whose Clopper-Pearson lower bound reaches target (n + 1 if none)."""
    lo, hi = 0, n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid <= n and cp_lower(mid, n, level) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def badge_power(precision: float, n: int, target: float = 0.90, level: float = 0.95) -> float:
    """Chance that n badges of true precision ``precision`` give a lower bound >= target."""
    from scipy.stats import binom
    if n <= 0:
        return 0.0
    k = _critical_k(n, target, level)
    return float(binom.sf(k - 1, n, precision)) if k <= n else 0.0


def choose_tau(conf: Sequence[float], correct: Sequence[bool], target: float = 0.90,
               level: float = 0.95, n_test: int | None = None, power_min: float | None = None) -> dict:
    """Smallest threshold on the top-1 probability whose badge precision has a lower bound >= target.

    With ``n_test`` and ``power_min``, the threshold must also give the test claim enough power: with
    the development precision as the true value and coverage x n_test badges on the test index, the
    chance that the test bound reaches target is at least power_min. (A threshold where the development
    bound only just reaches target has about even odds of failing on test.)
    Returns the threshold with its coverage, precision, bound and power, or tau None when none works.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    order = np.argsort(-conf)
    k = np.cumsum(correct[order])
    best = {"tau": None}
    for n in range(1, len(conf) + 1):
        if n < len(conf) and conf[order[n]] == conf[order[n - 1]]:
            continue  # only cut between distinct values
        lb = cp_lower(int(k[n - 1]), n, level)
        if lb < target:
            continue
        prec, cov = float(k[n - 1] / n), n / len(conf)
        pw = badge_power(prec, round(cov * n_test), target, level) if n_test else None
        if power_min is not None and pw is not None and pw < power_min:
            continue
        best = {"tau": float(conf[order[n - 1]]), "n_badges": n, "coverage": cov, "precision": prec,
                "lower_bound": lb, "test_power": pw, "n_test": n_test}
    return best
