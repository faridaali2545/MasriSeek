"""v2, workstream C (CPU): question detectors and the pitch hypotheses.

  python scripts/21_question.py --split eg_qdev                                  # development: CV, choose, fit
  python scripts/21_question.py --split ma_qdev                                  # Moroccan detector
  python scripts/21_question.py --split eg_test --i-am-running-the-final-test    # Q-1, Q-2, Q-3 (after the tag)
  python scripts/21_question.py --split ma_test --i-am-running-the-final-test    # Q-4 (after the tag)

Target: the clip is a question (label Q) against statement or exclamation (S, E); unlabelled clips are
left out. Every detector is compared on the clips with usable pitch (voiced >= 30%), so text-only,
pitch-only and text plus pitch see the same clips; the dropped clips are counted.

Development: logistic regression (standardized, C = 1, NaN filled with the training median), 5-fold CV
grouped by snippet. Out-of-fold AUC for text only, pitch only and text plus pitch, with pitch in Hz,
semitones or z-scores (the ablation); the unit with the best text-plus-pitch AUC is chosen, the
threshold maximises F1 out of fold, and the three models are refitted on all development clips and
stored in models/question_<code>.json. H1 and H2 are described on development data with the final
slope window whose Q-unmarked vs S separation is largest; that window is frozen for the test.

Test (after the tag): the frozen models; Q-1 = AUC(text + pitch) - AUC(text) with a snippet-clustered
paired bootstrap and recall on Q-unmarked at the frozen threshold; Q-2 (H1) Q-unmarked ends with a steeper
rise than S; Q-3 (H2) Q-lexical ends lower than Q-unmarked; one-sided Mann-Whitney U and Cliff's delta.
On Morocco, Q-4 (H4): AUC of pitch with the rise-fall features minus pitch without. Holm over the four
happens in 07_v2_run.ipynb. Prints numbers only; writes results/v2/question_<split>.json.
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, corpus_of, guard_test, ids, p
from scipy.stats import mannwhitneyu
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from masriseek.io import read_jsonl

TEXT = ["txt_ends_q", "txt_any_q", "txt_qword", "txt_qword_last"]
OTHER = ["energy_slope_500", "voiced_ratio", "hyp_rate"]
RISE_FALL = ["peak_pos_500", "slope_after_peak"]


def pitch_cols(unit: str, windows=(200, 300, 500), rise_fall: bool = False) -> list[str]:
    cols = [f"{unit}_slope_{w}" for w in windows] + [f"{unit}_{k}" for k in
                                                     ("final_minus_median", "range_90_10", "topline_slope",
                                                      "baseline_slope")]
    return cols + ([f"{unit}_{k}" for k in RISE_FALL] if rise_fall else []) + OTHER


class Model:
    """Standardized logistic regression with median filling; stored as plain numbers."""

    def __init__(self, cols):
        self.cols = cols

    def _X(self, rows):
        X = np.array([[np.nan if r.get(c) is None else r[c] for c in self.cols] for r in rows], float)
        return np.where(np.isnan(X), self.med, X)

    def fit(self, rows, y):
        from sklearn.linear_model import LogisticRegression
        X = np.array([[np.nan if r.get(c) is None else r[c] for c in self.cols] for r in rows], float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=5000).fit((X - self.mu) / self.sd, y)
        self.w, self.b = lr.coef_[0], float(lr.intercept_[0])
        return self

    def prob(self, rows):
        z = ((self._X(rows) - self.mu) / self.sd) @ self.w + self.b
        return 1 / (1 + np.exp(-z))

    def to_dict(self):
        return {"cols": self.cols, "w": self.w.tolist(), "b": self.b, "mu": self.mu.tolist(),
                "sd": self.sd.tolist(), "median": self.med.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["cols"])
        m.w, m.b, m.mu, m.sd, m.med = (np.array(d["w"]), d["b"], np.array(d["mu"]), np.array(d["sd"]),
                                       np.array(d["median"]))
        return m


def oof(rows, y, groups, cols, seed):
    out = np.zeros(len(rows))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(rows, y, groups):
        out[te] = Model(cols).fit([rows[i] for i in tr], y[tr]).prob([rows[i] for i in te])
    return out


def auc_diff_ci(y, a, b, groups, n_boot, seed):
    """Paired bootstrap of AUC(a) - AUC(b), resampling snippets."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    uniq = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in uniq}
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.choice(uniq, len(uniq))])
        if y[pick].min() == y[pick].max():
            continue
        stats.append(roc_auc_score(y[pick], a[pick]) - roc_auc_score(y[pick], b[pick]))
    d = roc_auc_score(y, a) - roc_auc_score(y, b)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"diff": float(d), "ci_low": float(lo), "ci_high": float(hi),
            "p_one_sided": float((np.sum(np.array(stats) <= 0) + 1) / (len(stats) + 1))}


def recall_at_best_f1(y, prob, subset):
    """Recall on ``subset`` at the threshold that maximises F1 (used for the text-only comparison)."""
    grid = np.unique(prob)
    t = grid[int(np.argmax([f1_score(y, prob >= g) for g in grid]))]
    return float(np.mean(prob[subset] >= t))


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.sign(a[:, None] - b[None, :])))


def compare(a, b, alternative):
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]
    if not a or not b:
        return None
    u = mannwhitneyu(a, b, alternative=alternative)
    return {"n": [len(a), len(b)], "median": [float(np.median(a)), float(np.median(b))],
            "U": float(u.statistic), "p_one_sided": float(u.pvalue), "cliffs_delta": cliffs_delta(a, b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    code = a.split.split("_")[0]
    corpus = corpus_of(a.split)
    cache = {r["clip_id"]: r for r in read_jsonl(p("cache", "prosody", f"{corpus}.jsonl"))}
    rows_all = [cache[c] for c in ids(a.split) if c in cache and cache[c]["label"] in ("Q", "S", "E")]
    undecoded = sum(not r.get("decoded", True) for r in rows_all)
    if undecoded:
        raise SystemExit(f"{undecoded} clips of {a.split} have no Whisper N-best: decode them first (scripts/04_decode.py)")
    rows = [r for r in rows_all if r["pitch_ok"]]
    y = np.array([r["label"] == "Q" for r in rows], int)
    groups = [r["group"] for r in rows]
    seed, n_boot = CFG["seed"], CFG["stats"]["n_boot"]
    report = {"split": a.split, "labelled": len(rows_all), "used": len(rows),
              "dropped_low_voicing": len(rows_all) - len(rows), "questions": int(y.sum())}
    print(f"{a.split}: {len(rows_all)} labelled clips, {len(rows)} with usable pitch "
          f"({len(rows_all) - len(rows)} dropped), {y.sum()} questions "
          f"({sum(r['qtype'] == 'unmarked' for r in rows)} unmarked)")
    model_file = p("models", f"question_{code}.json")

    if a.split.endswith("_qdev"):
        rise = code != "eg"
        sets = {"text": TEXT}
        for u in ("hz", "st", "z"):
            sets[f"pitch[{u}]"] = pitch_cols(u, rise_fall=rise)
            sets[f"text+pitch[{u}]"] = TEXT + pitch_cols(u, rise_fall=rise)
        if rise:
            sets["pitch[st] without rise-fall"] = pitch_cols("st")
        probs = {k: oof(rows, y, groups, cols, seed) for k, cols in sets.items()}
        report["oof_auc"] = {k: float(roc_auc_score(y, v)) for k, v in probs.items()}
        for k, v in report["oof_auc"].items():
            print(f"  out-of-fold AUC {k:28s} {v:.3f}")
        unit = max(("hz", "st", "z"), key=lambda u: report["oof_auc"][f"text+pitch[{u}]"])
        best = probs[f"text+pitch[{unit}]"]
        report["unit"] = unit
        report["text_pitch_minus_text"] = auc_diff_ci(y, best, probs["text"], groups, n_boot, seed)
        d = report["text_pitch_minus_text"]
        print(f"  chosen unit {unit}: AUC text+pitch - text {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
        grid = np.unique(best)
        f1 = [f1_score(y, best >= t) for t in grid]
        thr = float(grid[int(np.argmax(f1))])
        un = np.array([r["qtype"] == "unmarked" for r in rows])
        report["threshold"] = {"value": thr, "f1": float(max(f1)), "recall_all_q": float(np.mean(best[y == 1] >= thr)),
                               "recall_unmarked": float(np.mean(best[un] >= thr)),
                               "recall_unmarked_text_only": recall_at_best_f1(y, probs["text"], un),
                               "false_positive_rate": float(np.mean(best[y == 0] >= thr))}
        t = report["threshold"]
        print(f"  threshold {thr:.3f} (max F1 {t['f1']:.3f}): recall on questions {t['recall_all_q']:.2f}, on "
              f"unmarked questions {t['recall_unmarked']:.2f} (text only {t['recall_unmarked_text_only']:.2f}), false positives {t['false_positive_rate']:.2f}")
        # H1 / H2 on development data, for every final-slope window; the largest H1 separation is frozen
        win = {}
        for w in (200, 300, 500):
            col = f"st_slope_{w}"
            h1 = compare([r[col] for r in rows if r["qtype"] == "unmarked"],
                         [r[col] for r in rows if r["label"] == "S"], "greater")
            h2 = compare([r[col] for r in rows if r["qtype"] == "lexical"],
                         [r[col] for r in rows if r["qtype"] == "unmarked"], "less")
            win[col] = {"H1_unmarked_vs_S": h1, "H2_lexical_vs_unmarked": h2}
            print(f"  {col}: H1 unmarked {h1['median'][0]:+.1f} vs S {h1['median'][1]:+.1f} st/s, delta "
                  f"{h1['cliffs_delta']:+.2f}, p {h1['p_one_sided']:.3g} | H2 lexical {h2['median'][0]:+.1f} vs "
                  f"unmarked {h2['median'][1]:+.1f}, delta {h2['cliffs_delta']:+.2f}, p {h2['p_one_sided']:.3g}")
        report["hypotheses_dev"] = win
        h_col = max(win, key=lambda k: win[k]["H1_unmarked_vs_S"]["cliffs_delta"])
        report["h_feature"] = h_col
        models = {"text": Model(TEXT).fit(rows, y), "text_pitch": Model(TEXT + pitch_cols(unit, rise_fall=rise)).fit(rows, y),
                  "pitch": Model(pitch_cols(unit, rise_fall=rise)).fit(rows, y)}
        if rise:
            models["pitch_no_rise_fall"] = Model(pitch_cols(unit)).fit(rows, y)
        model_file.write_text(json.dumps({"unit": unit, "threshold": thr, "h_feature": h_col,
                                          **{k: m.to_dict() for k, m in models.items()}}, indent=1))
        print(f"  H feature frozen: {h_col} | wrote {model_file.relative_to(p())}")
    else:
        frozen = json.loads(model_file.read_text())
        pr = {k: Model.from_dict(frozen[k]).prob(rows) for k in frozen if isinstance(frozen[k], dict)}
        report["auc"] = {k: float(roc_auc_score(y, v)) for k, v in pr.items()}
        report["Q1"] = auc_diff_ci(y, pr["text_pitch"], pr["text"], groups, n_boot, seed)
        un = np.array([r["qtype"] == "unmarked" for r in rows])
        report["Q1"]["recall_unmarked"] = float(np.mean(pr["text_pitch"][un] >= frozen["threshold"]))
        col = frozen["h_feature"]
        report["Q2_H1"] = compare([r[col] for r in rows if r["qtype"] == "unmarked"],
                                  [r[col] for r in rows if r["label"] == "S"], "greater")
        report["Q3_H2"] = compare([r[col] for r in rows if r["qtype"] == "lexical"],
                                  [r[col] for r in rows if r["qtype"] == "unmarked"], "less")
        if "pitch_no_rise_fall" in pr:
            report["Q4_H4"] = auc_diff_ci(y, pr["pitch"], pr["pitch_no_rise_fall"], groups, n_boot, seed)
        print(json.dumps({k: v for k, v in report.items() if k not in ("split",)}, indent=1))

    out = p("results", "v2", f"question_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
