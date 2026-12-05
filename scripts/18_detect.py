"""v2, workstream A (CPU): apply the frozen trust layer to one index. Decisions, ✓ and "not in the archive".

  python scripts/18_detect.py --split eg_dev                                    # development (in-sample)
  python scripts/18_detect.py --split mgb3u_test --i-am-running-the-final-test  # after the spec-v2 tag

Reads the calibrators in models/calibrator.json and tau / tau_abs from configs/frozen_v2.yaml (a value
still null there falls back to calibrator.json and the run is marked provisional). For S2 and B2-5b:

* clip decisions: ATWV with the QST rule at beta = 40 and at 10, 25, 100, 999.9; MTWV, OTWV and a
  term-weighted DET curve at 40;
* ✓: how many top results reach tau, their precision and its Clopper-Pearson interval (95%, two-sided,
  plus the one-sided bound the 0.90 claim uses);
* "not in the archive": the share of present queries under tau_abs and, when the index's absent queries
  have been run, the share of absent queries under it and the ✓ they wrongly get;
* risk against coverage on the present queries (AURC, E-AURC, AUGRC, coverage at 5% and 10% risk);
* on MGB-3u, label uncertainty (D-2): MRR@10 at 1, 2 and 3 of the 4 references.

On eg_dev and mgb3_test the calibrator saw these queries, so their numbers are in-sample. Writes
results/v2/detect_<split>.json (with the curves for the notebook); prints numbers only.
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, guard_test, ids, p, qrels, queries
from scipy.stats import beta as beta_dist
from trust import absent_candidates, absent_name, by_query, columns, run_candidates, s2_candidates, table

from masriseek.calibrate import cp_lower, from_dict, posterior
from masriseek.detection import atwv, det_points, mtwv_otwv, risk_coverage
from masriseek.io import read_run
from masriseek.metrics import per_query
from masriseek.stats import bootstrap_ci

BETAS = (10.0, 25.0, 40.0, 100.0, 999.9)
DEV = ("eg_dev", "mgb3_test")


def cp_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def probabilities(cands, rel, qtexts, cal):
    qlen = {q: max(len(t.replace(" ", "")), 1) for q, t in qtexts.items()}
    q, F, y = table(cands, rel, qlen)
    prob = posterior(from_dict(cal).llr(columns(F, cal["features"])), cal["prior"])
    return by_query(q, np.array([c[1] for c in cands]), prob)


def top1(cands_by_q, qids, rel):
    p1 = [cands_by_q[q][0][1] if q in cands_by_q else 0.0 for q in qids]   # no candidate: p = 0
    ok = [bool(q in cands_by_q and cands_by_q[q][0][0] in rel.get(q, set())) for q in qids]
    return np.array(p1), np.array(ok)


def label_uncertainty(split: str, qs: list[dict], n_boot: int, seed: int) -> dict | None:
    """D-2 (MGB-3u): MRR@10 when a clip counts as relevant at >= 1, 2 or 3 of its 4 references, with
    paired, query-group-clustered bootstrap intervals on lenient - primary and strict - primary."""
    if not all("relevant_by_min_refs" in q for q in qs):
        return None
    groups = {q["qid"]: q["group"] for q in qs}
    out = {}
    for system in ("S2", "B2-5b"):
        run = read_run(p("runs", split, f"{system}.tsv"))
        mrr = {n: per_query(run, {q["qid"]: set(q["relevant_by_min_refs"][n]) for q in qs})
               for n in ("1", "2", "3")}
        out[system] = {"mrr@10": {f">={n}": float(np.mean(list(v.values()))) for n, v in mrr.items()},
                       "lenient_minus_primary": bootstrap_ci(mrr["1"], mrr["2"], groups, n_boot=n_boot, seed=seed),
                       "strict_minus_primary": bootstrap_ci(mrr["3"], mrr["2"], groups, n_boot=n_boot, seed=seed)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["trust"]
    cals = json.loads(p("models", "calibrator.json").read_text())
    rel, qs = qrels(a.split), queries(a.split)
    qtexts = {q["qid"]: q["text"] for q in qs}
    n_clips = len(ids(a.split))
    report = {"split": a.split, "index_clips": n_clips, "queries": len(qs), "in_sample": a.split in DEV}

    for system in ["S2", "B2-5b"]:
        cal = cals[system]
        tau = (v2.get("tau") or {}).get(system)
        tau_abs = (v2.get("tau_abs") or {}).get(system)
        provisional = tau is None or tau_abs is None
        tau = cal["tau"] if tau is None else tau
        tau_abs = cal.get("tau_abs") if tau_abs is None else tau_abs
        cands = (s2_candidates(a.split, oof=(a.split == "eg_dev")) if system == "S2"
                 else run_candidates(a.split, system))
        cq = probabilities(cands, rel, qtexts, cal)
        r = {"calibrator": cal["map"], "features": cal["features"], "tau": tau, "tau_abs": tau_abs,
             "provisional": provisional}
        r["atwv_qst"] = {str(b): atwv(cq, rel, n_clips, b)[0] for b in BETAS}
        r.update(mtwv_otwv(cq, rel, n_clips, 40.0))
        r["det"] = det_points(cq, rel, n_clips)

        qids = [q["qid"] for q in qs]
        p1, ok = top1(cq, qids, rel)
        badge = p1 >= tau if tau is not None else np.zeros(len(p1), bool)
        k, n = int(ok[badge].sum()), int(badge.sum())
        lo, hi = cp_interval(k, n) if n else (None, None)
        r["badge"] = {"n": n, "coverage": n / len(qids), "correct": k, "precision": k / n if n else None,
                      "ci95": [lo, hi], "one_sided_lower_95": cp_lower(k, n) if n else None,
                      "meets_0.90": bool(n and cp_lower(k, n) >= v2["badge_target_precision"])}
        r["top1_accuracy"] = float(ok.mean())
        r["risk_coverage"] = risk_coverage(p1, (~ok).astype(float))
        if tau_abs is not None:
            r["abstain"] = {"present_rate": float(np.mean(p1 < tau_abs))}
            ac = absent_candidates(a.split, system)
            if ac:
                aq = {q["qid"]: q["text"] for q in queries(absent_name(a.split))}
                pa, _ = top1(probabilities(ac, {}, aq, cal), list(aq), {})
                r["abstain"].update({"absent_set": absent_name(a.split), "absent_queries": len(pa),
                                     "absent_rate": float(np.mean(pa < tau_abs)),
                                     "absent_badges": int(np.sum(pa >= tau)) if tau is not None else 0})
        report[system] = r

        b, rc = r["badge"], r["risk_coverage"]
        print(f"\n== {a.split} {system} ({cal['map']}{', PROVISIONAL' if provisional else ''}"
              f"{', in-sample' if report['in_sample'] else ''})")
        print("   ATWV(QST) " + "  ".join(f"b={k_} {v:.3f}" for k_, v in r["atwv_qst"].items())
              + f" | MTWV {r['mtwv']:.3f} OTWV {r['otwv']:.3f}")
        if n:
            print(f"   ✓ tau {tau:.3f}: {n} of {len(qids)} queries ({b['coverage']:.0%}), precision {b['precision']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}], one-sided bound {b['one_sided_lower_95']:.3f}"
                  f" -> {'meets' if b['meets_0.90'] else 'misses'} 0.90")
        print(f"   top-1 {r['top1_accuracy']:.3f} | AURC {rc['aurc']:.3f} E-AURC {rc['e_aurc']:.3f} "
              f"AUGRC {rc['augrc']:.3f} | coverage at 5% risk {rc['coverage_at_5pct_risk']:.2f}, "
              f"at 10% {rc['coverage_at_10pct_risk']:.2f}")
        if "abstain" in r:
            ab = r["abstain"]
            print(f"   not in the archive (tau_abs {tau_abs:.3f}): present {ab['present_rate']:.1%}"
                  + (f", absent {ab['absent_rate']:.0%} of {ab['absent_queries']} ({ab['absent_badges']} wrong ✓)"
                     if "absent_rate" in ab else ", absent queries not run yet"))

    lu = label_uncertainty(a.split, qs, CFG["stats"]["n_boot"], CFG["seed"])
    if lu:
        report["label_uncertainty"] = lu
        for system, v in lu.items():
            m, l_, s_ = v["mrr@10"], v["lenient_minus_primary"], v["strict_minus_primary"]
            print(f"   D-2 {system}: MRR@10 at >=1/2/3 references {m['>=1']:.3f} / {m['>=2']:.3f} / {m['>=3']:.3f} | "
                  f"lenient - primary {l_['mean_diff']:+.3f} [{l_['ci_low']:+.3f}, {l_['ci_high']:+.3f}], "
                  f"strict - primary {s_['mean_diff']:+.3f} [{s_['ci_low']:+.3f}, {s_['ci_high']:+.3f}]")
    out = p("results", "v2", f"detect_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
