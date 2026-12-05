"""v2, workstream A (CPU): calibrate S2 and B2-5b on development data, choose the map, tau and the
decision rule's numbers, and write models/calibrator.json. Development data only (spec-v2 draft).

  python scripts/17_calibrate.py --dev eg_dev mgb3_test --i-am-running-the-final-test

eg_dev uses out-of-fold S2 scores (the v1 fusion re-fitted in its own grouped folds, as for S2-cv);
mgb3_test uses the frozen v1 fusion (models/fusion.json), so both are out of sample for the fusion.
mgb3_test's v1 results are already known: it serves v2 as a second development set, which is why the
test flag is passed explicitly (logged in CHANGES.md).

Each query's candidates are the system's top 20 (the list S2 verifies). Candidate maps, compared by
out-of-fold Cllr (GroupKFold over queries, 5 folds): Platt and the GMM back-end (1-4 components per class
by BIC, the L6 promise) on the raw score and on the within-query log-softmax, and a logistic map on
[log-softmax, gap to the best, log query length], with and without the raw score. The lowest pooled
Cllr wins.

When the absent queries of an index have been run (16_absent_queries.py, then 06_baselines / 08_stage1 /
09_verify on "<corpus>_absent_<split>"), each map also gets tau_abs (at most 5% of present queries fall
below it) and is checked on them: how many it rejects, and how many wrong badges it gives them.
"""
import argparse
import json

import numpy as np
from common import CFG, guard_test, ids, p, qrels, queries
from trust import TOP, absent_candidates, absent_name, by_query, columns, run_candidates, s2_candidates, table

from masriseek.calibrate import GMMBackend, LogReg, Platt, choose_tau, cllr, cv_llr, min_cllr, posterior
from masriseek.detection import atwv, mtwv_otwv, risk_coverage

BETA = 40.0


def maps(v2):
    k = v2["trust"]["gmm_max_components"]
    return {  # name -> (feature columns, constructor)
        "platt[score]": (["score"], Platt),
        "gmm_bic[score]": (["score"], lambda: GMMBackend(k, CFG["seed"])),
        "platt[lsm]": (["lsm"], Platt),
        "gmm_bic[lsm]": (["lsm"], lambda: GMMBackend(k, CFG["seed"])),
        "logreg[lsm,gap,loglen]": (["lsm", "gap", "loglen"], LogReg),
        # the within-query features drop the score's level, which is what says "nothing here"
        "logreg[score,lsm,gap,loglen]": (["score", "lsm", "gap", "loglen"], LogReg),
    }


def tau_abstain(present_top1: list[float], max_rate: float) -> float:
    """Largest threshold under which at most ``max_rate`` of present queries fall (they would abstain)."""
    s = np.sort(np.asarray(present_top1, float))
    return float(s[int(np.floor(max_rate * len(s)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", default=["eg_dev", "mgb3_test"])
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    for s in a.dev:
        guard_test(s, a.final)
    v2 = __import__("yaml").safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))
    target = v2["trust"]["badge_target_precision"]
    idx = v2["trust"]["badge_power_index"]
    n_test = v2["queries"]["target"][idx] + v2["queries"]["absent_per_index"]   # e.g. 500 + 100 on MGB-3u
    power_min = v2["trust"]["badge_power_min"]
    report, store = {"dev": a.dev, "beta": BETA, "top": TOP}, {}

    for system in ["S2", "B2-5b"]:
        # One population per system: the present queries of every development index and, once they have
        # been run, its absent queries (all their candidates are negatives). A badge or a YES on an absent
        # query is an error, so the map, tau and tau_abs are all chosen on the mixture.
        parts = []
        for split in a.dev:
            cands = s2_candidates(split, oof=(split == "eg_dev")) if system == "S2" else run_candidates(split, system)
            qlen = {q["qid"]: max(len(q["text"].replace(" ", "")), 1) for q in queries(split)}
            q, F, y = table(cands, qrels(split), qlen)
            parts.append({"split": split, "q": q, "clips": np.array([c[1] for c in cands]), "F": F, "y": y,
                          "rel": qrels(split), "absent": False, "n_queries": len(qlen)})
            ac = absent_candidates(split, system)
            if ac:
                aq = {q["qid"]: max(len(q["text"].replace(" ", "")), 1) for q in queries(absent_name(split))}
                q, F, y = table(ac, {}, aq)
                parts.append({"split": absent_name(split), "q": q, "clips": np.array([c[1] for c in ac]), "F": F,
                              "y": y, "rel": {}, "absent": True, "n_queries": len(aq)})
        Q = np.concatenate([np.char.add(f"{x['split']}:", x["q"].astype(str)) for x in parts])
        F = {k: np.concatenate([x["F"][k] for x in parts]) for k in parts[0]["F"]}
        Y = np.concatenate([x["y"] for x in parts])
        absent_sets = [x["split"] for x in parts if x["absent"]]
        rep = {"pairs": int(len(Y)), "positives": int(Y.sum()), "absent_sets": absent_sets, "maps": {}}
        print()
        print(f"== {system}: {rep['pairs']} candidate pairs, {rep['positives']} relevant | absent sets: "
              + (", ".join(absent_sets) or "none yet (choice provisional)"))
        for name, (cols, make) in maps(v2).items():
            X = columns(F, cols)
            llr = cv_llr(make, X, Y, Q, 5)
            prob = posterior(llr, float(Y.mean()))
            r = {"features": cols, "cllr": cllr(llr, Y), "per_split": {}, "by_split": {}}
            if len(cols) == 1:
                r["min_cllr"] = min_cllr(X, Y)
            top1_p, top1_ok, present_p, absent_p = [], [], [], {}
            for x in parts:
                mask = np.char.startswith(Q, x["split"] + ":")
                cands = by_query(x["q"], x["clips"], prob[mask])
                t1p = [v[0][1] for v in cands.values()] + [0.0] * (x["n_queries"] - len(cands))  # no candidate
                t1ok = [v[0][0] in x["rel"].get(k, set()) for k, v in cands.items()] + [False] * (x["n_queries"] - len(cands))
                top1_p += t1p
                top1_ok += t1ok
                if x["absent"]:
                    # Cllr of an all-negative set: the false-alarm half only
                    r["per_split"][x["split"]] = float(np.logaddexp(0.0, llr[mask]).mean() / np.log(2))
                    absent_p[x["split"]] = np.array(t1p)
                    continue
                r["per_split"][x["split"]] = cllr(llr[mask], Y[mask])
                present_p += t1p
                n_clips = len(ids(x["split"]))
                m, _ = atwv(cands, x["rel"], n_clips, BETA)
                rc = risk_coverage(t1p, [0.0 if ok else 1.0 for ok in t1ok])
                rc.pop("curve")
                r["by_split"][x["split"]] = {"index_clips": n_clips, "queries": x["n_queries"], "atwv_qst": m,
                                             **mtwv_otwv(cands, x["rel"], n_clips, BETA),
                                             "top1_accuracy": float(np.mean(t1ok)), **rc}
            r["badge_bound_only"] = choose_tau(top1_p, top1_ok, target, n_test=n_test)
            r["badge"] = choose_tau(top1_p, top1_ok, target, n_test=n_test, power_min=power_min)
            rc = risk_coverage(top1_p, [0.0 if ok else 1.0 for ok in top1_ok])
            rc.pop("curve")
            r["risk_coverage_all"] = rc
            if absent_sets:
                ta = tau_abstain(present_p, v2["trust"]["abstain_max_present_rate"])
                tb = r["badge"]["tau"]
                r["abstain"] = {"tau_abs": ta, "present_abstain_rate": float(np.mean(np.array(present_p) < ta)),
                                "by_split": {k: {"queries": len(v), "abstain_rate": float(np.mean(v < ta)),
                                                 "badges": int(np.sum(v >= tb)) if tb is not None else 0,
                                                 "median_top1": float(np.median(v))} for k, v in absent_p.items()}}
            rep["maps"][name] = r
            b = r["badge"]
            print(f"   {name:30s} Cllr {r['cllr']:.3f} ("
                  + ", ".join(f"{k} {v:.3f}" for k, v in r["per_split"].items()) + ")"
                  + (f" minCllr {r['min_cllr']:.3f}" if "min_cllr" in r else ""))
            for sp, bs in r["by_split"].items():
                print(f"      {sp:10s} ATWV {bs['atwv_qst']:.3f} MTWV {bs['mtwv']:.3f} OTWV {bs['otwv']:.3f} | "
                      f"top-1 {bs['top1_accuracy']:.3f} AURC {bs['aurc']:.3f} E-AURC {bs['e_aurc']:.3f} "
                      f"cov@5% {bs['coverage_at_5pct_risk']:.2f} cov@10% {bs['coverage_at_10pct_risk']:.2f}")
            print("      badge: " + ("no threshold reaches the target" if b["tau"] is None else
                  f"tau {b['tau']:.3f}, {b['n_badges']} badges ({b['coverage']:.0%} of all queries), precision "
                  f"{b['precision']:.3f}, 95% lower bound {b['lower_bound']:.3f}, power {b['test_power']:.2f}"
                  + (f" (bound only: tau {r['badge_bound_only']['tau']:.3f}, power "
                     f"{r['badge_bound_only']['test_power']:.2f})" if r['badge_bound_only']['tau'] is not None else ""))
                  + f" | all queries: AURC {rc['aurc']:.3f}, cov@5% {rc['coverage_at_5pct_risk']:.2f}")
            if "abstain" in r:
                ab = r["abstain"]
                print(f"      tau_abs {ab['tau_abs']:.3f} (present abstain {ab['present_abstain_rate']:.1%}) | "
                      + " | ".join(f"{k}: abstain {v['abstain_rate']:.0%}, badges {v['badges']}, "
                                   f"median top-1 p {v['median_top1']:.2f}" for k, v in ab["by_split"].items()))
        best = min(rep["maps"], key=lambda n: rep["maps"][n]["cllr"])
        rep["chosen"] = best
        cols, make = maps(v2)[best]
        chosen = rep["maps"][best]
        store[system] = {"features": cols, **make().fit(columns(F, cols), Y).to_dict(),
                         "tau": chosen["badge"]["tau"], "tau_abs": chosen.get("abstain", {}).get("tau_abs"),
                         "absent_sets": absent_sets}
        print(f"   chosen by pooled out-of-fold Cllr: {best}")
        report[system] = rep

    p("models", "calibrator.json").write_text(json.dumps(store, indent=1))
    out = p("results", "v2", "calibration_dev.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print()
    print(f"wrote models/calibrator.json and {out.relative_to(p())}")


if __name__ == "__main__":
    main()
