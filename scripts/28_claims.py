"""v2, after the single run (CPU): every claim of the spec-v2 table in one place, with Holm per family.

  python scripts/28_claims.py --i-am-running-the-final-test

Reads the result files the run writes (runs/, results/v2/) and computes the retrieval tests that have no
script of their own: P1 (S2 vs B2-5b) and S-1 (S2 vs S1) on mgb3u_test, S-2 (S3 vs S2, only if S3 was
registered) and S-3 (q3_ma vs q3_eg, S1, on ma_test), all two-sided paired randomization on per-query
MRR@10, as v1. Holm runs within the families of frozen_v2.yaml (retrieval: S-1..S-5; prosody: Q-1..Q-4);
P1 is the primary claim and stands alone; C and D claims are criteria or descriptive. A claim whose input
is missing is listed as "not run". Writes results/v2/claims.json and results/v2/claims.md.
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, guard_test, p, qrels

from masriseek.io import read_run
from masriseek.metrics import per_query
from masriseek.stats import holm, paired_randomization_test


def load(name):
    f = p("results", "v2", name)
    return json.loads(f.read_text()) if f.exists() else None


def mrr_test(split, a, b):
    fa, fb = p("runs", split, f"{a}.tsv"), p("runs", split, f"{b}.tsv")
    if not (fa.exists() and fb.exists()):
        return None
    rel = qrels(split)
    pa, pb = per_query(read_run(fa), rel), per_query(read_run(fb), rel)
    t = paired_randomization_test(pa, pb, CFG["stats"]["n_perm"], CFG["seed"])
    return {"what": f"MRR@10 {a} - {b} on {split}", "estimate": t["mean_diff"], "p": t["p_value"],
            "n": t["n_queries"], "mrr_a": float(np.mean(list(pa.values()))), "mrr_b": float(np.mean(list(pb.values())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test("claims_test", a.final)
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))
    det, det_ma = load("detect_mgb3u_test.json"), load("detect_ma_test.json")
    q_eg, q_ma = load("question_eg_test.json"), load("question_ma_test.json")
    s3 = load("s3_eg_dev.json") or {}
    claims = {}
    claims["P1"] = mrr_test("mgb3u_test", "S2", "B2-5b")
    claims["S-1"] = mrr_test("mgb3u_test", "S2", "S1")
    claims["S-2"] = mrr_test("mgb3u_test", "S3", "S2") if s3.get("registered") else None
    claims["S-3"] = mrr_test("ma_test", "S1__q3_ma", "S1__q3_eg")
    dm = load("dialect_matrix.json") or {}
    if "S-4" in dm:
        claims["S-4"] = {"what": "mean over six dialects of MRR@10 in-dialect - Egyptian model (S1)",
                         "estimate": dm["S-4"]["mean_of_dialect_diffs"], "p": dm["S-4"]["p_two_sided"]}
    if det and "S-5" in det:
        claims["S-5"] = {"what": "ATWV (beta 40) S2 - B2-5b on mgb3u_test", "estimate": det["S-5"]["mean_diff"],
                         "p": det["S-5"]["p_value"], "n": det["S-5"]["n_queries"]}
    if q_eg:
        claims["Q-1"] = {"what": "AUC text+pitch - text on EG-test", "estimate": q_eg["Q1"]["diff"],
                         "p": q_eg["Q1"]["p_one_sided"], "ci": [q_eg["Q1"]["ci_low"], q_eg["Q1"]["ci_high"]]}
        for k, name in (("Q2_H1", "Q-2"), ("Q3_H2", "Q-3")):
            if q_eg.get(k):
                claims[name] = {"what": f"{k}: Cliff's delta on EG-test", "estimate": q_eg[k]["cliffs_delta"],
                                "p": q_eg[k]["p_one_sided"]}
    if q_ma and q_ma.get("Q4_H4"):
        claims["Q-4"] = {"what": "AUC pitch with - without rise-fall on ma_test", "estimate": q_ma["Q4_H4"]["diff"],
                         "p": q_ma["Q4_H4"]["p_one_sided"]}
    for fam, members in v2["stats"]["holm_families"].items():
        ps = {c: claims[c]["p"] for c in members if claims.get(c)}
        for c, adj in holm(ps).items():
            claims[c]["p_holm"] = adj
            claims[c]["family"] = fam
    if det:
        b = det["S2"]["badge"]
        claims["C-1"] = {"what": "✓ precision on mgb3u_test, one-sided 95% bound >= 0.90", "estimate": b["precision"],
                         "bound": b["one_sided_lower_95"], "met": b["meets_0.90"], "badges": b["n"]}
        claims["C-2"] = {"what": "Cllr / minCllr / Cllr_cal of S2", "mgb3u_test": det["S2"].get("calibration"),
                         "ma_test": (det_ma or {}).get("S2", {}).get("calibration")}
        claims["C-3"] = {"what": "not in the archive", "S2": det["S2"].get("abstain")}
        if "label_uncertainty" in det:
            claims["D-2"] = {"what": "MRR@10 at 1/2/3 of 4 references", **det["label_uncertainty"]["S2"]}
    au = load("audit_mgb3u_test.json")
    if au and "consensus_badge" in au:
        claims["C-4"] = {"what": "✓ by ear (consensus) and Cohen's kappa", **au["consensus_badge"],
                         "kappa": (au.get("agreement") or {}).get("kappa_all")}
    elif au and len(au.get("raters", {})) == 1:  # one listener instead of two (CHANGES.md run log): no kappa
        (name, r), = au["raters"].items()
        b = r["badge"]
        claims["C-4"] = {"what": "✓ by ear, one listener (no kappa)", "estimate": b["precision"],
                         "bound": b["one_sided_lower_95"], "ci95": b["ci95"], "yes": b["yes"], "no": b["no"],
                         "unsure": b["unsure"], "control": r["control"]["precision"], "raters": 1}
    if load("scale_mgb3u_test.json"):
        claims["D-1"] = {"what": "scale curve", "file": "results/v2/scale_mgb3u_test.json"}
    if load("covariates_mgb3u_test.json"):
        claims["D-3"] = {"what": "who it fails for", "file": "results/v2/covariates_mgb3u_test.json"}

    order = ["P1", "S-1", "S-2", "S-3", "S-4", "S-5", "Q-1", "Q-2", "Q-3", "Q-4", "C-1", "C-2", "C-3", "C-4",
             "D-1", "D-2", "D-3"]
    lines = ["| Claim | What | Estimate | p | p (Holm) |", "| --- | --- | --- | --- | --- |"]
    for c in order:
        r = claims.get(c)
        if not r:
            lines.append(f"| {c} | not run | | | |")
            continue
        est = r.get("estimate")
        fmt = (lambda v: "" if v is None else f"{v:.4g}")  # noqa: E731
        lines.append(f"| {c} | {r['what']} | {fmt(est)} | {fmt(r.get('p'))} | {fmt(r.get('p_holm'))} |")
    md = "\n".join(lines)
    print(md)
    p("results", "v2").mkdir(parents=True, exist_ok=True)
    p("results", "v2", "claims.json").write_text(json.dumps(claims, indent=1, default=str))
    p("results", "v2", "claims.md").write_text(md + "\n", encoding="utf-8")
    print("wrote results/v2/claims.json and claims.md")


if __name__ == "__main__":
    main()
