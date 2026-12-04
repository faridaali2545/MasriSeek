"""Person 3: the pre-registered primary test and the Holm-corrected secondary family.

  python scripts/12_significance.py --split eg_test --primary S2 B2-5b \
      --secondary S1:B2-5b S1-1b:B2-1b S2:S1 S1:S1-U
"""
import argparse
import json

from common import CFG, p, queries

from masriseek.stats import bootstrap_ci, grouped_randomization_test, holm, paired_randomization_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--primary", nargs=2, required=True, metavar=("SYSTEM", "BASELINE"))
    ap.add_argument("--secondary", nargs="*", default=[], help="pairs as A:B")
    a = ap.parse_args()
    per = json.loads(p("results", "tables", f"{a.split}.per_query.json").read_text())
    groups = {q["qid"]: q["group"] for q in queries(a.split)}
    s = CFG["stats"]
    x, y = a.primary
    prim = paired_randomization_test(per[x], per[y], s["n_perm"], CFG["seed"])
    grp = grouped_randomization_test(per[x], per[y], groups, s["n_perm"], CFG["seed"])
    ci = bootstrap_ci(per[x], per[y], groups, s["n_boot"], s["alpha"], CFG["seed"])
    ok = prim["mean_diff"] >= s["success_delta_mrr"] and prim["p_value"] < s["alpha"]
    print(f"PRIMARY {x} vs {y}: dMRR@10 = {prim['mean_diff']:+.3f}, p = {prim['p_value']:.4f} "
          f"(snippet-grouped p = {grp['p_value']:.4f}), 95% CI [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] "
          f"-> {'SUCCESS' if ok else 'not met'} (needs >= {s['success_delta_mrr']} and p < {s['alpha']})")
    raw = {}
    for pair in a.secondary:
        u, v = pair.split(":")
        raw[pair] = paired_randomization_test(per[u], per[v], s["n_perm"], CFG["seed"])
    adj = holm({k: r["p_value"] for k, r in raw.items()})
    for k, r in raw.items():
        print(f"  {k:22s} d = {r['mean_diff']:+.3f}  p = {r['p_value']:.4f}  Holm p = {adj[k]:.4f}")
    p("results", "tables", f"{a.split}.significance.json").write_text(json.dumps(
        {"primary": prim, "primary_grouped": grp, "primary_ci": ci, "secondary": raw, "holm": adj}, indent=1))


if __name__ == "__main__":
    main()
