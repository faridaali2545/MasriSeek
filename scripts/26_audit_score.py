"""v2, workstream A: score the blind listening audit (25_audit_pack.py).

  python scripts/26_audit_score.py --split eg_dev audit/eg_dev/audit_eg_dev_rater1.csv audit/eg_dev/audit_eg_dev_rater2.csv

Per rater: ✓ precision by ear = yes / (yes + no) on the items that had ✓, with its Clopper-Pearson
interval (two-sided 95%, and the one-sided bound the 0.90 claim uses); "unsure" answers are counted
and left out. The same for the items without ✓ (the control). Between the two raters: Cohen's kappa on
yes / no / unsure and on the items both answered yes or no. Consensus: an item is "said" when both say
yes, "not said" when both say no, otherwise disputed. Last, how often the ear agrees with the
transcript label (a check of the relevance rule). Prints numbers only; writes results/v2/audit_<split>.json.
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from common import guard_test, p
from scipy.stats import beta as beta_dist

from masriseek.calibrate import cp_lower


def cp_interval(k: int, n: int) -> list[float | None]:
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def precision(answers: list[str]) -> dict:
    c = Counter(answers)
    k, n = c["yes"], c["yes"] + c["no"]
    return {"yes": c["yes"], "no": c["no"], "unsure": c["unsure"], "missing": c[""],
            "precision": k / n if n else None, "ci95": cp_interval(k, n),
            "one_sided_lower_95": cp_lower(k, n) if n else None}


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two raters over the same items."""
    if not a:
        return None
    cats = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("csv", nargs="+", help="one answers file per rater, downloaded from the audit page")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    key = json.loads(p("audit", a.split, "key.json").read_text())
    items = {x["item"]: x for x in key["items"]}
    raters = {}
    for f in a.csv:
        with open(f, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        name = rows[0]["rater"] if rows else f
        raters[name] = {r["item"]: r["answer"] for r in rows if r["item"] in items}

    report = {"split": a.split, "tau": key["tau"], "provisional": key["provisional"], "items": len(items),
              "raters": {}}
    print(f"{a.split}: {len(items)} items, {sum(x['badge'] for x in items.values())} with ✓ "
          f"(tau {key['tau']:.3f}{', provisional' if key['provisional'] else ''}), raters: {', '.join(raters)}")
    for name, ans in raters.items():
        r = {g: precision([ans.get(i, "") for i, x in items.items() if x["badge"] == (g == "badge")])
             for g in ("badge", "control")}
        report["raters"][name] = r
        for g, v in r.items():
            pr = "n/a" if v["precision"] is None else (
                f"{v['precision']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}], one-sided {v['one_sided_lower_95']:.3f}")
            print(f"  {name:12s} {g:7s} yes {v['yes']:3d} no {v['no']:3d} unsure {v['unsure']:3d} missing "
                  f"{v['missing']:3d} | said by ear {pr}")

    if len(raters) >= 2:
        (n1, r1), (n2, r2) = list(raters.items())[:2]
        both = [i for i in items if r1.get(i) and r2.get(i)]
        yn = [i for i in both if r1[i] in ("yes", "no") and r2[i] in ("yes", "no")]
        report["agreement"] = {"raters": [n1, n2], "items": len(both),
                               "kappa_all": kappa([r1[i] for i in both], [r2[i] for i in both]),
                               "items_yes_no": len(yn), "kappa_yes_no": kappa([r1[i] for i in yn], [r2[i] for i in yn]),
                               "raw_agreement": float(np.mean([r1[i] == r2[i] for i in both])) if both else None}
        cons = {i: ("said" if r1.get(i) == r2.get(i) == "yes" else
                    "not said" if r1.get(i) == r2.get(i) == "no" else "disputed") for i in items}
        badge = [cons[i] for i, x in items.items() if x["badge"]]
        k, n = badge.count("said"), badge.count("said") + badge.count("not said")
        report["consensus_badge"] = {"said": k, "not_said": badge.count("not said"), "disputed": badge.count("disputed"),
                                     "precision": k / n if n else None, "ci95": cp_interval(k, n),
                                     "one_sided_lower_95": cp_lower(k, n) if n else None}
        agree = [(cons[i] == "said") == x["relevant_by_transcript"] for i, x in items.items() if cons[i] != "disputed"]
        report["ear_vs_transcript"] = {"items": len(agree), "agree": float(np.mean(agree)) if agree else None}
        g = report["agreement"]
        c = report["consensus_badge"]
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"  agreement {n1} vs {n2}: {g['items']} items, raw {fmt(g['raw_agreement'])}, kappa {fmt(g['kappa_all'])}"
              f" (yes/no only: {g['items_yes_no']} items, kappa {fmt(g['kappa_yes_no'])})")
        if c["precision"] is not None:
            print(f"  consensus on ✓ items: said {c['said']}, not said {c['not_said']}, disputed {c['disputed']} | "
                  f"precision {c['precision']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}], "
                  f"one-sided {c['one_sided_lower_95']:.3f}")
        e = report["ear_vs_transcript"]
        print(f"  ear agrees with the transcript label on {fmt(e['agree'])} of {e['items']} undisputed items")
    out = p("results", "v2", f"audit_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
