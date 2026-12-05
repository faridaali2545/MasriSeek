"""v2, workstream A (CPU): who does it fail for (L1). Per-clip covariates, strata and the S2 - B2 gap.

  python scripts/19_covariates.py --split eg_dev                                   # fixes the cut-points
  python scripts/19_covariates.py --split mgb3_test --i-am-running-the-final-test  # v2 development set

Per clip (cache/covariates/<corpus>.jsonl, computed once from the audio): WADA-SNR, duration, speaking
rate (reference characters per second), gender (Casablanca), genre (MGB-3), code-switching (Latin script
in the reference) and the character errors of Whisper's 1-best. Median F0 joins from workstream C.

A query takes the covariates of its anchor clip, the clip it was drawn from. Tertile cut-points of SNR,
duration and speaking rate are fixed on eg_dev (results/v2/strata_cuts.json) and reused everywhere.
Per stratum: MRR@10 of S2 and B2-5b and their difference with a bootstrap interval clustered by query
group; strata under ``min_stratum_queries`` queries or ``min_stratum_clusters`` groups are listed without
one (a cluster bootstrap over one programme has no spread). CER by gender: Poisson GEE of the
character errors on gender, offset log(reference characters), clustered by the clip's group.
Prints counts and numbers only (public repo).
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, corpus_of, guard_test, ids, manifest, nbest, p, qrels, queries

from masriseek.align import count_errors
from masriseek.covariates import speaking_rate, stratum, tertile_cuts, wada_snr
from masriseek.data_sources import SR, AudioSource, MGB3_HF, load_hf, mgb3_programme
from masriseek.io import read_run, read_jsonl, write_jsonl
from masriseek.metrics import per_query
from masriseek.stats import bootstrap_ci

NUMERIC = ("snr", "duration", "rate")


def genres(corpus: str, m: dict) -> dict[str, str | None]:
    """Genre per clip: MGB-3 programme names start with it ("comedy_75" -> "comedy")."""
    if corpus == "mgb3":  # the HF copy keeps the programme only in its audio file names
        paths = load_hf(MGB3_HF, None, "train").data.column("audio").combine_chunks().field("path").to_pylist()
        return {c: mgb3_programme(paths[r["hf_index"]]).split("_")[0] for c, r in m.items()}
    if corpus == "mgb3u":
        return {c: r["group"].split("_")[0] for c, r in m.items()}
    return {c: None for c in m}


def clip_covariates(split: str) -> dict[str, dict]:
    corpus = corpus_of(split)
    path = p("cache", "covariates", f"{corpus}.jsonl")
    have = {r["clip_id"]: r for r in read_jsonl(path)} if path.exists() else {}
    todo = [c for c in ids(split) if c not in have]
    if todo:
        m, nb = manifest(corpus), nbest(corpus)
        gen = genres(corpus, m)
        src = AudioSource()
        print(f"computing covariates for {len(todo)} clips of {corpus} (audio from the local HF cache)")
        for i, c in enumerate(todo):
            r, x = m[c], src.get(m[c])
            dur = r["duration"] if r["duration"] > 0 else len(x) / SR
            ref = r["ref_norm"]
            hyp = sorted(nb[c]["hyps"], key=lambda h: h["rank"])[0]["text_norm"] if c in nb else None
            ce = count_errors(list(ref), list(hyp)) if ref and hyp is not None else None
            have[c] = {"clip_id": c, "snr": wada_snr(x), "duration": round(float(dur), 3),
                       "rate": speaking_rate(ref, dur), "gender": r.get("gender", "Missing"),
                       "genre": gen.get(c), "code_switch": bool(r.get("has_latin")),
                       "nonspeech": bool(r.get("nonspeech")),
                       "char_errors": ce.errors if ce else None, "ref_chars": ce.n_ref if ce else None}
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}")
        write_jsonl(path, list(have.values()))
    return {c: have[c] for c in ids(split)}


def gap_by_stratum(labels: dict[str, str], s2: dict, b2: dict, groups: dict, min_q: int, min_g: int,
                   n_boot: int) -> dict:
    out = {}
    order = {"low": 0, "mid": 1, "high": 2, "missing": 9}
    for lab in sorted(set(labels.values()), key=lambda x: (order.get(x, 5), x)):
        qs = [q for q, v in labels.items() if v == lab and q in s2]
        a, b = {q: s2[q] for q in qs}, {q: b2[q] for q in qs}
        row = {"queries": len(qs), "clusters": len({groups[q] for q in qs}), "mrr_s2": float(np.mean(list(a.values()))) if qs else None,
               "mrr_b2": float(np.mean(list(b.values()))) if qs else None}
        if len(qs) >= min_q and row["clusters"] >= min_g:
            row.update(bootstrap_ci(a, b, {q: groups[q] for q in qs}, n_boot=n_boot, seed=CFG["seed"]))
        elif qs:
            row["mean_diff"] = row["mrr_s2"] - row["mrr_b2"]
        out[lab] = row
    return out


def cer_gee(cov: dict[str, dict], m: dict) -> dict | None:
    """Rate ratio of character errors, F against M, from a Poisson GEE clustered by clip group."""
    import statsmodels.api as sm
    rows = [(r["char_errors"], r["ref_chars"], r["gender"], m[c]["group"]) for c, r in cov.items()
            if r["gender"] in ("F", "M") and r["ref_chars"] and r["char_errors"] is not None]
    if len({g for _, _, g, _ in rows}) < 2:
        return None
    y = np.array([e for e, _, _, _ in rows], float)
    off = np.log([n for _, n, _, _ in rows])
    X = sm.add_constant(np.array([[1.0 if g == "F" else 0.0] for _, _, g, _ in rows]))
    fit = sm.GEE(y, X, groups=[gr for _, _, _, gr in rows], family=sm.families.Poisson(), offset=off,
                 cov_struct=sm.cov_struct.Exchangeable()).fit()
    lo, hi = fit.conf_int()[1]
    cer = {g: float(sum(e for e, _, gg, _ in rows if gg == g) / sum(n for _, n, gg, _ in rows if gg == g))
           for g in ("F", "M")}
    return {"clips": {g: sum(1 for r in rows if r[2] == g) for g in ("F", "M")},
            "cer": cer, "rate_ratio_F_vs_M": float(np.exp(fit.params[1])),
            "ci_low": float(np.exp(lo)), "ci_high": float(np.exp(hi)), "p": float(fit.pvalues[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))
    min_q, min_g = v2["trust"]["min_stratum_queries"], v2["trust"]["min_stratum_clusters"]
    n_boot = CFG["stats"]["n_boot"]
    cov = clip_covariates(a.split)

    cuts_file = p("results", "v2", "strata_cuts.json")
    if a.split == "eg_dev":
        speech = [r for r in cov.values() if not r["nonspeech"]]
        cuts = {k: tertile_cuts([r[k] for r in speech]) for k in NUMERIC}
        cuts_file.parent.mkdir(parents=True, exist_ok=True)
        cuts_file.write_text(json.dumps(cuts, indent=1))
        print("cut-points fixed on eg_dev: " + ", ".join(f"{k} {v[0]:.2f} / {v[1]:.2f}" for k, v in cuts.items()))
    cuts = json.loads(cuts_file.read_text())

    qs, qr = queries(a.split), qrels(a.split)
    groups = {q["qid"]: q["group"] for q in qs}
    s2_run = "S2-cv" if a.split == "eg_dev" else "S2"   # eg_dev: out-of-fold fusion, as in v1
    s2 = per_query(read_run(p("runs", a.split, f"{s2_run}.tsv")), qr)
    b2 = per_query(read_run(p("runs", a.split, "B2-5b.tsv")), qr)
    anchor = {q["qid"]: cov[q["anchor"]] for q in qs}
    labels = {k: {q: stratum(r[k], cuts[k]) for q, r in anchor.items()} for k in NUMERIC}
    labels["gender"] = {q: r["gender"] for q, r in anchor.items()}
    labels["code_switch"] = {q: "latin" if r["code_switch"] else "arabic_only" for q, r in anchor.items()}
    if any(r["genre"] for r in anchor.values()):
        labels["genre"] = {q: r["genre"] or "missing" for q, r in anchor.items()}

    report = {"split": a.split, "s2_run": s2_run, "cuts": cuts, "queries": len(qs), "strata": {}}
    print(f"\n{a.split}: {len(qs)} queries | MRR@10 {s2_run} {np.mean(list(s2.values())):.3f}, "
          f"B2-5b {np.mean(list(b2.values())):.3f}")
    for k, lab in labels.items():
        rows = gap_by_stratum(lab, s2, b2, groups, min_q, min_g, n_boot)
        report["strata"][k] = rows
        print(f"  {k}")
        for s, r in rows.items():
            ci = f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" if "ci_low" in r else "(too few for an interval)"
            print(f"    {s:12s} n={r['queries']:4d} g={r['clusters']:3d}  S2 {r['mrr_s2']:.3f}  B2 {r['mrr_b2']:.3f}  "
                  f"diff {r['mean_diff']:+.3f} {ci}")
    gee = cer_gee(cov, manifest(corpus_of(a.split)))
    if gee:
        report["cer_by_gender"] = gee
        print(f"  CER by gender: F {gee['cer']['F']:.3f}, M {gee['cer']['M']:.3f} | rate ratio F/M "
              f"{gee['rate_ratio_F_vs_M']:.2f} [{gee['ci_low']:.2f}, {gee['ci_high']:.2f}], p {gee['p']:.3f}")
    num = {k: [r[k] for r in cov.values() if r[k] is not None and np.isfinite(r[k])] for k in NUMERIC}
    report["clip_summary"] = {k: {"n": len(v), "median": float(np.median(v))} for k, v in num.items()}
    print("  clips: " + ", ".join(f"{k} median {s['median']:.2f} (n {s['n']})" for k, s in report["clip_summary"].items()))
    out = p("results", "v2", f"covariates_{a.split}.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
