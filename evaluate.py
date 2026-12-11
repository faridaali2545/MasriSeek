"""MasriSeek: evaluate the trained models on the test sets, on CPU, in a few minutes. No training.

  python evaluate.py                 # what `docker run` does
  python evaluate.py --out out/      # also write report.md and the figures to out/

It loads the saved models (the EM error model, the fusion weights, the calibrator and the tuned baseline)
and rebuilds every ranking from Whisper's 5-best of the test clips:

  B2-5b  character n-gram + fuzzy search over the 5-best (the strongest baseline)
  S1     stage 1: the learned error model scores every clip's 5-best
  S2     stage 2: S1's top 20 re-ranked by the fusion of the stage-1 score and Whisper's verification

Whisper large-v3 itself is not run: decoding and verification need a GPU and hours. Its 5-best lists and
its verification scores come from the registered runs, so the numbers here match those runs exactly; each
one is printed next to the registered value. Test sets: Casablanca Egypt test (v1 primary) and the
official MGB-3 test (v2 primary). Then the trust layer, the training curves and the error analysis.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from common import CFG, ids, p, queries, qrels, split_index  # noqa: E402
from trust import probabilities, s2_candidates, top1  # noqa: E402

from masriseek.calibrate import cp_lower  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402
from masriseek.fusion import rerank  # noqa: E402
from masriseek.metrics import evaluate, per_query, rr_at_k  # noqa: E402
from masriseek.search import EditSearcher, FuzzySearcher, run_queries  # noqa: E402
from masriseek.stats import bootstrap_ci, paired_randomization_test  # noqa: E402

SPLITS = {"eg_test": "Casablanca Egypt test (v1 primary)", "mgb3u_test": "Official MGB-3 test (v2 primary)"}
SYSTEMS = ["B2-5b", "S1", "S2"]
REF = json.loads((ROOT / "docker" / "reference.json").read_text(encoding="utf-8"))
DEPTH, TOP_K = CFG["stage1"]["depth"], CFG["verify"]["top_k"]
LINES: list[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    LINES.append(text)


def check(got: float, want: float, tol: float = 1e-9) -> str:
    return "✓ same as the registered run" if abs(got - want) <= tol else f"✗ registered run: {want:.4f}"


# ---- stage 1 in parallel: one EditSearcher per worker process ----
_ES = {}


def _init(split: str) -> None:
    model = EditModel.load(str(p("models", "edit_eg.npz")))
    _ES["s"] = EditSearcher(model, split_index(split, 5), 5, False, CFG["stage1"]["combine"], CFG["stage1"]["tau"])


def _search(text: str):
    return sorted(_ES["s"].search(text), key=lambda t: (-t[1], t[0]))[:DEPTH]


def stage1(split: str, qs: list[dict], workers: int) -> dict:
    with Pool(workers, initializer=_init, initargs=(split,)) as pool:
        items = pool.map(_search, [q["text"] for q in qs], chunksize=4)
    return {q["qid"]: it for q, it in zip(qs, items)}


def runs_for(split: str, workers: int) -> dict:
    qs = queries(split)
    idx = split_index(split, 5)
    b2 = json.loads(p("configs", "tuned_baselines.json").read_text())["B2-5b"]
    runs = {"B2-5b": run_queries(FuzzySearcher(idx, 5, b2["lam"], b2["k1"], b2["b"]), qs, DEPTH)}
    t = time.perf_counter()
    runs["S1"] = stage1(split, qs, workers)
    say(f"  stage 1 scored {len(qs)} queries x {len(idx)} clips in {time.perf_counter() - t:.0f} s ({workers} processes)")
    cands = s2_candidates(split, oof=False)               # fusion of s1 and Whisper's verification, models/fusion.json
    fused = {(q, c): s for q, c, s in cands}
    runs["S2"] = rerank(runs["S1"], fused, TOP_K)
    # the stage-1 scores just computed must be the ones Whisper verified on the GPU
    rows = {(r["qid"], r["clip_id"]): r["s1"] for r in map(json.loads, open(p("cache", "verify", f"{split}.jsonl"), encoding="utf-8"))}
    s1 = {(q, c): s for q, items in runs["S1"].items() for c, s in items[:TOP_K]}
    same = set(s1) == set(rows)
    diff = max(abs(s1[k] - rows[k]) for k in s1 if k in rows)
    say(f"  stage-1 top {TOP_K} = the candidates Whisper verified: {'yes' if same else 'NO'} (largest score difference {diff:.1e})")
    return runs


def figures(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, label in [("edit_eg", "EG-train only (the model used)"), ("edit_eg_pert", "+ noisy copies"),
                        ("edit_eg_mgb3", "+ MGB-3"), ("edit_eg_full", "+ both")]:
        f = p("results", "curves", f"{name}.csv")
        if f.exists():
            rows = list(csv.DictReader(open(f)))
            ax.plot([int(r["iteration"]) for r in rows], [float(r["dev_mrr@10"]) for r in rows], label=label, lw=2)
    ax.set(xlabel="EM iteration", ylabel="EG-dev MRR@10", title="EM training of the error model")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "em_curves.png", dpi=150); plt.close(fig)
    rows = list(csv.DictReader(open(p("results", "curves", "fusion_cv.csv"))))
    ep = sorted({int(r["epoch"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "logloss", "Pairwise log-loss"), (axes[1], "mrr@10", "MRR@10 within the top 20")]:
        for split in ("train", "val"):
            ax.plot(ep, [np.mean([float(r[f"{split}_{key}"]) for r in rows if int(r["epoch"]) == e]) for e in ep],
                    label={"train": "train", "val": "validation"}[split], lw=2)
        ax.set(title=title + " (mean of 5 folds)", xlabel="epoch"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fusion_curves.png", dpi=150); plt.close(fig)


def spark(values: list[float]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    return "".join(bars[int((v - lo) / (hi - lo + 1e-12) * 7)] for v in values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/out") if Path("/out").is_dir() else None,
                    help="folder for report.md and the figures (default: /out when mounted)")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", cpus)))
    a = ap.parse_args()
    t0 = time.perf_counter()
    say("MasriSeek: evaluation of the trained models on the test sets (CPU, no training)")
    say(f"config {CFG['_hash']} (configs/frozen.yaml) | seed {CFG['seed']} | models: edit_eg.npz, fusion.json, "
        f"calibrator.json, tuned_baselines.json")

    say("\n1. Retrieval: MRR@10, Recall@5 and Recall@20 of every system")
    all_runs = {}
    for split, name in SPLITS.items():
        say(f"\n{name}: {len(queries(split))} queries over {len(ids(split))} clips")
        runs = all_runs[split] = runs_for(split, a.workers)
        qr = qrels(split)
        for s in SYSTEMS:
            e = evaluate(runs[s], qr)
            say(f"  {s:6s} MRR@10 {e['mrr@10']:.3f}  R@5 {e['recall@5']:.3f}  R@20 {e['recall@20']:.3f}   "
                f"{check(e['mrr@10'], REF['metrics'][split][s]['mrr@10'])}")

    say("\n2. Registered tests (paired randomization, 10,000 permutations, fixed seed)")
    groups = {q["qid"]: q["group"] for q in queries("mgb3u_test")}
    for split, a_, b_, label in [("eg_test", "S2", "B2-5b", "v1 primary"), ("mgb3u_test", "S2", "B2-5b", "v2 primary P1"),
                                 ("mgb3u_test", "S2", "S1", "S-1, verification helps")]:
        qr = qrels(split)
        pa, pb = per_query(all_runs[split][a_], qr), per_query(all_runs[split][b_], qr)
        t = paired_randomization_test(pa, pb, CFG["stats"]["n_perm"], CFG["seed"])
        ref = REF["tests"][f"{split} {a_} - {b_}"]
        say(f"  {label:26s} {a_} - {b_} on {split}: {t['mean_diff']:+.4f}, p = {t['p_value']:.4f}   "
            f"{check(t['p_value'], ref['p'], 1e-12)}")
        if label == "v2 primary P1":
            ci = bootstrap_ci(pa, pb, groups, CFG["stats"]["n_boot"], seed=CFG["seed"])
            say(f"  {'':26s} 95% CI by snippet: [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] -> not shown (includes 0)")
    say("  v1: significant but under the registered +0.05 target; v2: the gain on the official MGB-3 test is not shown.")

    say("\n3. Trust layer on the official MGB-3 test (calibrated probability, ✓ badge, 'not in the archive')")
    v2 = __import__("yaml").safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["trust"]
    cal = json.loads(p("models", "calibrator.json").read_text())["S2"]
    tau, tau_abs = v2["tau"]["S2"], v2["tau_abs"]["S2"]
    qs = queries("mgb3u_test")
    cq = probabilities(s2_candidates("mgb3u_test", oof=False), qrels("mgb3u_test"), {q["qid"]: q["text"] for q in qs}, cal)
    p1, ok = top1(cq, [q["qid"] for q in qs], qrels("mgb3u_test"))
    badge = p1 >= tau
    k, n = int(ok[badge].sum()), int(badge.sum())
    say(f"  ✓ badge (tau {tau}): {n} of {len(qs)} queries, {k} correct, precision {k / n:.3f}, one-sided 95% bound "
        f"{cp_lower(k, n):.3f} (target 0.90)   {check(cp_lower(k, n), REF['trust']['bound'])}")
    aq = {q["qid"]: q["text"] for q in queries("mgb3u_absent_test")}
    pa, _ = top1(probabilities(s2_candidates("mgb3u_absent_test", oof=False), {}, aq, cal), list(aq), {})
    say(f"  'not in the archive' (tau_abs {tau_abs}): {np.mean(pa < tau_abs):.0%} of {len(pa)} absent phrases, "
        f"{np.mean(p1 < tau_abs):.0%} of present ones   {check(float(np.mean(pa < tau_abs)), REF['trust']['absent_rate'])}")

    say("\n4. Training curves (logged during training; nothing is trained here)")
    import csv
    em = list(csv.DictReader(open(p("results", "curves", "edit_eg.csv"))))
    mrr = [float(r["dev_mrr@10"]) for r in em]
    say(f"  EM error model, EG-dev MRR@10 over {len(em) - 1} iterations: {mrr[0]:.3f} -> {mrr[-1]:.3f}  {spark(mrr)}")
    say(f"  {'':2s}log-likelihood per character (train): {float(em[0]['train_ll_per_char']):.3f} -> {float(em[-1]['train_ll_per_char']):.3f}")
    for name, label in [("edit_eg_pert", "+ noisy copies"), ("edit_eg_mgb3", "+ MGB-3"), ("edit_eg_full", "+ both")]:
        f = p("results", "curves", f"{name}.csv")
        if f.exists():
            last = list(csv.DictReader(open(f)))[-1]
            say(f"  {'':2s}trained with {label:15s} final EG-dev MRR@10 {float(last['dev_mrr@10']):.3f} (worse, so not used)")
    fc = list(csv.DictReader(open(p("results", "curves", "fusion_cv.csv"))))
    ep = sorted({int(r["epoch"]) for r in fc})
    vl = [np.mean([float(r["val_logloss"]) for r in fc if int(r["epoch"]) == e]) for e in ep]
    vm = [np.mean([float(r["val_mrr@10"]) for r in fc if int(r["epoch"]) == e]) for e in ep]
    say(f"  Fusion, 5-fold CV on EG-dev, validation log-loss over {len(ep)} epochs: {vl[0]:.4f} -> {vl[-1]:.4f}  {spark(vl)}")
    say(f"  {'':2s}validation MRR@10 within the top 20: {vm[0]:.3f} -> {vm[-1]:.3f}  {spark(vm)}")
    conf = [line.rstrip("\n").split("\t") for line in open(p("results", "curves", "edit_eg.confusions.tsv"), encoding="utf-8")]
    say("  The error model's most likely edits (query letter -> what Whisper writes, probability):")
    show = {" ": "space", "<del>": "nothing"}
    say("    " + "   ".join(f"{show.get(a_, a_)} -> {show.get(b_, b_)} {float(pr):.2f}" for a_, b_, pr in conf[:8]))

    say("\n5. Error analysis: the 30 worst Egypt-test queries of S2, by cause")
    ea = importlib.util.spec_from_file_location("ea", ROOT / "scripts" / "15_error_analysis.py")
    mod = importlib.util.module_from_spec(ea)
    ea.loader.exec_module(mod)
    from common import nbest
    run, base, s1 = all_runs["eg_test"]["S2"], all_runs["eg_test"]["B2-5b"], all_runs["eg_test"]["S1"]
    qr, qd, nb = qrels("eg_test"), {q["qid"]: q for q in queries("eg_test")}, nbest("casablanca_eg")

    def rr(r, q):
        return rr_at_k([c for c, _ in r.get(q, [])], qr[q], 10)
    order = sorted(qr, key=lambda q: (rr(run, q), rr(run, q) - rr(base, q), q))
    causes = Counter()
    for q in [q for q in order if rr(run, q) < 1.0][:30]:
        rel, ranked = qr[q], [c for c, _ in run[q]]
        sim_rel = max(mod.best_sim(qd[q]["text"], nb.get(c)) for c in rel)
        sim_top = mod.best_sim(qd[q]["text"], nb.get(ranked[0])) if ranked[0] not in rel else 0.0
        causes["whisper-missed" if sim_rel < 60 else "not-in-top-20" if not any(c in rel for c, _ in s1[q][:20])
               else "lookalike-above" if sim_top >= 90 else "reranked-low"] += 1
    expl = {"whisper-missed": "nothing close to the query in any of Whisper's 5 guesses",
            "not-in-top-20": "Whisper wrote something close, stage 1 missed it",
            "lookalike-above": "a near-identical phrase in a wrong clip ranked first",
            "reranked-low": "in the top 20, but ranked below 10"}
    for c in mod.CAUSES:
        say(f"  {c:16s} {causes[c]:3d}  {expl[c]}")
    same = all(causes[c] == REF["error_analysis"][c] for c in mod.CAUSES)
    say(f"  {'✓ same as the registered run' if same else '✗ differs from the registered run'}")

    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        figures(a.out)
        say(f"\nFigures and this report written to {a.out}: em_curves.png, fusion_curves.png, report.md")
    say(f"\nDone in {time.perf_counter() - t0:.0f} s.")
    if a.out:
        (a.out / "report.md").write_text("```\n" + "\n".join(LINES) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
