"""v2, workstream D (CPU once decoded): error models across eight Arabic dialects (L4, L6) and claim S-4.

  python scripts/22_dialect_matrix.py train                                      # six edit_<d> models (EM)
  python scripts/22_dialect_matrix.py run --i-am-running-the-final-test          # S1, 8 models x 8 test sets
  python scripts/22_dialect_matrix.py score --i-am-running-the-final-test        # the matrix and S-4

train: one EM error model per new dialect on <d>_train, through 07_train_em.py with the character budget
of ma_train, the budget v1's Q3 models used (equal budgets for all eight; CHANGES.md). Egypt and
Morocco reuse q3_eg and q3_ma. Needs the dialects' N-best (gpu_jobs.ipynb job C).

run: S1 with every model on every dialect's test split (08_stage1.py --only S1 --model <m>), so
runs/<d>_test/S1__<model>.tsv. eg_test and ma_test are included: the Egypt column is post-hoc and
the Morocco cell is S-3's comparison.

score: MRR@10 matrix (rows: model, columns: test set). S-4: on the six untouched dialects, the mean
over dialects of MRR@10(in-dialect model) - MRR@10(q3_eg); two-sided sign-flip permutation in which
the per-query differences flip sign together within each query group (snippet) of each dialect. The
exact dialect-level test (2^6 = 64 sign patterns) is printed beside it; on its own it cannot reach
p < 0.031. Writes results/v2/dialect_matrix.json.
"""
import argparse
import itertools
import json
import subprocess
import sys

import numpy as np
from common import CFG, guard_test, p, qrels, queries

from masriseek.io import read_run
from masriseek.metrics import per_query

DIALECTS = ["eg", "ma", "dz", "jo", "mr", "ps", "ae", "ye"]
NEW = ["dz", "jo", "mr", "ps", "ae", "ye"]


def model_of(d: str) -> str:
    return {"eg": "q3_eg", "ma": "q3_ma"}.get(d, f"edit_{d}")


def sh(args: list[str]) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable] + args, check=True, cwd=p())


def cmd_train(a):
    for d in NEW:
        if p("models", f"{model_of(d)}.npz").exists():
            print(f"{model_of(d)} exists")
            continue
        sh(["scripts/07_train_em.py", "--name", model_of(d), "--train", f"{d}_train", "--dev", f"{d}_dev",
            "--budget-from", "ma_train"])


def cmd_run(a):
    for t in DIALECTS:
        for d in DIALECTS:
            m = model_of(d)
            if not p("runs", f"{t}_test", f"S1__{m}.tsv").exists():
                sh(["scripts/08_stage1.py", "--split", f"{t}_test", "--only", "S1", "--model", m,
                    "--i-am-running-the-final-test"])


def signflip_grouped(diffs: dict[str, dict[str, float]], groups: dict[str, dict[str, str]], n_perm: int,
                     seed: int) -> dict:
    """Two-sided test of mean over dialects of the mean per-query difference; signs flip per group."""
    rng = np.random.default_rng(seed)
    parts = []
    for d, dq in diffs.items():
        g = groups[d]
        labels = sorted({g[q] for q in dq})
        index = {lab: i for i, lab in enumerate(labels)}
        parts.append((np.array([dq[q] for q in dq]), np.array([index[g[q]] for q in dq]), len(labels)))
    obs = float(np.mean([v.mean() for v, _, _ in parts]))
    count = 0
    for _ in range(n_perm):
        stat = np.mean([(v * rng.choice([-1.0, 1.0], k)[gi]).mean() for v, gi, k in parts])
        count += abs(stat) >= abs(obs) - 1e-12
    return {"mean_of_dialect_diffs": obs, "p_two_sided": (count + 1) / (n_perm + 1), "n_perm": n_perm}


def signflip_exact(values: list[float]) -> float:
    obs = abs(np.mean(values))
    pats = list(itertools.product([-1, 1], repeat=len(values)))
    return float(np.mean([abs(np.mean(np.array(s) * values)) >= obs - 1e-12 for s in pats]))


def cmd_score(a):
    mrr, per = {}, {}
    for t in DIALECTS:
        rel = qrels(f"{t}_test")
        for d in DIALECTS:
            f = p("runs", f"{t}_test", f"S1__{model_of(d)}.tsv")
            if f.exists():
                per[(d, t)] = per_query(read_run(f), rel)
                mrr[(d, t)] = float(np.mean(list(per[(d, t)].values())))
    print("MRR@10, S1 (rows: error model trained on; columns: test set)")
    print("model  " + " ".join(f"{t:>6s}" for t in DIALECTS))
    for d in DIALECTS:
        print(f"{d:6s} " + " ".join(f"{mrr[(d, t)]:6.3f}" if (d, t) in mrr else "     -" for t in DIALECTS))
    report = {"mrr@10": {f"{d}->{t}": v for (d, t), v in mrr.items()}}
    if all((d, d) in per and ("eg", d) in per for d in NEW):
        diffs = {d: {q: per[(d, d)][q] - per[("eg", d)][q] for q in per[(d, d)]} for d in NEW}
        groups = {d: {q["qid"]: q["group"] for q in queries(f"{d}_test")} for d in NEW}
        s4 = signflip_grouped(diffs, groups, CFG["stats"]["n_perm"], CFG["seed"])
        per_d = {d: float(np.mean(list(v.values()))) for d, v in diffs.items()}
        s4["per_dialect_diff"] = per_d
        s4["exact_dialect_level_p"] = signflip_exact(list(per_d.values()))
        report["S-4"] = s4
        print(f"S-4: in-dialect - Egyptian model, mean of six = {s4['mean_of_dialect_diffs']:+.4f}, p "
              f"{s4['p_two_sided']:.4f} (group sign flips); dialect-level exact p {s4['exact_dialect_level_p']:.3f}")
        print("     " + ", ".join(f"{d} {v:+.3f}" for d, v in per_d.items()))
    out = p("results", "v2", "dialect_matrix.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "run", "score"])
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    if a.cmd != "train":
        guard_test("any_test", a.final)
    {"train": cmd_train, "run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
