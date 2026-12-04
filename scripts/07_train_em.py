"""Person 2: train the Egyptian error model with EM and log the training curves.

  # main model: EG-train only (chosen on EG-dev, see CHANGES.md)
  python scripts/07_train_em.py --name edit_eg --train eg_train
  # ablations: the planned recipe and its two parts
  python scripts/07_train_em.py --name edit_eg_full --train eg_train --extra mgb3 --perturbed snr10 phone
  python scripts/07_train_em.py --name edit_eg_pert --train eg_train --perturbed snr10 phone
  python scripts/07_train_em.py --name edit_eg_mgb3 --train eg_train --extra mgb3
  # Q3 (equal character budgets)
  python scripts/07_train_em.py --name q3_eg --train eg_train --budget-from ma_train
  python scripts/07_train_em.py --name q3_ma --train ma_train --budget-from ma_train

Curves: results/curves/<name>.csv and .png (train and dev log-likelihood per character, dev MRR@10).
"""
import argparse
import csv

from common import CFG, corpus_of, ids, manifest, nbest, p, qrels, queries, split_index

from masriseek.editmodel import EditModel
from masriseek.metrics import evaluate
from masriseek.pairs import char_budget, em_pairs, subsample_to_budget, transcript_pairs
from masriseek.search import EditSearcher, run_queries


def utt_pairs(split: str, suffix: str = "") -> list[tuple[str, str]]:
    base = corpus_of(split)
    m = manifest(base)
    nb = nbest(base + (f"_{suffix}" if suffix else ""))
    if suffix:
        nb = {k.split("@")[0]: v for k, v in nb.items()}
    return transcript_pairs(m, nb, ids(split))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="eg_train")
    ap.add_argument("--dev", default="eg_dev")
    ap.add_argument("--extra", nargs="*", default=[], help="extra corpora used whole, e.g. mgb3")
    ap.add_argument("--perturbed", nargs="*", default=[], help="perturbation caches of the train split")
    ap.add_argument("--budget-from", default=None, help="subsample utterances to this split's character count")
    a = ap.parse_args()
    e = CFG["em"]
    utt = utt_pairs(a.train)
    for cond in a.perturbed:
        utt += utt_pairs(a.train, cond)
    for corpus in a.extra:
        m, nb = manifest(corpus), nbest(corpus)
        held = p("data", "splits", f"{corpus}_train.txt")
        # With a hold-out (02_splits.py --corpus mgb3) only its train side may become pairs.
        clip_ids = ids(f"{corpus}_train") if held.exists() else sorted(m)
        utt += transcript_pairs(m, nb, clip_ids)
    if a.budget_from:
        utt = subsample_to_budget(utt, char_budget(utt_pairs(a.budget_from)), seed=CFG["seed"])
    train = em_pairs(utt, e["max_chunk_chars"])
    dev = em_pairs(utt_pairs(a.dev), e["max_chunk_chars"])
    print(f"{len(utt)} utterance pairs -> {len(train)} chunk pairs ({char_budget(train)} chars); dev {len(dev)}")

    dev_idx, dev_q, dev_qr = split_index(a.dev, 5), queries(a.dev), qrels(a.dev)
    s1 = CFG["stage1"]
    rows = []

    def log(it, model, step):
        es = EditSearcher(model, dev_idx, s1["n_best"], s1["scoring"] == "viterbi", s1["combine"], s1["tau"])
        mrr = evaluate(run_queries(es, dev_q, 20), dev_qr)["mrr@10"]
        rows.append({"iteration": it, "train_ll_per_char": step.train_ll_per_char,
                     "dev_ll_per_char": step.dev_ll_per_char, "dev_mrr@10": mrr})
        print(f"iter {it:2d} | train LL/char {step.train_ll_per_char:.4f} | dev LL/char {step.dev_ll_per_char:.4f} "
              f"| dev MRR@10 {mrr:.3f}", flush=True)

    if e.get("init", "flat") == "flat":
        model = EditModel.init_flat(train)
    else:
        model = EditModel.init_from_pairs(train, smoothing=e["smoothing"])
    model.fit(train, dev, n_iter=e["n_iter"], smoothing=e["smoothing"], batch_size=e["batch_size"],
              tol=e.get("tol", 0.0), callback=log)
    p("models").mkdir(exist_ok=True)
    model.save(str(p("models", f"{a.name}.npz")))
    out = p("results", "curves", f"{a.name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(p("results", "curves", f"{a.name}.confusions.tsv"), "w", encoding="utf-8") as f:
        for x, y, prob in model.top_confusions(40):
            f.write(f"{x}\t{y or '<del>'}\t{prob:.4f}\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        it = [r["iteration"] for r in rows]
        ax[0].plot(it, [r["train_ll_per_char"] for r in rows], label="train")
        ax[0].plot(it, [r["dev_ll_per_char"] for r in rows], label="dev")
        ax[0].set_xlabel("EM iteration")
        ax[0].set_ylabel("log-likelihood per character (nats)")
        ax[0].legend()
        ax[1].plot(it, [r["dev_mrr@10"] for r in rows])
        ax[1].set_xlabel("EM iteration")
        ax[1].set_ylabel("dev MRR@10")
        fig.tight_layout()
        fig.savefig(p("results", "curves", f"{a.name}.png"), dpi=150)
    except ImportError:
        pass
    print(f"saved models/{a.name}.npz and {out}")


if __name__ == "__main__":
    main()
