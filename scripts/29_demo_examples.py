"""v2, demo (GPU, one run per demo index): Whisper verification of the demo's example phrases.

  python scripts/29_demo_examples.py --split eg_dev
  python scripts/29_demo_examples.py --split eg_test mgb3u_test --i-am-running-the-final-test   # after the run

The example chips of the showcase site (demo/examples.txt, hand-written natural phrases, else the v1 list in
demo/service.py) have no labels, so 09_verify.py never scores them and the site would run them as S1 on a CPU
laptop. This script does what 09_verify.py does for those phrases: S1's top 20 on the split's index (the same
Engine the site uses), the splice of each phrase into its best hypothesis, and Whisper's teacher-forced score.
It writes cache/verify/examples_<split>.jsonl in 09_verify's row format; demo/service.py reads it with the
split's own cache, so the chips get full S2, probabilities and the seal. No relevance labels are read or
written (label is 0 on every row), so nothing here scores a test set.

  python scripts/29_demo_examples.py --score --split eg_dev
  python scripts/29_demo_examples.py --score --split eg_test --i-am-running-the-final-test   # descriptive, post-hoc

--score (CPU, after the runs above; added 12 Dec 2026, descriptive only) looks at the hand-written phrases the
way the proposal planned ("for the demo and qualitative analysis"): which of them are said in the index, by the
frozen relevance rule on the human transcripts, how B2-5b, S1 and S2 rank those, and what the frozen trust
layer answers for the rest (a check, "not in these recordings", or neither). Numbers only, to
results/v2/examples_<split>.json. Too few phrases for a test; nothing here is a claim.
"""
import argparse
import sys

from common import CFG, corpus_of, guard_test, manifest, p, split_index

sys.path.insert(0, str(p("demo")))
from engine import Engine, load_b2_params  # noqa: E402
from service import examples  # noqa: E402
from trust import probabilities, s2_candidates, top1  # noqa: E402

from masriseek.data_sources import AudioSource  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402
from masriseek.io import write_jsonl  # noqa: E402
from masriseek.normalize import normalize  # noqa: E402
from masriseek.verify import plan_candidates, score_candidates  # noqa: E402
from masriseek.whisper_asr import DecodeConfig, WhisperASR  # noqa: E402


def score(split: str) -> None:
    """Descriptive look at the hand-written phrases on one index (see --score above)."""
    import json

    import numpy as np
    import yaml

    from masriseek.fusion import rerank
    from masriseek.io import read_jsonl
    from masriseek.metrics import rr_at_k
    from masriseek.queries import ClipText, PhraseIndex
    from masriseek.search import FuzzySearcher, run_queries
    from common import ids

    rows = read_jsonl(p("cache", "verify", f"examples_{split}.jsonl"))
    text = {}
    for r in rows:                                  # the phrase each cached query id was verified with
        text.setdefault(r["qid"], normalize(r["query_raw"]))
    if set(text.values()) != {normalize(x) for x in examples()}:
        raise SystemExit(f"demo/examples.txt changed since cache/verify/examples_{split}.jsonl was written: run it again")
    m = manifest(corpus_of(split))
    pidx = PhraseIndex([ClipText.from_raw(c, m[c]["ref_raw"]) for c in ids(split)])
    rel = {q: pidx.relevant(t) for q, t in text.items()}
    b2p = load_b2_params(str(p("configs", "tuned_baselines.json")))
    runs = {"B2-5b": run_queries(FuzzySearcher(split_index(split, 5), 5, b2p["lam"], b2p["k1"], b2p["b"]),
                                 [{"qid": q, "text": t} for q, t in text.items()], 100)}
    s1 = {}
    for r in rows:
        s1.setdefault(r["qid"], []).append((r["clip_id"], r["s1"]))
    runs["S1"] = {q: sorted(v, key=lambda t: (-t[1], t[0])) for q, v in s1.items()}
    cands = s2_candidates(f"examples_{split}", oof=False)
    runs["S2"] = rerank(runs["S1"], {(q, c): v for q, c, v in cands}, CFG["verify"]["top_k"])
    present = [q for q in text if rel[q]]
    out = {"split": split, "phrases": len(text), "said_in_index": len(present),
           "relevant_clips_per_said_phrase": sorted(len(rel[q]) for q in present), "systems": {}}
    for name, run in runs.items():
        rr = [rr_at_k([c for c, _ in run.get(q, [])], rel[q], 10) for q in present]
        out["systems"][name] = {"mrr@10": float(np.mean(rr)) if rr else None,
                                "first_right": sum(1 for q in present if run.get(q) and run[q][0][0] in rel[q])}
    trust = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["trust"]
    cal = json.loads(p("models", "calibrator.json").read_text())["S2"]
    qids = list(text)
    p1, ok = top1(probabilities(cands, rel, text, cal), qids, rel)
    said = np.array([bool(rel[q]) for q in qids])
    check, absent = p1 >= trust["tau"]["S2"], p1 < trust["tau_abs"]["S2"]
    out["trust"] = {"said": {"n": int(said.sum()), "check": int((check & said).sum()), "check_right": int((check & said & ok).sum()),
                             "not_in_archive": int((absent & said).sum())},
                    "not_said": {"n": int((~said).sum()), "check": int((check & ~said).sum()),
                                 "not_in_archive": int((absent & ~said).sum())}}
    f = p("results", "v2", f"examples_{split}.json")
    f.write_text(json.dumps(out, indent=1))
    t = out["trust"]
    print(f"{split}: {len(present)} of {len(text)} phrases are said in the index | " + " | ".join(
        f"{k} MRR@10 {v['mrr@10']:.3f} ({v['first_right']} first)" for k, v in out["systems"].items() if v["mrr@10"] is not None))
    print(f"  not said ({t['not_said']['n']}): 'not in these recordings' {t['not_said']['not_in_archive']}, check {t['not_said']['check']}"
          f" | said ({t['said']['n']}): check {t['said']['check']} ({t['said']['check_right']} right), "
          f"'not in these recordings' {t['said']['not_in_archive']}")
    print(f"wrote {f.relative_to(p())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--score", action="store_true", help="CPU: describe the phrases against the transcripts (see above)")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    for split in a.split:
        guard_test(split, a.final)
    if a.score:
        for split in a.split:
            score(split)
        return
    phrases = examples()
    print(f"{len(phrases)} example phrases")
    model = EditModel.load(str(p("models", f"{a.model}.npz")))
    w = CFG["whisper"]
    asr = WhisperASR(DecodeConfig(model_id=w["model_id"], language=w["language"], dtype=w["dtype"]))
    src = AudioSource(a.cache_dir)
    k = CFG["verify"]["top_k"]
    for split in a.split:
        idx = split_index(split, 5)
        eng = Engine(idx, model, load_b2_params(str(p("configs", "tuned_baselines.json"))), k)
        run, qs, best = {}, {}, {}
        for n, text in enumerate(phrases):
            qid = f"example-{n:03d}"
            res = eng.search(text)
            run[qid] = res["masriseek_top"][:k]
            qs[qid] = {"qid": qid, "text": normalize(text), "text_raw": text, "relevant": []}
            best.update({(qid, cid): b for cid, b in res["best_rank"].items()})
        rows = plan_candidates(run, qs, {c.clip_id: c for c in idx}, best, model, k)
        print(f"{split}: {len(rows)} candidates over {len({r['clip_id'] for r in rows})} clips")
        m = manifest(corpus_of(split))
        rows = score_candidates(rows, asr, lambda cid: src.get(m[cid]))
        out = p("cache", "verify", f"examples_{split}.jsonl")
        write_jsonl(out, rows)
        print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
