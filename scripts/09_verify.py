"""GPU, Person 2: Whisper verification features for S1's top 20 candidates.

  python scripts/09_verify.py --split eg_dev
  python scripts/09_verify.py --split eg_test --i-am-running-the-final-test
  python scripts/09_verify.py --split eg_dev --top-k 50    # v2 workstream E: cache/verify/eg_dev_top50.jsonl
"""
import argparse
import json

import numpy as np

from common import CFG, corpus_of, guard_test, manifest, p, queries, split_index

from masriseek.data_sources import AudioSource
from masriseek.editmodel import EditModel
from masriseek.io import read_run, write_jsonl
from masriseek.verify import plan_candidates, score_candidates
from masriseek.whisper_asr import DecodeConfig, WhisperASR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--top-k", type=int, default=None, help="v2 (S3): verify more than the frozen top 20")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    k = a.top_k or CFG["verify"]["top_k"]
    idx = {c.clip_id: c for c in split_index(a.split, 5)}
    qs = {q["qid"]: q for q in queries(a.split)}
    run = read_run(p("runs", a.split, "S1.tsv"))
    best = {tuple(key.split("\t")): v for key, v in json.loads(p("runs", a.split, "S1.bestrank.json").read_text()).items()}
    model = EditModel.load(str(p("models", f"{a.model}.npz")))
    if k > CFG["verify"]["top_k"]:  # S1.bestrank.json covers the top 20 only: find the rest the way S1 does
        best = dict(best)
        for qid, items in run.items():
            for cid, _ in items[:k]:
                if (qid, cid) not in best and idx[cid].hyps:
                    c = idx[cid]
                    lp = np.array(c.logprobs[:len(c.hyps)], float) / CFG["stage1"]["tau"]
                    contrib = model.score(qs[qid]["text"], c.hyps) + lp - np.logaddexp.reduce(lp)
                    best[(qid, cid)] = int(np.argmax(contrib))
    rows = plan_candidates(run, qs, idx, best, model, k)
    print(f"{len(rows)} candidates over {len({r['clip_id'] for r in rows})} clips")
    w = CFG["whisper"]
    asr = WhisperASR(DecodeConfig(model_id=w["model_id"], language=w["language"], dtype=w["dtype"]))
    m = manifest(corpus_of(a.split))
    src = AudioSource(a.cache_dir)
    rows = score_candidates(rows, asr, lambda cid: src.get(m[cid]))
    suffix = f"_top{k}" if k != CFG["verify"]["top_k"] else ""
    write_jsonl(p("cache", "verify", f"{a.split}{suffix}.jsonl"), rows)
    pos = [r["delta_tok"] for r in rows if r["label"]]
    neg = [r["delta_tok"] for r in rows if not r["label"]]
    if pos and neg:
        print(f"mean delta_tok: relevant {sum(pos) / len(pos):.3f} vs non-relevant {sum(neg) / len(neg):.3f}")


if __name__ == "__main__":
    main()
