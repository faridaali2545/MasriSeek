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
"""
import argparse
import sys

from common import CFG, corpus_of, guard_test, manifest, p, split_index

sys.path.insert(0, str(p("demo")))
from engine import Engine, load_b2_params  # noqa: E402
from service import examples  # noqa: E402

from masriseek.data_sources import AudioSource  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402
from masriseek.io import write_jsonl  # noqa: E402
from masriseek.normalize import normalize  # noqa: E402
from masriseek.verify import plan_candidates, score_candidates  # noqa: E402
from masriseek.whisper_asr import DecodeConfig, WhisperASR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    for split in a.split:
        guard_test(split, a.final)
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
