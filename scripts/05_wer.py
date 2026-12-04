"""Person 3: WER/CER of Whisper's 1-best with the shared normalizer, plus breakdowns.

  python scripts/05_wer.py --split eg_dev
  python scripts/05_wer.py --corpus casablanca_eg_snr10 --split eg_train   # per perturbation condition
"""
import argparse
import json
from collections import defaultdict

from common import corpus_of, ids, manifest, nbest, p

from masriseek.align import cer, count_errors, wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--corpus", default=None, help="N-best cache name if not the split's default")
    a = ap.parse_args()
    base = corpus_of(a.split)
    m = manifest(base)
    nb = nbest(a.corpus or base)
    suffix = "@" + (a.corpus or base).rsplit("_", 1)[1] if a.corpus and a.corpus != base else ""
    refs, hyps, per_utt, groups = [], [], {}, defaultdict(lambda: ([], []))
    nonspeech, nonspeech_text = 0, 0
    for c in ids(a.split):
        rec = nb.get(c + suffix)
        if not rec:
            continue
        r = m[c]["ref_norm"]
        h = sorted(rec["hyps"], key=lambda x: x["rank"])[0]["text_norm"]
        if not r:  # tag-only reference ([music], [noise] ...): not scored, but count what Whisper wrote
            nonspeech += 1
            nonspeech_text += bool(h)
            continue
        refs.append(r)
        hyps.append(h)
        ce = count_errors(list(r), list(h))
        per_utt[c] = {"cer": ce.rate, "flags": rec.get("flags", [])}
        groups[f"gender={m[c]['gender']}"][0].append(r)
        groups[f"gender={m[c]['gender']}"][1].append(h)
    w, ch = wer(refs, hyps), cer(refs, hyps)
    res = {"split": a.split, "cache": a.corpus or base, "n_clips": len(refs), "wer": w.rate, "cer": ch.rate,
           "wer_sdi": [w.sub, w.dele, w.ins], "flagged": sum(bool(v["flags"]) for v in per_utt.values()),
           "nonspeech_skipped": nonspeech, "nonspeech_with_text": nonspeech_text,
           "by_group": {g: {"wer": wer(r, h).rate, "cer": cer(r, h).rate, "n": len(r)} for g, (r, h) in groups.items()}}
    name = a.corpus or base
    out = p("results", "wer", f"{a.split}__{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    p("results", "wer", f"{a.split}__{name}.per_utt.json").write_text(json.dumps(per_utt, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "by_group"}, ensure_ascii=False))
    for g, v in res["by_group"].items():
        print(f"  {g}: WER {v['wer']:.3f} CER {v['cer']:.3f} (n={v['n']})")


if __name__ == "__main__":
    main()
