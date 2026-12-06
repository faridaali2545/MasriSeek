"""v2, workstream C (CPU): pitch, energy and text features per clip, and the punctuation labels.

  python scripts/20_prosody.py --split eg_qdev        # the 641 snippet-clean EG validation clips
  python scripts/20_prosody.py --split ma_qdev        # Morocco validation, same rule
  python scripts/20_prosody.py --split eg_test --i-am-running-the-final-test   # after the spec-v2 tag

<code>_qdev = the validation clips of that Casablanca dialect whose snippet never appears in its test
split (no speaker or context shared with the test). The IDs are written to data/splits/<code>_qdev.txt
the first time. Nonspeech clips are skipped.

Per clip (cache/prosody/<corpus>.jsonl, private: derived from the audio and transcripts): the
punctuation label (Q/S/E, lexical or unmarked) from the human transcript; pitch features in Hz,
semitones and z-scores; energy slope; voiced ratio; the pYIN cross-check; text features and speaking
rate from Whisper's 1-best. Prints counts and summary numbers only.
"""
import argparse

import numpy as np
import yaml
from common import corpus_of, guard_test, ids, manifest, nbest, p

from masriseek.data_sources import SR, AudioSource
from masriseek.io import read_jsonl, write_jsonl
from masriseek.prosody import (QWORDS_EG, QWORDS_MA, intensity_track, pitch_features, pitch_track,
                               pyin_disagreement, question_label, text_features)


def make_qdev(split: str) -> None:
    f = p("data", "splits", f"{split}.txt")
    if f.exists():
        return
    m = manifest(corpus_of(split))
    test_groups = {r["group"] for r in m.values() if r["split"] == "test"}
    keep = sorted(c for c, r in m.items() if r["split"] == "validation" and r["group"] not in test_groups)
    f.write_text("\n".join(keep) + "\n")
    print(f"wrote {f.relative_to(p())}: {len(keep)} clips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--no-pyin", action="store_true", help="skip the pYIN cross-check (slow)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    if a.split.endswith("_qdev"):
        make_qdev(a.split)
    cfg = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["prosody"]
    corpus = corpus_of(a.split)
    qwords = QWORDS_MA if corpus == "casablanca_ma" else QWORDS_EG
    m, nb = manifest(corpus), nbest(corpus)
    path = p("cache", "prosody", f"{corpus}.jsonl")
    have = {r["clip_id"]: r for r in read_jsonl(path)} if path.exists() else {}
    # new clips, and clips whose N-best has arrived since their text features were left empty
    todo = [c for c in ids(a.split) if not m[c]["nonspeech"]
            and (c not in have or (not have[c].get("decoded", True) and c in nb))]
    src = AudioSource(a.cache_dir)
    print(f"{a.split}: {len(todo)} clips to process ({len(ids(a.split))} in the split)")
    for i, c in enumerate(todo):
        r, x = m[c], src.get(m[c])
        t, f = pitch_track(x, SR, tuple(cfg["first_pass_hz"][r["gender"]]),
                           cfg["second_pass"]["floor_q25_factor"], cfg["second_pass"]["ceiling_q75_factor"],
                           cfg["time_step_s"])
        ti, db = intensity_track(x, SR, cfg["time_step_s"])
        feats = pitch_features(t, f, ti, db, tuple(cfg["final_slope_windows_s"]), cfg["min_voiced_ratio"])
        if feats["pitch_ok"] and not a.no_pyin:
            feats.update(pyin_disagreement(x, SR, t, f, **cfg["pyin"]))
        dur = len(x) / SR
        if c in nb:
            hyp = sorted(nb[c]["hyps"], key=lambda h: h["rank"])[0]
            text = {**text_features(hyp["text_raw"], qwords),
                    "hyp_rate": len(hyp["text_norm"].replace(" ", "")) / dur if dur > 0 else None}
        else:  # not decoded yet: no text features (never zeros), so 21_question.py can refuse the clip
            text = {k: None for k in text_features("", qwords)} | {"hyp_rate": None}
        have[c] = {"clip_id": c, "group": r["group"], "gender": r["gender"], "duration": round(dur, 3),
                   "decoded": c in nb, **question_label(r["ref_raw"], qwords), **feats, **text}
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)}")
            write_jsonl(path, list(have.values()))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, list(have.values()))

    rows = [have[c] for c in ids(a.split) if c in have]
    missing = sum(not r.get("decoded", True) for r in rows)
    if missing:
        print(f"WARNING: {missing} clips have no Whisper N-best yet: no text features for them")
    ok = [r for r in rows if r["pitch_ok"]]
    labels = {k: sum(r["label"] == k for r in rows) for k in ("Q", "S", "E", None)}
    print(f"{a.split}: {len(rows)} speech clips | labels Q {labels['Q']} (lexical "
          f"{sum(r['qtype'] == 'lexical' for r in rows)}, unmarked {sum(r['qtype'] == 'unmarked' for r in rows)}), "
          f"S {labels['S']}, E {labels['E']}, no mark {labels[None]}")
    print(f"  pitch: {len(ok)} clips kept, {len(rows) - len(ok)} dropped (voiced < {cfg['min_voiced_ratio']:.0%})")
    d = [r["pyin_diff20"] for r in ok if r.get("pyin_diff20") is not None]
    if d:
        print(f"  pYIN cross-check: frames differing by > 20%: median {np.median(d):.1%}, mean {np.mean(d):.1%}")
    for lab in ("Q", "S"):
        s = [r["st_slope_300"] for r in ok if r["label"] == lab and r.get("st_slope_300") is not None]
        if s:
            print(f"  final 300 ms slope (semitones/s), {lab}: median {np.median(s):+.1f} (n {len(s)})")


if __name__ == "__main__":
    main()
