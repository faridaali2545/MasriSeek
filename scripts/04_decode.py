"""GPU (Kaggle/Colab), Person 2: Whisper large-v3 5-best for a list of clips. Resumable.

  python scripts/04_decode.py --corpus casablanca_eg --split eg_dev --limit 20      # Day-2 smoke test
  python scripts/04_decode.py --corpus casablanca_eg --split eg_train
  python scripts/04_decode.py --corpus casablanca_eg --split eg_test                # decoding test audio is normal
  python scripts/04_decode.py --corpus casablanca_eg --split eg_train --perturb snr10 --noise babble
  python scripts/04_decode.py --corpus mgb3 --all

Perturbed copies are made in memory and never written to disk (licence: no adapted audio).
"""
import argparse
import random
import time

import numpy as np
from common import CFG, ids, manifest, p

from masriseek.data_sources import AudioSource
from masriseek.io import append_jsonl, done_ids
from masriseek.perturb import CONDITIONS, make_babble, perturb
from masriseek.whisper_asr import DecodeConfig, WhisperASR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--perturb", choices=CONDITIONS, default=None)
    ap.add_argument("--noise", choices=["white", "babble"], default="babble")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    m = manifest(a.corpus)
    clip_ids = sorted(m) if a.all else ids(a.split)
    if a.perturb and not (a.split or "").endswith("train"):
        raise SystemExit("perturbations are for train splits only")
    out = p("cache", "nbest", f"{a.corpus}{'_' + a.perturb if a.perturb else ''}.jsonl")
    suffix = f"@{a.perturb}" if a.perturb else ""
    done = done_ids(out)
    todo = [c for c in clip_ids if c + suffix not in done]
    if a.limit:
        todo = todo[:a.limit]
    todo.sort(key=lambda c: m[c]["duration"])  # similar lengths per batch
    w = CFG["whisper"]
    asr = WhisperASR(DecodeConfig(model_id=w["model_id"], language=w["language"], num_beams=w["num_beams"],
                                  num_return=w["num_return"], batch_size=w["batch_size"], dtype=w["dtype"]))
    src = AudioSource(a.cache_dir)
    rng = np.random.default_rng(CFG["seed"])
    babble = None
    if a.perturb and a.perturb.startswith("snr") and a.noise == "babble":
        pool = random.Random(CFG["seed"]).sample(clip_ids, min(40, len(clip_ids)))
        babble = make_babble([src.get(m[c]) for c in pool], length=60 * 16_000, n_talkers=4, rng=rng)
    t0 = time.time()
    bs = asr.cfg.batch_size
    for s in range(0, len(todo), bs):
        batch = []
        for c in todo[s:s + bs]:
            audio = src.get(m[c])
            if a.perturb:
                audio = perturb(audio, a.perturb, noise=babble, rng=rng)
            rec = dict(m[c], clip_id=c + suffix)
            batch.append((rec, audio))
        for rec in asr.transcribe_records(batch):
            append_jsonl(out, rec)
        done_n = min(s + bs, len(todo))
        rate = (time.time() - t0) / done_n
        print(f"{done_n}/{len(todo)} clips | {rate:.2f} s/clip | ETA {rate * (len(todo) - done_n) / 60:.1f} min",
              flush=True)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
