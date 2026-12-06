"""Week 1, Person 1: build a manifest and print the data audit.

  python scripts/01_manifest_audit.py --corpus casablanca --dialect Egypt
  python scripts/01_manifest_audit.py --corpus casablanca --dialect Morocco
  python scripts/01_manifest_audit.py --corpus mgb3 --with-audio
  python scripts/01_manifest_audit.py --corpus casablanca --dialect Algeria     # v2: six more dialects
  python scripts/01_manifest_audit.py --corpus casablanca --dialect Algeria --metadata-only   # no audio download
  python scripts/01_manifest_audit.py --corpus mgb3u      # v2: official MGB-3 programmes not in our copy

mgb3u also writes data/mgb3u_programmes.txt (programme IDs only) and checks for leakage against the
MGB-3 copy: no shared programme, and no reference of 6+ words found inside a copy transcript.
"""
import argparse
import statistics
from collections import Counter, defaultdict

from common import CFG, p

from masriseek.data_sources import (AudioSource, casablanca_manifest, mgb3_copy_programmes, mgb3_manifest,
                                    mgb3_official_manifest)
from masriseek.io import iter_jsonl, write_jsonl


def mgb3u_leakage(recs: list[dict], copy_programmes: set[str]) -> None:
    """Print the leakage audit of MGB-3u against our MGB-3 copy (both numbers must be 0)."""
    shared = {r["group"] for r in recs} & copy_programmes
    print(f"\nleakage: programmes shared with the MGB-3 copy: {len(shared)}")
    copy_file = p("data", "manifest", "mgb3.jsonl")
    if not copy_file.exists():
        print("leakage: data/manifest/mgb3.jsonl missing, transcript check skipped")
        return
    copy_text = "\n".join(r["ref_norm"] for r in iter_jsonl(copy_file))
    long_refs = {n for r in recs for n in r["refs_norm"] if len(n.split()) >= 6}
    found = sum(n in copy_text for n in long_refs)
    print(f"leakage: references of 6+ words found inside a copy transcript: {found} of {len(long_refs)}")
    four = [r for r in recs if len(r["refs_norm"]) == 4 and all(r["refs_norm"])]
    same = sum(len(set(r["refs_norm"])) == 1 for r in four)
    print(f"references: {len(four)} segments with 4 non-empty references; all four identical after "
          f"normalization: {same} ({same / max(len(four), 1):.1%})")


def audit(recs: list[dict]) -> None:
    by = defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    for sp, rs in by.items():
        d = [r["duration"] for r in rs if r["duration"] >= 0]
        print(f"\n== {sp}: {len(rs)} clips")
        if d:
            print(f"   hours {sum(d) / 3600:.2f} | min {min(d):.2f}s median {statistics.median(d):.2f}s "
                  f"mean {statistics.mean(d):.2f}s max {max(d):.2f}s | >30s: {sum(x > 30 for x in d)} "
                  f"| <1s: {sum(x < 1 for x in d)}")
        print(f"   gender {dict(Counter(r['gender'] for r in rs))}")
        print(f"   Latin-script (code-switching proxy): {sum(r['has_latin'] for r in rs)}")
        print(f"   non-speech (tag-only) refs, kept in the index but never scored: "
              f"{sum(not r['ref_norm'] for r in rs)}")
        groups = Counter(r["group"] for r in rs)
        sizes = sorted(groups.values())
        print(f"   groups (seg_id prefix): {len(groups)} | clips per group median {statistics.median(sizes)} "
              f"max {max(sizes)}")
    if {"validation", "test"} <= set(by):
        ov = {r["group"] for r in by["validation"]} & {r["group"] for r in by["test"]}
        n_val = sum(r["group"] in ov for r in by["validation"])
        n_test = sum(r["group"] in ov for r in by["test"])
        print(f"\nprefixes shared by official validation and test: {len(ov)} "
              f"({n_val} validation clips -> forced into dev by 02_splits.py; {n_test} test clips)"
              f"{' e.g. ' + ', '.join(sorted(ov)[:5]) if ov else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["casablanca", "mgb3", "mgb3u"], required=True)
    ap.add_argument("--dialect", default="Egypt")
    ap.add_argument("--with-audio", action="store_true", help="decode audio to fill durations (MGB-3)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--metadata-only", action="store_true",
                    help="v2: Casablanca transcripts and durations without downloading the audio")
    a = ap.parse_args()
    level = CFG["normalizer"]["level"]
    if a.corpus == "casablanca":
        recs = casablanca_manifest(a.dialect, cache_dir=a.cache_dir, level=level, metadata_only=a.metadata_only)
        name = recs[0]["corpus"]
    elif a.corpus == "mgb3u":
        copy_programmes = mgb3_copy_programmes()
        recs = mgb3_official_manifest(("dev", "test"), exclude=copy_programmes, level=level)
        name = "mgb3u"
        progs = sorted({r["group"] for r in recs})
        p("data", "mgb3u_programmes.txt").write_text("\n".join(progs) + "\n", encoding="utf-8")
        print(f"{len(progs)} official MGB-3 dev/test programmes are not in our copy "
              f"({len(copy_programmes)} copy programmes); IDs in data/mgb3u_programmes.txt")
        mgb3u_leakage(recs, copy_programmes)
    else:
        starts_file = p("data", "mgb3_programme_starts.txt")
        starts = ([int(x) for x in starts_file.read_text().split() if x.strip().isdigit()]
                  if starts_file.exists() else None)
        if not starts:
            print("NOTE: no data/mgb3_programme_starts.txt yet; every MGB-3 clip is its own group.")
        recs = mgb3_manifest(cache_dir=a.cache_dir, level=level, programme_starts=starts)
        name = "mgb3"
        if a.with_audio:
            src = AudioSource(a.cache_dir)
            for r in recs:
                r["duration"] = round(len(src.get(r)) / 16_000, 3)
    out = p("data", "manifest", f"{name}.jsonl")
    write_jsonl(out, recs, kind="manifest")
    print(f"wrote {len(recs)} records to {out}")
    audit(recs)


if __name__ == "__main__":
    main()
