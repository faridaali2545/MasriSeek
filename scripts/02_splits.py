"""Week 1, Person 1: grouped splits. Writes data/splits/<prefix>_{train,dev,test}.txt (IDs only).

  python scripts/02_splits.py --corpus casablanca_eg --prefix eg
  python scripts/02_splits.py --corpus casablanca_ma --prefix ma
  python scripts/02_splits.py --corpus mgb3 --prefix mgb3     # programme-grouped train / out-of-domain test

Casablanca: the official validation split becomes <prefix>_train / <prefix>_dev, grouped by the
manifest's group (the seg_id prefix = a Casablanca snippet); <prefix>_test is the official test.
The official validation and test splits share snippets (Egypt: 157 snippets, 205 validation clips),
so every validation snippet that also occurs in test is forced into <prefix>_dev: nothing the error
model or fusion trains on comes from a test snippet. The train share still targets
splits.<prefix>_train_fraction of all validation clips.

Single-split corpora (the MGB-3 HF copy): <prefix>_train / <prefix>_test by group, with
splits.<prefix>_test_fraction of the clips held out. Run it after data/mgb3_programme_starts.txt
exists, so the groups are programmes; otherwise every clip is its own group (disclose that).

v2 held-out corpora (--all-test): every clip of the manifest becomes <prefix>_test, so the test
guard protects it until the spec-v2 run:
  python scripts/02_splits.py --corpus mgb3u --prefix mgb3u --all-test
Dialects without their own splits.<prefix>_train_fraction use eg_train_fraction (0.7).
"""
import argparse

from common import CFG, manifest, p

from masriseek.splits import group_overlap, grouped_split, write_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--all-test", action="store_true", help="v2: the whole manifest is <prefix>_test")
    a = ap.parse_args()
    m = manifest(a.corpus)
    group = lambda c: m[c]["group"]  # noqa: E731
    splits = {r["split"] for r in m.values()}
    out = p("data", "splits")

    if a.all_test:
        test = sorted(m)
        named = (("test", test),)
        print(f"{a.prefix}: test {len(test)} clips (whole manifest); {len({group(c) for c in test})} groups")
    elif {"validation", "test"} <= splits:
        val = sorted(c for c, r in m.items() if r["split"] == "validation")
        test = sorted(c for c, r in m.items() if r["split"] == "test")
        shared = group_overlap(val, test, group)
        frac = CFG["splits"].get(f"{a.prefix}_train_fraction", CFG["splits"]["eg_train_fraction"])
        train, dev = grouped_split(val, frac, seed=CFG["seed"], group_fn=group, force_second=shared)
        assert not group_overlap(train, dev, group), "a group crosses train/dev"
        assert not group_overlap(train, test, group), "a train snippet also occurs in test"
        named = (("train", train), ("dev", dev), ("test", test))
        n_shared = sum(group(c) in shared for c in val)
        print(f"{a.prefix}: train {len(train)} | dev {len(dev)} | test {len(test)} clips; "
              f"validation snippets shared with test: {len(shared)} ({n_shared} clips, all in dev)")
    elif splits == {"train"}:
        clips = sorted(m)
        frac_test = CFG["splits"].get(f"{a.prefix}_test_fraction", 0.2)
        train, test = grouped_split(clips, 1 - frac_test, seed=CFG["seed"], group_fn=group)
        assert not group_overlap(train, test, group), "a group crosses train/test"
        n_groups = len({group(c) for c in clips})
        if n_groups == len(clips):
            print("WARNING: every clip is its own group (no programme starts); the hold-out is random.")
        named = (("train", train), ("test", test))
        print(f"{a.prefix}: train {len(train)} | test {len(test)} clips; {n_groups} groups")
    else:
        raise SystemExit(f"unexpected splits in manifest {a.corpus}: {sorted(splits)}")

    for name, ids_ in named:
        write_ids(str(out / f"{a.prefix}_{name}.txt"), ids_)


if __name__ == "__main__":
    main()
