"""Shared helpers for the pipeline scripts (paths, loading, index building)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from masriseek.config import load_config  # noqa: E402
from masriseek.io import iter_jsonl, read_jsonl  # noqa: E402
from masriseek.search import build_index  # noqa: E402
from masriseek.splits import read_ids  # noqa: E402

CFG = load_config()


def p(*parts: str) -> Path:
    return ROOT.joinpath(*parts)


def manifest(name: str) -> dict[str, dict]:
    """data/manifest/<name>.jsonl as {clip_id: record}."""
    return {r["clip_id"]: r for r in iter_jsonl(p("data", "manifest", f"{name}.jsonl"))}


def ids(split: str) -> list[str]:
    """data/splits/<split>.txt, e.g. eg_train, eg_dev, eg_test, ma_train.

    v2: an absent-query set "<corpus>_absent_<split>" (eg_absent_dev, mgb3_absent_test) searches the
    clips of "<corpus>_<split>"; only its queries file is its own.
    """
    split = split.replace("_absent_", "_")
    return read_ids(str(p("data", "splits", f"{split}.txt")))


def nbest(name: str) -> dict[str, dict]:
    """cache/nbest/<name>.jsonl as {clip_id: record}."""
    f = p("cache", "nbest", f"{name}.jsonl")
    return {r["clip_id"]: r for r in iter_jsonl(f)} if f.exists() else {}


def queries(split: str) -> list[dict]:
    return read_jsonl(p("data", "queries", f"{split}.jsonl"), kind="query")


def qrels(split: str) -> dict[str, set[str]]:
    return {q["qid"]: set(q["relevant"]) for q in queries(split)}


def corpus_of(split: str) -> str:
    corpora = {"eg": "casablanca_eg", "ma": "casablanca_ma", "mgb3": "mgb3", "dacs": "dacs",
               "mgb3u": "mgb3u"}                                                   # v2: official MGB-3 untouched
    corpora.update({c: f"casablanca_{c}" for c in ("dz", "jo", "mr", "ps", "ae", "ye")})  # v2: six dialects
    return corpora[split.split("_")[0]]


def split_index(split: str, n_best: int = 5):
    """Index over the clips of one split, from that corpus's N-best cache."""
    nb = nbest(corpus_of(split))
    keep = ids(split)
    missing = [c for c in keep if c not in nb]
    if missing:
        print(f"WARNING: {len(missing)} clips of {split} have no N-best yet (first: {missing[0]})")
    return build_index([nb[c] for c in keep if c in nb], n_best=n_best)


def guard_test(split: str, allow: bool) -> None:
    """Refuse to touch the test split unless --i-am-running-the-final-test is given."""
    if split.endswith("test") and not allow:
        sys.exit(f"Refusing to use {split}: pass --i-am-running-the-final-test (Week 6, Person 3 only).")
