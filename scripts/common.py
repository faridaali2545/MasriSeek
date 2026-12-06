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


def _frozen_query_hashes() -> dict:
    f = p("configs", "frozen_v2.yaml")
    if not f.exists():
        return {}
    import yaml
    return (yaml.safe_load(open(f, encoding="utf-8")).get("queries") or {}).get("sha256") or {}


def queries(split: str) -> list[dict]:
    f = p("data", "queries", f"{split}.jsonl")
    want = _frozen_query_hashes().get(split)
    if want:  # v2: query files of the untouched sets are hashed in frozen_v2.yaml; refuse a changed file
        import hashlib
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"{f} does not match its SHA-256 in configs/frozen_v2.yaml: pull it again from the cache")
    return read_jsonl(f, kind="query")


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
