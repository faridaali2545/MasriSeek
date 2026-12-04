"""File formats shared by every workstream (frozen in Week 1).

manifest.jsonl  one line per clip
queries.jsonl   one line per query (relevance labels inside)
qrels.tsv       TREC qrels: qid 0 clip_id 1
nbest.jsonl     one line per clip: Whisper hypotheses and scores
runs/*.tsv      TREC run: qid Q0 clip_id rank score system
features.jsonl  one line per (qid, clip_id) candidate for fusion
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

SCHEMAS: dict[str, dict[str, type | tuple]] = {
    "manifest": {"clip_id": str, "corpus": str, "split": str, "group": str, "duration": (int, float),
                 "ref_raw": str, "ref_norm": str},
    "query": {"qid": str, "split": str, "text": str, "n_words": int, "relevant": list,
              "group": str, "source": str},
    "nbest": {"clip_id": str, "model": str, "hyps": list},
    "hyp": {"rank": int, "text_raw": str, "text_norm": str, "logprob": (int, float), "n_tokens": int},
    "feature": {"qid": str, "clip_id": str},
}


class SchemaError(ValueError):
    pass


def validate(record: dict, kind: str) -> dict:
    """Raise SchemaError if ``record`` misses a required field or has the wrong type."""
    for key, typ in SCHEMAS[kind].items():
        if key not in record:
            raise SchemaError(f"{kind}: missing field {key!r} in {str(record)[:120]}")
        if not isinstance(record[key], typ):
            raise SchemaError(f"{kind}: field {key!r} has type {type(record[key]).__name__}")
    if kind == "nbest":
        for h in record["hyps"]:
            validate(h, "hyp")
    return record


def read_jsonl(path: str | os.PathLike, kind: str | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if kind:
                try:
                    validate(rec, kind)
                except SchemaError as e:
                    raise SchemaError(f"{path}:{line_no}: {e}") from None
            out.append(rec)
    return out


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, records: Iterable[dict], kind: str | None = None) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            if kind:
                validate(rec, kind)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    """Append one record and flush, so a crashed GPU job can resume."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def done_ids(path: str | os.PathLike, key: str = "clip_id") -> set[str]:
    """IDs already present in a (possibly partial) JSONL cache."""
    if not Path(path).exists():
        return set()
    return {r[key] for r in iter_jsonl(path)}


# ---------- TREC run / qrels ----------

Run = dict[str, list[tuple[str, float]]]  # qid -> [(clip_id, score)] sorted best first


def sort_run(run: Run, depth: int | None = None) -> Run:
    """Sort by score desc, ties by clip_id asc (deterministic), truncate to depth."""
    out = {}
    for qid, items in run.items():
        items = sorted(items, key=lambda t: (-t[1], t[0]))
        out[qid] = items[:depth] if depth else items
    return out


def write_run(path: str | os.PathLike, run: Run, system: str, depth: int = 100) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, items in sort_run(run, depth).items():
            for rank, (cid, score) in enumerate(items, 1):
                # 12 significant digits keep tie-break bonuses (e.g. B0's 1e-6 confidence term) after a re-read
                f.write(f"{qid}\tQ0\t{cid}\t{rank}\t{score:.12g}\t{system}\n")


def read_run(path: str | os.PathLike) -> Run:
    run: Run = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            qid, _, cid, _rank, score = parts[:5]
            run[qid].append((cid, float(score)))
    return sort_run(dict(run))


def write_qrels(path: str | os.PathLike, queries: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in queries:
            for cid in q["relevant"]:
                f.write(f"{q['qid']}\t0\t{cid}\t1\n")


def read_qrels(path: str | os.PathLike) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                qrels[parts[0]].add(parts[2])
    return dict(qrels)
