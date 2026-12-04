"""Grouped, deterministic train/dev splits.

Casablanca's official validation split becomes EG-train / EG-dev. All clips that share a
group (the seg_id prefix, e.g. "11175" in "11175_4") land on the same side, so no snippet
crosses the split. Assignment is by a seeded hash of the group, which keeps it stable when
clips are added or re-ordered.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable


def seg_prefix(clip_id: str) -> str:
    """Group key used for Casablanca: the part of seg_id before the last underscore."""
    return clip_id.rsplit("_", 1)[0] if "_" in clip_id else clip_id


def _h(group: str, seed: int) -> int:
    return int(hashlib.sha1(f"{seed}:{group}".encode()).hexdigest()[:12], 16)


def grouped_split(clip_ids: Iterable[str], frac_first: float = 0.7, seed: int = 13,
                  group_fn=seg_prefix, force_second: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    """Split clips into (first, second) with about ``frac_first`` of the clips in ``first``.

    Groups are visited in hashed order and added to ``first`` while that keeps its share
    closest to ``frac_first``; the rest go to ``second``. Groups in ``force_second`` always
    go to ``second`` (used for Casablanca snippets that also occur in the official test
    split, so nothing trained on EG-train shares a snippet with a test clip).
    """
    forced = set(force_second)
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in clip_ids:
        groups[group_fn(cid)].append(cid)
    total = sum(len(v) for v in groups.values())
    target = frac_first * total
    first, second = [], []
    for g in sorted(groups, key=lambda g: _h(g, seed)):
        members = sorted(groups[g])
        if g not in forced and abs(len(first) + len(members) - target) <= abs(len(first) - target):
            first.extend(members)
        else:
            second.extend(members)
    return sorted(first), sorted(second)


def group_overlap(a: Iterable[str], b: Iterable[str], group_fn=seg_prefix) -> set[str]:
    """Groups present on both sides (should be empty for a clean split)."""
    return {group_fn(x) for x in a} & {group_fn(x) for x in b}


def write_ids(path: str, ids: Iterable[str]) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for cid in ids:
            f.write(cid + "\n")


def read_ids(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
