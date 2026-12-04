"""Load configs/default.yaml (or configs/frozen.yaml after Week 1) and fingerprint it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | None = None) -> dict:
    if path is None:
        frozen = ROOT / "configs" / "frozen.yaml"
        path = str(frozen if frozen.exists() else ROOT / "configs" / "default.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    cfg["_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    """Stable 12-character fingerprint, logged next to every result."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha1(json.dumps(clean, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def path(cfg: dict, key: str, *parts: str) -> Path:
    p = ROOT / cfg["paths"][key]
    return p.joinpath(*parts) if parts else p
