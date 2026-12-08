"""Loading Casablanca, the MGB-3 HF copy and DACS without torchcodec.

datasets 4.x decodes audio with torchcodec + FFmpeg. We cast audio columns with
``Audio(decode=False)`` and decode the bytes ourselves with soundfile, then resample to
16 kHz with scipy. Same code on Colab, Kaggle and laptops.
"""
from __future__ import annotations

import io
import re
from fractions import Fraction
from typing import Iterator

import numpy as np

from .normalize import has_latin, normalize
from .splits import seg_prefix

SR = 16_000
CASABLANCA = "UBC-NLP/Casablanca"
MGB3_HF = "MightyStudent/Egyptian-ASR-MGB-3"
MGB3_OFFICIAL = "ArabicSpeech/MGB-3"   # v2: official adapt/dev/test, four references on dev and test

# Casablanca config -> code used in corpus and split names
DIALECT_CODES = {"Egypt": "eg", "Morocco": "ma", "Algeria": "dz", "Jordan": "jo", "Mauritania": "mr",
                 "Palestine": "ps", "UAE": "ae", "Yemen": "ye"}


def decode_audio_cell(cell: dict, target_sr: int = SR) -> np.ndarray:
    """Decode an ``Audio(decode=False)`` cell ({'bytes', 'path'}) to mono float32 at target_sr."""
    import soundfile as sf
    src = io.BytesIO(cell["bytes"]) if cell.get("bytes") else cell["path"]
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        try:
            import soxr
            x = soxr.resample(x, sr, target_sr)
        except ImportError:
            from scipy.signal import resample_poly
            fr = Fraction(target_sr, sr)
            x = resample_poly(x, fr.numerator, fr.denominator)
    return np.asarray(x, dtype=np.float32)


def load_hf(name: str, config: str | None, split: str, cache_dir: str | None = None):
    from datasets import Audio, load_dataset
    if name == MGB3_OFFICIAL:  # v2: its splits have different columns (4 references on dev/test), so load one file
        ds = load_dataset(name, data_files={split: f"data/{split}.parquet"}, split=split, cache_dir=cache_dir)
        return ds.cast_column("audio", Audio(decode=False))
    ds = load_dataset(name, config, split=split, cache_dir=cache_dir)
    return ds.cast_column("audio", Audio(decode=False))


# ------------------------------------------------------------- shared cleaning
_TAGS = re.compile(r"<[^>]*>|\[[^\]]*\]|\{[^}]*\}")
_MARKS = re.compile(r"[#@%*=+_~^|\\/]")


def strip_markup(text: str) -> str:
    """Strip annotation markup (tags such as [music] or [noise], brackets, stray symbols).

    Runs before normalization on every human transcript. Casablanca Egypt has 32 clips whose
    whole transcript is a tag ([music], [noise], [singing] ...); after this step their
    reference is empty and the manifest marks them ``nonspeech``.
    """
    return re.sub(r"\s+", " ", _MARKS.sub(" ", _TAGS.sub(" ", text or ""))).strip()


clean_mgb3 = strip_markup  # old name, kept for callers


def norm_gender(value) -> str:
    """'M' or 'F'; anything else (None, '', the stray 'ؤ' in Casablanca EG test) -> 'Missing'."""
    v = (value or "").strip().upper()
    return v if v in ("M", "F") else "Missing"


# ------------------------------------------------------------- Casablanca
def _casablanca_metadata(dialect: str, split: str) -> list[dict]:
    """The non-audio columns of one Casablanca split, read remotely from its parquet files in order
    (the same row order as load_dataset, so hf_index points at the same clip)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    rows = []
    for f in sorted(fs.glob(f"datasets/{CASABLANCA}/{dialect}/{split}-*.parquet")):
        pf = pq.ParquetFile(fs.open(f))
        rows += pf.read(columns=[c for c in pf.schema_arrow.names if c != "audio"]).to_pylist()
    return rows


def casablanca_manifest(dialect: str = "Egypt", splits=("validation", "test"), cache_dir: str | None = None,
                        level: str = "standard", metadata_only: bool = False) -> list[dict]:
    """One manifest record per clip. ``split`` keeps the official name (validation/test).

    ``ref_raw`` is the transcript with markup removed; ``ref_orig`` keeps the original.
    ``nonspeech`` clips (tag-only transcripts) stay in the index as distractors but are
    skipped by WER/CER, training pairs and query generation (their reference is empty).
    ``metadata_only`` (v2) builds the same records without downloading any audio.
    """
    # ISO 3166 country codes, which the split names use ("ma_test", "dz_train" ...). Never the first
    # two letters: "Mauritania"[:2] would be "ma", Morocco's code.
    if dialect not in DIALECT_CODES:
        raise ValueError(f"unknown Casablanca config {dialect!r}; expected one of {sorted(DIALECT_CODES)}")
    corpus = "casablanca_" + DIALECT_CODES[dialect]
    out = []
    for sp in splits:
        # v2: metadata_only reads the transcripts without downloading the audio (six new dialects)
        meta = (_casablanca_metadata(dialect, sp) if metadata_only
                else load_hf(CASABLANCA, dialect, sp, cache_dir).remove_columns("audio"))
        for i, row in enumerate(meta):
            orig = row["transcription"] or ""
            ref = strip_markup(orig)
            norm = normalize(ref, level)
            out.append({
                "clip_id": row["seg_id"], "corpus": corpus, "split": sp, "group": seg_prefix(row["seg_id"]),
                "duration": float(row["duration"]), "gender": norm_gender(row.get("gender")),
                "ref_raw": ref, "ref_orig": orig, "ref_norm": norm, "nonspeech": not norm,
                "has_latin": has_latin(ref),
                "hf_name": CASABLANCA, "hf_config": dialect, "hf_split": sp, "hf_index": i,
            })
    return out


# ------------------------------------------------------------- MGB-3 (HF copy)
def programme_groups(n_rows: int, starts: list[int]) -> list[str]:
    """Group label per HF row from the first row of each programme.

    The HF copy has no programme IDs, but its rows keep programme order: each programme's
    first 12 minutes appear as ~24 consecutive 30 s windows (new programmes start at rows
    0, 24, 51, 75, 99, ...). Person 1 lists the start rows in data/mgb3_programme_starts.txt.
    """
    starts = sorted(set(starts) | {0})
    out, k = [], -1
    nxt = iter(starts[1:] + [n_rows])
    bound = 0
    for i in range(n_rows):
        if i == bound:
            k += 1
            bound = next(nxt)
        out.append(f"mgb3_p{k:03d}")
    return out


def mgb3_manifest(cache_dir: str | None = None, level: str = "standard",
                  programme_starts: list[int] | None = None) -> list[dict]:
    """One record per HF row. ``group`` is the programme when start rows are given, else the clip."""
    ds = load_hf(MGB3_HF, None, "train", cache_dir)
    groups = programme_groups(len(ds), programme_starts) if programme_starts else None
    out = []
    for i, row in enumerate(ds.remove_columns("audio")):
        ref = strip_markup(row["sentence"])
        if not normalize(ref):
            continue  # clip was only tags
        cid = f"mgb3_{i:05d}"
        out.append({
            "clip_id": cid, "corpus": "mgb3", "split": "train", "group": groups[i] if groups else cid,
            "duration": -1.0,  # filled by the audit script after decoding audio
            "gender": "Missing", "ref_raw": ref, "ref_norm": normalize(ref, level), "nonspeech": False,
            "has_latin": has_latin(ref),
            "hf_name": MGB3_HF, "hf_config": None, "hf_split": "train", "hf_index": i,
        })
    return out


# ------------------------------------------------------------- MGB-3 official (v2: MGB-3u)
_PROGRAMME = re.compile(r"(.+?)_first_12min")


def mgb3_programme(name: str) -> str:
    """Programme ID from an MGB-3 file or segment name: 'comedy_75_first_12min_0.000_8.190' -> 'comedy_75'."""
    m = _PROGRAMME.match(name or "")
    return m.group(1) if m else (name or "")


def _hf_parquet_column(repo: str, pattern: str, column: str, field: str | None = None) -> list:
    """One column of a HF dataset's parquet files, read remotely (no audio download)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(f for f in fs.glob(f"datasets/{repo}/{pattern}"))
    out = []
    for f in files:
        # a nested field ("audio.path") is read on its own, without the audio bytes beside it
        tab = pq.read_table(fs.open(f), columns=[f"{column}.{field}" if field else column])
        out += tab.column(0).to_pylist()
    return out


def mgb3_copy_programmes() -> set[str]:
    """Programmes in our MGB-3 HF copy, from the file names in its ``audio.path`` column."""
    return {mgb3_programme(x) for x in _hf_parquet_column(MGB3_HF, "data/*.parquet", "audio", "path")}


def mgb3_official_manifest(splits=("dev", "test"), exclude: set[str] | None = None,
                           level: str = "standard") -> list[dict]:
    """One record per segment of official MGB-3, skipping programmes in ``exclude``.

    Dev and test carry four independent transcripts: ``refs_raw`` / ``refs_norm`` hold all four (v2
    relevance rules count how many contain a query). ``ref_raw`` / ``ref_norm`` are annotator 1, so the
    v1 scripts (WER, baselines) run unchanged. Segment IDs encode programme and times, so ``group`` is
    the programme and ``duration`` comes from the ID.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    exclude = exclude or set()
    out = []
    for sp in splits:
        f = pq.ParquetFile(fs.open(f"datasets/{MGB3_OFFICIAL}/data/{sp}.parquet"))
        cols = [c for c in f.schema_arrow.names if c != "audio"]
        rows = f.read(columns=cols).to_pylist()
        ref_cols = sorted(c for c in cols if c.startswith("text"))
        for i, row in enumerate(rows):
            prog = mgb3_programme(row["id"])
            if prog in exclude:
                continue
            start, end = (float(x) for x in row["id"].rsplit("_", 2)[-2:])
            raws = [strip_markup(row[c]) for c in ref_cols]
            norms = [normalize(r, level) for r in raws]
            out.append({
                "clip_id": row["id"], "corpus": "mgb3u", "split": sp, "group": prog,
                "duration": round(end - start, 3), "gender": "Missing",
                "ref_raw": raws[0], "ref_norm": norms[0], "refs_raw": raws, "refs_norm": norms,
                "nonspeech": not any(norms), "has_latin": any(has_latin(r) for r in raws),
                "hf_name": MGB3_OFFICIAL, "hf_config": None, "hf_split": sp, "hf_index": i,
            })
    return out


# ------------------------------------------------------------- audio access
class AudioSource:
    """Random access to clip audio by manifest record (keeps one open dataset per split)."""

    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir
        self._ds: dict[tuple, object] = {}

    def get(self, rec: dict) -> np.ndarray:
        key = (rec["hf_name"], rec.get("hf_config"), rec["hf_split"])
        if key not in self._ds:
            self._ds[key] = load_hf(rec["hf_name"], rec.get("hf_config"), rec["hf_split"], self.cache_dir)
        return decode_audio_cell(self._ds[key][int(rec["hf_index"])]["audio"])

    def iter(self, records: list[dict]) -> Iterator[tuple[dict, np.ndarray]]:
        for rec in records:
            yield rec, self.get(rec)


# ------------------------------------------------------------- DACS (optional OOD test)
_BW = {
    "'": "ء", "|": "آ", ">": "أ", "&": "ؤ", "<": "إ", "}": "ئ", "A": "ا", "b": "ب", "p": "ة", "t": "ت",
    "v": "ث", "j": "ج", "H": "ح", "x": "خ", "d": "د", "*": "ذ", "r": "ر", "z": "ز", "s": "س", "$": "ش",
    "S": "ص", "D": "ض", "T": "ط", "Z": "ظ", "E": "ع", "g": "غ", "_": "ـ", "f": "ف", "q": "ق", "k": "ك",
    "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "Y": "ى", "y": "ي", "F": "ً", "N": "ٌ", "K": "ٍ",
    "a": "َ", "u": "ُ", "i": "ِ", "~": "ّ", "o": "ْ", "`": "ٰ", "{": "ٱ",
}


def buckwalter_to_arabic(text: str) -> str:
    """Convert Buckwalter transliteration (DACS transcripts) to Arabic script."""
    return "".join(_BW.get(ch, ch) for ch in text)
