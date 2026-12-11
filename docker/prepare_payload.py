"""Gather what the Docker image needs, before `docker build`. Run from the repo root on the team laptop:

  python docker/prepare_payload.py

Writes two things:
  docker/reference.json   the registered numbers (from runs/ and results/), numbers only; committed
  docker/payload/         the data files the evaluation reads, in the repo's own layout; gitignored

The payload holds only what the test evaluation needs: the trained models, the test queries and labels,
Whisper's 5-best for the test clips, and Whisper's verification scores for their top 20 (numbers only,
no spliced text). No audio, and no human transcripts. Casablanca is CC BY-NC-ND and MGB-3 is treated
the same way, so the image goes to a private Docker Hub repository only.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from common import CFG, ids, p, qrels  # noqa: E402

from masriseek.io import iter_jsonl, read_run  # noqa: E402
from masriseek.metrics import evaluate  # noqa: E402

OUT = ROOT / "docker" / "payload"
SPLITS = {"eg_test": "casablanca_eg", "mgb3u_test": "mgb3u"}
ABSENT = ["mgb3u_absent_test"]
SYSTEMS = ["B2-5b", "S1", "S2"]
VERIFY_KEEP = ["qid", "clip_id", "s1", CFG["verify"]["feature"]]


def copy(rel: str) -> None:
    dst = OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / rel, dst)


def write_jsonl(rel: str, rows) -> int:
    dst = OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel in ["models/edit_eg.npz", "models/fusion.json", "models/calibrator.json",
                "results/curves/edit_eg.csv", "results/curves/edit_eg.confusions.tsv",
                "results/curves/edit_eg_full.csv", "results/curves/edit_eg_mgb3.csv",
                "results/curves/edit_eg_pert.csv", "results/curves/fusion_cv.csv"]:
        copy(rel)
    for split, corpus in SPLITS.items():
        copy(f"data/queries/{split}.jsonl")
        keep = set(ids(split))
        n = write_jsonl(f"cache/nbest/{corpus}.jsonl",
                        (r for r in iter_jsonl(p("cache", "nbest", f"{corpus}.jsonl")) if r["clip_id"] in keep))
        print(f"{split}: 5-best for {n} of {len(keep)} clips")
    for split in list(SPLITS) + ABSENT:
        if split in ABSENT:
            copy(f"data/queries/{split}.jsonl")
        n = write_jsonl(f"cache/verify/{split}.jsonl",
                        ({k: r.get(k) for k in VERIFY_KEEP} for r in iter_jsonl(p("cache", "verify", f"{split}.jsonl"))))
        print(f"{split}: {n} verified candidates (scores only)")

    ref = {"config_hash": CFG["_hash"], "metrics": {}}
    for split in SPLITS:
        qr = qrels(split)
        ref["metrics"][split] = {s: evaluate(read_run(p("runs", split, f"{s}.tsv")), qr) for s in SYSTEMS}
    sig = json.loads(p("results", "tables", "eg_test.significance.json").read_text())["primary"]
    claims = json.loads(p("results", "v2", "claims.json").read_text())
    det = json.loads(p("results", "v2", "detect_mgb3u_test.json").read_text())["S2"]
    ea = json.loads(p("results", "tables", "error_analysis_eg_test.json").read_text())
    ref["tests"] = {
        "eg_test S2 - B2-5b": {"estimate": sig["mean_diff"], "p": sig["p_value"]},
        "mgb3u_test S2 - B2-5b": {"estimate": claims["P1"]["estimate"], "p": claims["P1"]["p"]},
        "mgb3u_test S2 - S1": {"estimate": claims["S-1"]["estimate"], "p": claims["S-1"]["p"]},
    }
    ref["trust"] = {"badges": det["badge"]["n"], "correct": det["badge"]["correct"],
                    "bound": det["badge"]["one_sided_lower_95"], "present_rate": det["abstain"]["present_rate"],
                    "absent_rate": det["abstain"]["absent_rate"]}
    ref["error_analysis"] = ea["counts"]
    (ROOT / "docker" / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"payload: {size / 1e6:.1f} MB in {OUT}; reference numbers in docker/reference.json")


if __name__ == "__main__":
    main()
