"""MasriSeek showcase site: a local FastAPI server over the demo service, with static pages in demo/static/.

  python demo/site.py                                  # eg_dev, http://127.0.0.1:8000
  python demo/site.py --index eg_dev eg_test --port 8000

Every index runs full S2 for the queries whose Whisper verification is cached (cache/verify/<split>.jsonl,
from 09_verify.py on GPU) and S1 for any other query, as `app.py --cached-verify --v2`. The server only
binds 127.0.0.1: Casablanca audio and transcripts (CC BY-NC-ND) must not leave this machine.
"""
import argparse
import io
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import soundfile as sf  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from service import N, SR, Demo, examples, f0_track, peaks  # noqa: E402

HOST = "127.0.0.1"
STATIC = ROOT / "demo" / "static"
LOCK = threading.Lock()   # one search at a time: the engine and the aligner cache are shared state
DEMOS: dict[str, Demo] = {}
SHOWCASE: dict[str, list] = {}   # per index: labelled queries where keyword search misses (Demo.showcase)

app = FastAPI(title="MasriSeek", docs_url=None, redoc_url=None)


class SearchIn(BaseModel):
    query: str
    index: str
    only_questions: bool = False


def demo_of(index: str) -> Demo:
    if index not in DEMOS:
        raise HTTPException(404, f"unknown index {index}")
    return DEMOS[index]


def clip_of(d: Demo, cid: str) -> str:
    if cid not in d.by_id:
        raise HTTPException(404, "unknown clip")
    return cid


def plain(note: str) -> str:
    return re.sub(r"</?b>", "", note)


@app.get("/api/config")
def config():
    first = next(iter(DEMOS.values()))
    t = first.trust
    return {"indexes": [{"name": k, "clips": len(d.idx), "showcase": SHOWCASE.get(k, [])} for k, d in DEMOS.items()],
            "n": N, "tau": t.tau if t else {}, "tau_abs": t.tau_abs if t else {}, "examples": examples()}


@app.post("/api/search")
def search(q: SearchIn):
    d = demo_of(q.index)
    with LOCK:
        out = d.search(q.query, q.only_questions)
        res = out["res"]
        truth = d.truth.get(res["query_norm"])          # labelled query of this split: show the ground truth
        sides = {}
        for side in ("b2", "masriseek"):
            s = out["sides"][side]
            results = [d.result(side, h, s["probs"], k == 0 and not q.only_questions) for k, h in enumerate(s["hits"])]
            for r in results:
                r["relevant"] = (r["clip_id"] in truth) if truth is not None else None
            sides[side] = {"abstain": s["abstain"], "top_p": s["top_p"], "results": results,
                           "first_correct": d.first_correct(res, side, truth) if truth else None}
    return {"query_norm": res["query_norm"], "mode": res["mode"], "verified": res["verified"],
            "labelled": truth is not None, "n_relevant": len(truth) if truth else 0,
            "ms": {"b2": res["ms_b2"], "masriseek": res["ms_masriseek"]},
            "notes": [plain(n) for n in out["notes"]], "sides": sides}


@app.get("/api/why/{index}/{cid}")
def why(index: str, cid: str, q: str):
    d = demo_of(index)
    with LOCK:
        return d.why(clip_of(d, cid), d.eng.search(q))


@lru_cache(maxsize=256)
def _wav(index: str, cid: str) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, DEMOS[index].audio(cid), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.get("/api/audio/{index}/{cid}")
def audio(index: str, cid: str):
    d = demo_of(index)
    return Response(_wav(index, clip_of(d, cid)), media_type="audio/wav")


@app.get("/api/peaks/{index}/{cid}")
def wave_peaks(index: str, cid: str, n: int = 400):
    d = demo_of(index)
    a = d.audio(clip_of(d, cid))
    return {"duration": len(a) / SR, "peaks": peaks(a, max(50, min(n, 2000)))}


@lru_cache(maxsize=256)
def _f0(index: str, cid: str):
    return f0_track(DEMOS[index].audio(cid))


@app.get("/api/f0/{index}/{cid}")
def f0(index: str, cid: str):
    d = demo_of(index)
    t, hz = _f0(index, clip_of(d, cid))
    return {"t": t, "hz": hz}


def live_showcase(d: Demo, n: int = 8) -> list[dict]:
    """Demo.showcase, kept only where this build still ranks a relevant clip first and does not abstain."""
    keep = []
    for q in d.showcase(n=40):
        out = d.search(q["text"])
        truth = d.truth.get(out["res"]["query_norm"])
        if truth and not out["sides"]["masriseek"]["abstain"] and d.first_correct(out["res"], "masriseek", truth) == 1:
            keep.append(q)
        if len(keep) == n:
            break
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+", default=["eg_dev"], help="splits to load, e.g. eg_dev eg_test")
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    for split in a.index:
        print(f"loading {split} ...", flush=True)
        DEMOS[split] = Demo(split, a.model, cached=True, v2=True)
        SHOWCASE[split] = live_showcase(DEMOS[split])
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    print(f"MasriSeek: http://{HOST}:{a.port}", flush=True)
    uvicorn.run(app, host=HOST, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
