"""MasriSeek showcase site: a local FastAPI server over the demo service, with static pages in demo/static/.

  python demo/site.py                                  # eg_dev, http://127.0.0.1:8000
  python demo/site.py --index eg_dev eg_test --port 8000
  python demo/site.py --offline                        # presentation day: no network at all once the caches exist
  python demo/site.py --export ../masriseek-public     # static public copy: numbers only, for a human to check

Every index runs full S2 for the queries whose Whisper verification is cached (cache/verify/<split>.jsonl,
from 09_verify.py on GPU) and S1 for any other query, as `app.py --cached-verify --v2`. The server only
binds 127.0.0.1: Casablanca audio and transcripts (CC BY-NC-ND) must not leave this machine.
"""
import argparse
import io
import json
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if "--offline" in sys.argv:          # presentation day: every model and the audio come from the local caches
    import os
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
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
SCENES: dict[str, dict] = {}     # per index: queries for presenter mode (an abstaining phrase, a question clip)
DIALECTS = [("eg", "Egypt", "مصر"), ("ma", "Morocco", "المغرب"), ("dz", "Algeria", "الجزائر"),
            ("jo", "Jordan", "الأردن"), ("mr", "Mauritania", "موريتانيا"), ("ps", "Palestine", "فلسطين"),
            ("ae", "UAE", "الإمارات"), ("ye", "Yemen", "اليمن")]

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
    return {"indexes": [{"name": k, "clips": len(d.idx), "showcase": SHOWCASE.get(k, []), "scenes": SCENES.get(k, {})}
                        for k, d in DEMOS.items()],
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


@app.get("/api/trace/{index}/{cid}")
def trace(index: str, cid: str, q: str):
    d = demo_of(index)
    with LOCK:
        return d.trace(clip_of(d, cid), d.eng.search(q))


def _lines(*parts) -> int | None:
    f = ROOT.joinpath(*parts)
    return sum(1 for line in open(f, encoding="utf-8") if line.strip()) if f.exists() else None


@app.get("/api/dialects")
def dialects():
    """Counts per Casablanca dialect (clip lists, query count, decoded N-best) and the S1 dialect matrix once
    22_dialect_matrix.py has scored it. Numbers only: no clip, query or transcript text."""
    out = []
    for code, name, ar in DIALECTS:
        out.append({"code": code, "name": name, "ar": ar,
                    "clips": {s: _lines("data", "splits", f"{code}_{s}.txt") for s in ("train", "dev", "test")},
                    "test_queries": _lines("data", "queries", f"{code}_test.jsonl"),
                    "decoded": _lines("cache", "nbest", f"casablanca_{code}.jsonl")})
    f = ROOT / "results" / "v2" / "dialect_matrix.json"
    v1 = {}
    g = ROOT / "results" / "tables" / "eg_test.per_query.json"
    if g.exists():                      # the frozen v1 run already scored the Egyptian and Moroccan models on eg_test
        rr = json.loads(g.read_text())
        v1 = {f"{m}->eg": sum(rr[k].values()) / len(rr[k]) for m, k in (("eg", "S1__q3_eg"), ("ma", "S1__q3_ma")) if rr.get(k)}
    return {"dialects": out, "matrix": json.loads(f.read_text()) if f.exists() else None, "v1": v1}


@lru_cache(maxsize=1)
def _v2_results() -> dict:
    """The v2 held-out sets (MGB-3u test, Morocco test), from the run files of the spec-v2 run: MRR@10 per system
    and, on MGB-3u, the registered P1 with the snippet-grouped bootstrap interval. Numbers only."""
    from common import CFG, queries
    from masriseek.io import read_run
    from masriseek.metrics import per_query
    from masriseek.stats import bootstrap_ci
    systems = ["B0", "B1-5b", "B2-5b", "S1", "S2", "O1"]
    claims = ROOT / "results" / "v2" / "claims.json"
    p1 = json.loads(claims.read_text(encoding="utf-8")).get("P1") if claims.exists() else None
    out = {}
    for split in ("mgb3u_test", "ma_test"):
        runs = ROOT / "runs" / split
        if not (runs / "S2.tsv").exists():
            continue
        qs = queries(split)
        rel = {q["qid"]: set(q["relevant"]) for q in qs}
        pq = {k: per_query(read_run(runs / f"{k}.tsv"), rel) for k in systems if (runs / f"{k}.tsv").exists()}
        row = {"n": len(rel), "spec": "v2", "mrr": {k: sum(v.values()) / len(v) for k, v in pq.items()}}
        if split == "mgb3u_test" and p1:
            ci = bootstrap_ci(pq["S2"], pq["B2-5b"], {q["qid"]: q["group"] for q in qs}, CFG["stats"]["n_boot"], 0.05,
                              CFG["seed"])
            row["primary"] = {"mean_diff": p1["estimate"], "p_value": p1["p"], "n_queries": p1["n"],
                              "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
        out[split] = row
    return out


@app.get("/api/results")
def results():
    """Headline numbers of the frozen v1 run (results/tables) and the v2 run (runs/, results/v2): MRR@10 per
    system and the primary test of each. Numbers only."""
    systems = ["B0", "B1-5b", "B2-5b", "S1", "S2", "O1"]
    out = {}
    for split in ("eg_test", "mgb3_test", "eg_dev"):
        f = ROOT / "results" / "tables" / f"{split}.per_query.json"
        if not f.exists():
            continue
        rr = json.loads(f.read_text())
        row = {"n": len(rr.get("S2", {})), "mrr": {k: sum(rr[k].values()) / len(rr[k]) for k in systems if rr.get(k)}}
        g = f.with_name(f"{split}.significance.json")
        if g.exists():
            sig = json.loads(g.read_text())
            row["primary"] = {**sig.get("primary", {}), **{k: sig.get("primary_ci", {}).get(k) for k in ("ci_low", "ci_high")}}
        out[split] = row
    out.update(_v2_results())
    return out


# results files the pages may read (development now, test after the final run); text never leaves the server
RESULTS = {"calibration_dev", "detect_eg_dev", "detect_mgb3_test", "covariates_eg_dev", "covariates_mgb3_test",
           "question_eg_qdev", "question_ma_qdev", "s3_eg_dev", "scale_mgb3_test", "dialect_matrix", "claims",
           "detect_mgb3u_test", "detect_ma_test", "covariates_mgb3u_test", "covariates_ma_test", "scale_mgb3u_test",
           "question_eg_test", "question_ma_test", "audit_mgb3u_test"}
TEXT_KEYS = re.compile(r"(^|_)(text|query|queries_text|hyp|hyps|ref|refs|transcript|raw|spliced)($|_)")


def numbers_only(x, texty: bool = False):
    """Numbers stay. A string survives only if short and not under a text-like key (at any depth); per-query
    tables keyed by query id are dropped. So no transcript, hypothesis or query text can reach the browser."""
    if isinstance(x, dict):
        return {k: numbers_only(v, texty or bool(TEXT_KEYS.search(k))) for k, v in x.items() if "per_query" not in k}
    if isinstance(x, list):
        return [numbers_only(v, texty) for v in x if not isinstance(v, str) or (len(v) < 40 and not texty)]
    if isinstance(x, str) and (len(x) >= 40 or texty):
        return None
    return x


@app.get("/api/results/{name}")
def result_file(name: str):
    if name not in RESULTS:
        raise HTTPException(404, "not a published results file")
    f = ROOT / "results" / "v2" / f"{name}.json"
    if not f.exists():
        return {"missing": True}
    return numbers_only(json.loads(f.read_text()))


@app.get("/api/question_examples/{index}")
def question_examples(index: str):
    """Three labelled clips of the index for the Questions page: two questions with no question word that the
    detector catches, and one statement. Transcripts go to the local page only."""
    d = demo_of(index)
    if not d.quest:
        return []
    picks = {"unmarked": [], "S": []}
    for c in d.idx:
        r = d.quest.rows.get(c.clip_id)
        pr = d.quest.prob(c.clip_id)
        if not r or pr is None or not (2.0 <= r.get("duration", 0) <= 6.0):
            continue
        if r.get("label") == "Q" and r.get("qtype") == "unmarked" and pr >= d.quest.model["threshold"]:
            picks["unmarked"].append((pr, c))
        elif r.get("label") == "S" and pr < d.quest.model["threshold"] / 2:
            picks["S"].append((-pr, c))
    out = []
    for kind, n in (("unmarked", 2), ("S", 1)):
        for score, c in sorted(picks[kind], key=lambda t: -t[0])[:n]:
            out.append({"clip_id": c.clip_id, "kind": "question" if kind == "unmarked" else "statement",
                        "prob": round(abs(score), 3), "line": (c.raws[0] if c.raws else c.hyps[0]),
                        "slope_500": d.quest.rows[c.clip_id].get("st_slope_500")})
    return out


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


def sealed(d: Demo, out: dict) -> bool:
    """MasriSeek's top result gets the seal (calibrated probability at or above tau)."""
    m = out["sides"]["masriseek"]
    if not d.trust or m["abstain"] or not m["hits"]:
        return False
    pr = m["probs"].get(m["hits"][0].clip_id)
    return pr is not None and pr >= d.trust.tau["S2"]


def live_showcase(d: Demo, n: int = 8) -> list[dict]:
    """Demo.showcase, kept only where this build still ranks a relevant clip first and does not abstain, then
    ordered for telling: few learned swaps first (one to four read best on screen), then the higher probability."""
    keep = []
    for q in d.showcase(n=40):
        out = d.search(q["text"])
        res, m = out["res"], out["sides"]["masriseek"]
        truth = d.truth.get(res["query_norm"])
        if truth and not m["abstain"] and d.first_correct(res, "masriseek", truth) == 1:
            top = m["hits"][0].clip_id
            edits = len(d.why(top, d.eng.search(q["text"]))["edits"])
            keep.append((not 1 <= edits <= 4, edits, -(m["probs"].get(top) or 0.0), q))
    return [t[-1] for t in sorted(keep, key=lambda t: t[:3])[:n]]


def scenes(d: Demo, split: str) -> dict:
    """Presenter mode: a phrase that is not in the set and makes MasriSeek abstain, a labelled phrase whose top
    result gets the seal, and a labelled phrase whose MasriSeek top 3 holds a clip said as a question."""
    from common import queries
    out = {}
    try:
        absent = queries(split.replace("_", "_absent_", 1))
    except (OSError, SystemExit):
        absent = []
    for q in absent[:60]:
        if d.search(q["text"])["sides"]["masriseek"]["abstain"]:
            out["absent"] = q["text"]
            break
    # the seal: a labelled phrase MasriSeek ranks right and is sure of; one keyword search ranks lower if any
    best = None
    for q in queries(split)[:150]:
        o = d.search(q["text"])
        truth = d.truth.get(o["res"]["query_norm"])
        if truth and sealed(d, o) and d.first_correct(o["res"], "masriseek", truth) == 1:
            best = best or q["text"]
            if d.first_correct(o["res"], "b2", truth) != 1:
                best = q["text"]
                break
    if best:
        out["sealed"] = best
    first = SHOWCASE[split][0]["text"] if SHOWCASE.get(split) else None
    labelled = [q["text"] for q in SHOWCASE.get(split, [])] + [q["text"] for q in d.showcase(n=60)]
    for text in (t for t in labelled if t != first):
        hits = d.search(text)["sides"]["masriseek"]["hits"][:3]
        if d.quest and any(d.quest.is_question(h.clip_id) for h in hits):
            out["question"] = text
            break
    return out


def export(out: Path) -> None:
    """A static public copy of the site in `out`: the Story (on the team's illustration), Evidence,
    and About, with the numbers as data/*.json snapshots of the same endpoints and
    the same whitelist. No Search page, audio, transcript, query text or clip id. A person on the team reads it
    before it goes anywhere; this command never publishes it."""
    import shutil
    from service import Trust
    out = out.resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("write the public copy outside the repository, so it is never committed before a person checks it")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    skip = {"search.html", "js/search.js", "css/search.css"}
    for f in STATIC.rglob("*"):
        rel = f.relative_to(STATIC).as_posix()
        if f.is_dir() or rel in skip:
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".html":
            html = f.read_text(encoding="utf-8")
            assert '<meta charset="utf-8">' in html, rel
            meta = '<meta charset="utf-8">\n<meta name="masriseek-build" content="public">'
            dst.write_text(html.replace('<meta charset="utf-8">', meta, 1), encoding="utf-8")
        else:
            shutil.copyfile(f, dst)
    t = Trust()
    data = {"config": {"indexes": [], "n": N, "tau": t.tau, "tau_abs": t.tau_abs, "examples": []},
            "results": results(), "dialects": dialects()}
    data.update({f"results_{name}": result_file(name) for name in sorted(RESULTS)})
    (out / "data").mkdir()
    for name, obj in data.items():
        (out / "data" / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"public copy in {out}: {len(data)} data files. Serve it with: python -m http.server -d {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+", default=["eg_dev"], help="splits to load, e.g. eg_dev eg_test")
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--offline", action="store_true", help="never touch the network (models and audio already cached)")
    ap.add_argument("--export", type=Path, metavar="DIR", help="write the static public copy to DIR and exit")
    a = ap.parse_args()
    if a.export:
        export(a.export)
        return
    for split in a.index:
        print(f"loading {split} ...", flush=True)
        DEMOS[split] = Demo(split, a.model, cached=True, v2=True)
        SHOWCASE[split] = live_showcase(DEMOS[split])
        SCENES[split] = scenes(DEMOS[split], split)
        print(f"  showcase {len(SHOWCASE[split])}, scenes {sorted(SCENES[split])}", flush=True)
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    print(f"MasriSeek: http://{HOST}:{a.port}", flush=True)
    uvicorn.run(app, host=HOST, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
