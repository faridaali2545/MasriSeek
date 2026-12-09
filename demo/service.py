"""Demo service: everything the Gradio app (app.py) and the showcase site (site.py) share.

Moved out of app.py unchanged: the trust layer (calibrated probability, ✓, "not in the archive"), the
question detector, playback from the aligned start, and the per-result facts behind each card. app.py
turns them into Gradio HTML; site.py serves them as JSON. Licence: Casablanca audio and transcripts stay
on this machine (CC BY-NC-ND), so neither front end may publish them.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT, ROOT / "scripts", ROOT / "demo"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from common import CFG, corpus_of, manifest, p, split_index  # noqa: E402
from engine import Engine, load_b2_params, match_edits  # noqa: E402

from masriseek.data_sources import AudioSource  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402

EXAMPLES = ["مصاريف الجامعة", "الامتحانات", "عايز اشتغل", "الجامعة", "المحاضرة"]
N = 5
POOL = 20          # results kept before the question filter picks the N shown
PRE_ROLL_S = 0.3   # start playback a little before the aligned start
SR = 16_000


def examples() -> list[str]:
    """demo/examples.txt (the hand-written natural queries, one per line) if present, else the v1 list."""
    f = ROOT / "demo" / "examples.txt"
    lines = [x.strip() for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    return [x for x in lines if x and not x.startswith("#")] or EXAMPLES


class Playback:
    """Audio from the aligned start of the match: cached frame posteriors when there, else computed once."""

    def __init__(self, split: str):
        import numpy as np

        from masriseek.timealign import Aligner
        self.np, self.aligner = np, Aligner()
        f = p("cache", "align", f"emissions_{split}.npz")
        self.cache = dict(np.load(f)) if f.exists() else {}

    def span(self, cid: str, audio, hyp: str, span: tuple[int, int]) -> tuple[float, float] | None:
        if not hyp or span[1] <= span[0]:
            return None
        lp = self.cache.get(cid)
        if lp is None:
            lp = self.cache[cid] = self.aligner.log_probs(audio)
        return self.aligner.align(audio, hyp, lp=lp.astype(self.np.float32)).span(*span)

    def clip(self, cid: str, audio, hyp: str, span: tuple[int, int]):
        s = self.span(cid, audio, hyp, span)
        if s is None:
            return audio, None
        return audio[int(max(s[0] - PRE_ROLL_S, 0.0) * SR):], s[0]


class Trust:
    """Calibrated probabilities, ✓ and "not in the archive" from the frozen trust layer (workstream A)."""

    def __init__(self):
        import yaml
        from trust import probabilities
        self.probabilities = probabilities
        self.cals = json.loads(p("models", "calibrator.json").read_text())
        v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["trust"]
        self.tau, self.tau_abs, self.provisional = {}, {}, {}
        for system in self.cals:
            t, ta = (v2.get("tau") or {}).get(system), (v2.get("tau_abs") or {}).get(system)
            self.provisional[system] = t is None
            self.tau[system] = self.cals[system].get("tau") if t is None else t
            self.tau_abs[system] = self.cals[system].get("tau_abs") if ta is None else ta

    def probs(self, system: str, top: list[tuple[str, float]], query_norm: str) -> dict[str, float]:
        if not top:
            return {}
        cq = self.probabilities([("q", c, s) for c, s in top], {}, {"q": query_norm}, self.cals[system])
        return dict(cq["q"])


class Questions:
    """'Said as a question' from the frozen text+pitch detector (workstream C) and cached clip features."""

    def __init__(self, corpus: str):
        from masriseek.io import read_jsonl
        from masriseek.prosody import question_probability
        code = {"casablanca_eg": "eg", "casablanca_ma": "ma"}.get(corpus, "eg")
        self.model = json.loads(p("models", f"question_{code}.json").read_text())
        f = p("cache", "prosody", f"{corpus}.jsonl")
        self.rows = {r["clip_id"]: r for r in read_jsonl(f)} if f.exists() else {}
        self.qp = question_probability

    def prob(self, cid: str) -> float | None:
        return self.qp(self.model["text_pitch"], self.rows.get(cid))

    def is_question(self, cid: str) -> bool:
        pr = self.prob(cid)
        return pr is not None and pr >= self.model["threshold"]


def f0_track(audio) -> tuple[list[float], list[float | None]]:
    """Pitch track of a clip (seconds, Hz; None where unvoiced), the same call as the Gradio F0 plot."""
    import numpy as np

    from masriseek.prosody import pitch_track
    t, f = pitch_track(audio, SR, (60, 500))
    return [round(float(x), 3) for x in t], [round(float(x), 1) if np.isfinite(x) else None for x in f]


def peaks(audio, n: int = 400) -> list[float]:
    """n waveform peaks (max |x| per slice, scaled to the clip's loudest sample) for the site's player."""
    import numpy as np
    x = np.abs(np.asarray(audio, dtype=np.float32))
    if not len(x):
        return []
    edges = np.linspace(0, len(x), n + 1).astype(int)
    pk = np.array([x[a:b].max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    top = pk.max() or 1.0
    return [round(float(v / top), 3) for v in pk]


class Demo:
    """One index with both searches and the v2 layers on top, loaded once (the old app.build state)."""

    def __init__(self, split: str, model_name: str, verify: bool = False, cached: bool = False,
                 align: bool = False, v2: bool = False):
        self.split, self.v2 = split, v2
        self.idx = split_index(split, 5)
        self.model = EditModel.load(str(p("models", f"{model_name}.npz")))
        self.m = manifest(corpus_of(split))
        self.src = AudioSource()
        verifier, fusion = None, None
        if verify:
            from masriseek.verify import splice
            from masriseek.whisper_asr import WhisperASR
            asr = WhisperASR()
            fusion = json.loads(p("models", "fusion.json").read_text())
            by_id = {c.clip_id: c for c in self.idx}
            model, m, src = self.model, self.m, self.src

            def verifier(qn, q_raw, top):
                out = {}
                for cid, _, br in top:
                    c = by_id[cid]
                    _, s, e = model.best_span(qn, c.hyps[br])
                    raw = c.raws[br]
                    enc = asr.encode(asr.features([src.get(m[cid])]))
                    (lo, no), (ls, ns) = asr.score_texts(enc, [raw, splice(raw, s, e, q_raw)])
                    n_q = len(asr.tok.encode(" " + q_raw.strip(), add_special_tokens=False))
                    out[cid] = {"delta_sum": ls - lo, "delta_tok": ls / max(ns, 1) - lo / max(no, 1),
                                "delta_q": (ls - lo) / max(n_q, 1)}[CFG["verify"]["feature"]]
                return out
        elif cached:
            from masriseek.io import iter_jsonl
            from masriseek.normalize import normalize
            fusion = json.loads(p("models", "fusion.json").read_text())
            stored = {}
            absent = p("cache", "verify", split.replace("_", "_absent_", 1) + ".jsonl")   # phrases not in the set
            chips = p("cache", "verify", f"examples_{split}.jsonl")                      # 29_demo_examples.py
            for f in [p("cache", "verify", f"{split}.jsonl")] + [g for g in (absent, chips) if g.exists()]:
                for r in iter_jsonl(f):
                    stored.setdefault(normalize(r["query_raw"]), {})[r["clip_id"]] = r[CFG["verify"]["feature"]]

            def verifier(qn, q_raw, top):
                return stored.get(qn)
        self.eng = Engine(self.idx, self.model, load_b2_params(str(p("configs", "tuned_baselines.json"))),
                          POOL if v2 else N, fusion, verifier)
        self.by_id = {c.clip_id: c for c in self.idx}
        self.play = Playback(split) if (align or v2) else None
        self.trust = Trust() if v2 else None
        self.quest = Questions(corpus_of(split)) if v2 else None
        self.truth = self._truth(split)

    @staticmethod
    def _truth(split: str) -> dict[str, set[str]]:
        """Relevant clips of the split's own labelled queries, by normalized query text (empty if none)."""
        from common import queries
        from masriseek.normalize import normalize
        try:
            return {normalize(q["text"]): set(q["relevant"]) for q in queries(split)}
        except (OSError, SystemExit):
            return {}

    def showcase(self, n: int = 8) -> list[dict]:
        """Labelled queries of this split where keyword search misses and MasriSeek ranks a relevant clip first
        (results/tables/<split>.per_query.json, reciprocal ranks of the v1 run). Picked by that rule, so
        they show the kind of query MasriSeek fixes, not its average: the Evidence page carries the averages."""
        from common import queries
        f = p("results", "tables", f"{self.split}.per_query.json")
        if not f.exists():
            return []
        rr = json.loads(f.read_text())
        s2, b2 = rr.get("S2", {}), rr.get("B2-5b", {})
        text = {q["qid"]: q["text"] for q in queries(self.split)}
        picks = sorted((b2.get(q, 0.0), q) for q, v in s2.items() if v == 1.0 and b2.get(q, 0.0) <= 1 / 3 and q in text)
        return [{"qid": q, "text": text[q], "keyword_rr": b} for b, q in picks[:n]]

    def first_correct(self, res: dict, side: str, relevant: set[str]) -> int | None:
        """Rank of the first relevant clip in a side's top 20 (None: not in the top 20)."""
        return next((k for k, (cid, _) in enumerate(res[f"{side}_top"], 1) if cid in relevant), None)

    def trace(self, cid: str, res: dict) -> dict:
        """Everything the How it works page shows for one result: every Whisper guess with its best match
        highlighted, whether the exact query letters occur in it (what keyword search needs), and why()."""
        from engine import highlight
        c, qn = self.by_id[cid], res["query_norm"]
        hyps = []
        for k, h in enumerate(c.hyps):
            _, s, e = self.model.best_span(qn, h)
            hyps.append({"html": highlight(c.raws[k] if c.raws else h, (s, e)), "exact": bool(qn) and qn in h})
        return {"query_norm": qn, "hyps": hyps, **self.why(cid, res)}

    def audio(self, cid: str):
        return self.src.get(self.m[cid])

    def search(self, query: str, only_questions: bool = False) -> dict:
        """Both result lists (N each, after the question filter), their probabilities and the notes."""
        res = self.eng.search(query or "")
        sides, notes = {}, []
        for side in ("b2", "masriseek"):
            hits = res[side]
            if only_questions and self.quest:
                hits = [h for h in hits if self.quest.is_question(h.clip_id)]
            hits = hits[:N]
            probs, top_p, abstain = {}, None, False
            if self.trust and (side == "b2" or res["verified"]):
                system = "B2-5b" if side == "b2" else "S2"
                probs = self.trust.probs(system, res[f"{side}_top"], res["query_norm"])
                top_p = max(probs.values()) if probs else None
                ta = self.trust.tau_abs.get(system)
                name = "Keyword search" if side == "b2" else "MasriSeek"
                if top_p is not None and ta is not None and top_p < ta:
                    abstain = True
                    notes.append(f"{name}: <b>not in the archive</b> (best match {top_p:.0%})")
                if self.trust.provisional.get(system):
                    notes.append(f"{name}: thresholds provisional (development)")
            elif self.trust and side == "masriseek":
                notes.append("MasriSeek: probabilities need Whisper verification (S2); this query ran stage 1 only")
            sides[side] = {"hits": hits, "probs": probs, "top_p": top_p, "abstain": abstain}
        return {"res": res, "sides": sides, "notes": notes}

    def result(self, side: str, h, probs: dict, first: bool, audio=None) -> dict:
        """The facts on one result card: probability, ✓, question flag and the aligned start of the match."""
        audio = self.audio(h.clip_id) if audio is None else audio
        span = self.play.span(h.clip_id, audio, h.hyp, h.span) if self.play else None
        system = "S2" if side == "masriseek" else "B2-5b"
        pr = probs.get(h.clip_id) if self.trust else None
        tau = self.trust.tau[system] if self.trust else None
        return {"rank": h.rank, "clip_id": h.clip_id, "score": h.score, "html": h.html, "prob": pr,
                "check": bool(first and pr is not None and tau is not None and pr >= tau),
                "question": bool(self.trust and self.quest and self.quest.is_question(h.clip_id)),
                "span_s": list(span) if span else None,
                "start_s": max(span[0] - PRE_ROLL_S, 0.0) if span else 0.0}

    def why(self, cid: str, res: dict) -> dict:
        """Why a MasriSeek result: the hypothesis it matched in, the learned edits used, the verification."""
        c = self.by_id[cid]
        b = res["best_rank"].get(cid, 0)
        edits = match_edits(self.model, res["query_norm"], c.hyps[b]) if c.hyps else []
        return {"hyp_rank": b + 1, "n_hyps": len(c.hyps), "edits": edits, "delta": res["deltas"].get(cid)}
