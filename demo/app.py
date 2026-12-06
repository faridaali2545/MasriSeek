"""Gradio demo: type an Egyptian Arabic phrase, compare keyword search (B2) with MasriSeek.

Run locally (licence: never publish Casablanca audio):
  python demo/app.py --split eg_test --model edit_eg              # CPU, stage 1 only
  python demo/app.py --split eg_test --model edit_eg --verify     # GPU, full S2
  python demo/app.py --split eg_test --model edit_eg --cached-verify
      # CPU, full S2 for the split's own queries: Whisper verification scores computed on GPU by
      # 09_verify.py (cache/verify/<split>.jsonl); any other query falls back to stage 1
  python demo/app.py --split eg_dev --model edit_eg --cached-verify --v2
      # v2 (workstream F): calibrated probability, ✓ and "not in the archive", playback from the aligned
      # start (masriseek/timealign.py), "said as a question" tag and filter, F0 plot, why-panel.
      # --align alone adds only the playback offset.

v2 needs models/calibrator.json (17_calibrate.py), models/question_eg.json and cache/prosody (20/21),
and for speed cache/align/emissions_<split>.npz (24_align_spans.py emissions).
"""
import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "demo"))

import gradio as gr  # noqa: E402
from common import CFG, corpus_of, manifest, p, split_index  # noqa: E402
from engine import Engine, load_b2_params, match_edits  # noqa: E402

from masriseek.data_sources import AudioSource  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402

EXAMPLES = ["مصاريف الجامعة", "الامتحانات", "عايز اشتغل", "الجامعة", "المحاضرة"]
N = 5
POOL = 20          # results kept before the question filter picks the N shown
PRE_ROLL_S = 0.3   # start playback a little before the aligned start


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
        return audio[int(max(s[0] - PRE_ROLL_S, 0.0) * 16_000):], s[0]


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


def f0_figure(audio, span):
    """A small pitch plot of the clip with the matched span shaded (shapes only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from masriseek.prosody import pitch_track
    t, f = pitch_track(audio, 16_000, (60, 500))
    fig, ax = plt.subplots(figsize=(4.2, 1.4), dpi=80)
    ax.plot(t, f, ".", ms=2, color="#1d4ed8")
    if span:
        ax.axvspan(span[0], span[1], color="#facc15", alpha=0.4, lw=0)
    ax.set_xlim(0, len(audio) / 16_000)
    ax.set_ylim(50, 500)
    ax.set_xlabel("s", fontsize=7)
    ax.set_ylabel("F0 Hz", fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    plt.close(fig)
    return fig


def build(split: str, model_name: str, verify: bool, cached: bool = False, align: bool = False, v2: bool = False):
    idx = split_index(split, 5)
    model = EditModel.load(str(p("models", f"{model_name}.npz")))
    m = manifest(corpus_of(split))
    src = AudioSource()
    verifier, fusion = None, None
    if verify:
        from masriseek.verify import splice
        from masriseek.whisper_asr import WhisperASR
        asr = WhisperASR()
        fusion = json.loads(p("models", "fusion.json").read_text())
        by_id = {c.clip_id: c for c in idx}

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
        for r in iter_jsonl(p("cache", "verify", f"{split}.jsonl")):
            stored.setdefault(normalize(r["query_raw"]), {})[r["clip_id"]] = r[CFG["verify"]["feature"]]

        def verifier(qn, q_raw, top):
            return stored.get(qn)
    eng = Engine(idx, model, load_b2_params(str(p("configs", "tuned_baselines.json"))), POOL if v2 else N,
                 fusion, verifier)
    by_id = {c.clip_id: c for c in idx}
    play = Playback(split) if (align or v2) else None
    trust = Trust() if v2 else None
    quest = Questions(corpus_of(split)) if v2 else None

    def card(side, h, probs, res, first):
        """HTML of one result, its audio and (MasriSeek, v2) the F0 plot."""
        audio = src.get(m[h.clip_id])
        span = play.span(h.clip_id, audio, h.hyp, h.span) if play else None
        if span:
            audio = audio[int(max(span[0] - PRE_ROLL_S, 0.0) * 16_000):]
        head = f"<b>#{h.rank}</b> <code>{h.clip_id}</code> score {h.score:.3f}"
        if trust:
            system = "S2" if side == "masriseek" else "B2-5b"
            pr = probs.get(h.clip_id)
            if pr is not None:
                head += f" · <b>{pr:.0%}</b>"
                if first and trust.tau[system] is not None and pr >= trust.tau[system]:
                    head += ' <span title="calibrated precision floor 0.90" style="color:#15803d">✓</span>'
            if quest and quest.is_question(h.clip_id):
                head += ' · <span style="background:#e0e7ff;padding:0 4px;border-radius:4px">؟ said as a question</span>'
        if span:
            head += f" · plays from {span[0]:.1f} s"
        body = head + h.html
        plot = None
        if v2 and side == "masriseek":
            c = by_id[h.clip_id]
            b = res["best_rank"].get(h.clip_id, 0)
            edits = match_edits(model, res["query_norm"], c.hyps[b]) if c.hyps else []
            delta = res["deltas"].get(h.clip_id)
            why = [f"matched in Whisper hypothesis {b + 1} of {len(c.hyps)}",
                   "learned edits used: " + (" ".join(html.escape(e) for e in edits) if edits else "none (exact)"),
                   f"verification Δ: {delta:+.3f}" if delta is not None else "verification: not run for this query"]
            body += "<details><summary>why this result</summary><ul>" + "".join(f"<li>{w}</li>" for w in why) + \
                    "</ul></details>"
            plot = f0_figure(src.get(m[h.clip_id]), (span[0], span[1]) if span else None)
        return body, (16_000, audio), plot

    def run(query, only_questions=False):
        res = eng.search(query or "")
        vals, notes = [], []
        for side in ("b2", "masriseek"):
            hits = res[side]
            if only_questions and quest:
                hits = [h for h in hits if quest.is_question(h.clip_id)]
            hits = hits[:N]
            probs, top_p = {}, None
            if trust and (side == "b2" or res["verified"]):
                system = "B2-5b" if side == "b2" else "S2"
                probs = trust.probs(system, res[f"{side}_top"], res["query_norm"])
                top_p = max(probs.values()) if probs else None
                ta = trust.tau_abs.get(system)
                name = "Keyword search" if side == "b2" else "MasriSeek"
                if top_p is not None and ta is not None and top_p < ta:
                    notes.append(f"{name}: <b>not in the archive</b> (best match {top_p:.0%})")
                if trust.provisional.get(system):
                    notes.append(f"{name}: thresholds provisional (development)")
            elif trust and side == "masriseek":
                notes.append("MasriSeek: probabilities need Whisper verification (S2); this query ran stage 1 only")
            for k in range(N):
                if k < len(hits):
                    body, audio, plot = card(side, hits[k], probs, res, k == 0 and not only_questions)
                    vals += [body, audio] + ([plot] if v2 and side == "masriseek" else [])
                else:
                    vals += ["", None] + ([None] if v2 and side == "masriseek" else [])
        status = f"normalized query: {res['query_norm']} | {res['mode']} | B2 {res['ms_b2']} ms, " \
                 f"MasriSeek {res['ms_masriseek']} ms" + ("<br>" + "<br>".join(notes) if notes else "")
        return [status] + vals

    with gr.Blocks(title="MasriSeek") as demo:
        gr.Markdown("## MasriSeek: find Egyptian Arabic clips even when Whisper mishears them")
        q = gr.Textbox(label="Query", rtl=True, placeholder="مثلاً: مصاريف الجامعة")
        with gr.Row():
            go = gr.Button("Search", variant="primary")
            only_q = gr.Checkbox(label="Only clips said as a question", value=False, visible=v2)
        status = gr.Markdown()
        outs = []
        with gr.Row():
            for side, title in (("b2", "Keyword search (B2)"), ("masriseek", "MasriSeek")):
                with gr.Column():
                    gr.Markdown(f"### {title}")
                    for _ in range(N):
                        outs.append(gr.HTML())
                        outs.append(gr.Audio(type="numpy", interactive=False))
                        if v2 and side == "masriseek":
                            outs.append(gr.Plot(show_label=False))
        gr.Examples(examples(), inputs=q)
        go.click(run, inputs=[q, only_q], outputs=[status] + outs)
        q.submit(run, inputs=[q, only_q], outputs=[status] + outs)
        only_q.change(run, inputs=[q, only_q], outputs=[status] + outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_test")
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--cached-verify", dest="cached", action="store_true",
                    help="use the GPU verification scores already in cache/verify for the split's queries")
    ap.add_argument("--align", action="store_true", help="play each result from the aligned start of the match")
    ap.add_argument("--v2", action="store_true", help="the v2 trust, question and why-panel features (implies --align)")
    ap.add_argument("--share", action="store_true", help="public link: do NOT use with Casablanca audio")
    a = ap.parse_args()
    build(a.split, a.model, a.verify, a.cached, a.align, a.v2).launch(share=a.share)
