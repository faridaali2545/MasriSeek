"""Gradio demo: type an Egyptian Arabic phrase, compare keyword search (B2) with MasriSeek.

Run locally (licence: never publish Casablanca audio):
  python demo/app.py --split eg_test --model edit_eg              # CPU, stage 1 only
  python demo/app.py --split eg_test --model edit_eg --verify     # GPU, full S2
  python demo/app.py --split eg_test --model edit_eg --cached-verify
      # CPU, full S2 for the split's own queries: Whisper verification scores computed on GPU by
      # 09_verify.py (cache/verify/<split>.jsonl); any other query falls back to stage 1
  python demo/app.py --split eg_test --model edit_eg --cached-verify --align
      # v2 (L5): each result plays from the second where the match is said (CTC aligner,
      # masriseek/timealign.py; frame posteriors cached by 24_align_spans.py emissions)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "demo"))

import gradio as gr  # noqa: E402
from common import CFG, corpus_of, manifest, p, split_index  # noqa: E402
from engine import Engine, load_b2_params  # noqa: E402

from masriseek.data_sources import AudioSource  # noqa: E402
from masriseek.editmodel import EditModel  # noqa: E402

EXAMPLES = ["مصاريف الجامعة", "الامتحانات", "عايز اشتغل", "الجامعة", "المحاضرة"]
N = 5


PRE_ROLL_S = 0.3   # start playback a little before the aligned start


class Playback:
    """Audio from the aligned start of the match: cached frame posteriors when there, else computed once."""

    def __init__(self, split: str):
        import numpy as np

        from masriseek.timealign import Aligner
        self.np, self.aligner = np, Aligner()
        f = p("cache", "align", f"emissions_{split}.npz")
        self.cache = dict(np.load(f)) if f.exists() else {}

    def clip(self, cid: str, audio, hyp: str, span: tuple[int, int]):
        if not hyp or span[1] <= span[0]:
            return audio, None
        lp = self.cache.get(cid)
        if lp is None:
            lp = self.cache[cid] = self.aligner.log_probs(audio)
        start, _ = self.aligner.align(audio, hyp, lp=lp.astype(self.np.float32)).span(*span)
        k = int(max(start - PRE_ROLL_S, 0.0) * 16_000)
        return audio[k:], start


def build(split: str, model_name: str, verify: bool, cached: bool = False, align: bool = False):
    idx = split_index(split, 5)
    model = EditModel.load(str(p("models", f"{model_name}.npz")))
    m = manifest(corpus_of(split))
    src = AudioSource()
    verifier, fusion = None, None
    if verify:
        import json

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
        import json

        from masriseek.io import iter_jsonl
        from masriseek.normalize import normalize
        fusion = json.loads(p("models", "fusion.json").read_text())
        stored = {}
        for r in iter_jsonl(p("cache", "verify", f"{split}.jsonl")):
            stored.setdefault(normalize(r["query_raw"]), {})[r["clip_id"]] = r[CFG["verify"]["feature"]]

        def verifier(qn, q_raw, top):
            return stored.get(qn)
    eng = Engine(idx, model, load_b2_params(str(p("configs", "tuned_baselines.json"))), N, fusion, verifier)
    play = Playback(split) if align else None

    def run(query):
        res = eng.search(query or "")
        vals = []
        for side in ("b2", "masriseek"):
            hits = res[side]
            for k in range(N):
                if k < len(hits):
                    h = hits[k]
                    audio, start = src.get(m[h.clip_id]), None
                    if play is not None:
                        audio, start = play.clip(h.clip_id, audio, h.hyp, h.span)
                    at = f" | plays from {start:.1f} s" if start is not None else ""
                    vals.append(f"<b>#{h.rank}</b> <code>{h.clip_id}</code> score {h.score:.3f}{at}{h.html}")
                    vals.append((16_000, audio))
                else:
                    vals.append("")
                    vals.append(None)
        status = f"normalized query: {res['query_norm']} | {res['mode']} | B2 {res['ms_b2']} ms, " \
                 f"MasriSeek {res['ms_masriseek']} ms"
        return [status] + vals

    with gr.Blocks(title="MasriSeek") as demo:
        gr.Markdown("## MasriSeek: find Egyptian Arabic clips even when Whisper mishears them")
        q = gr.Textbox(label="Query", rtl=True, placeholder="مثلاً: مصاريف الجامعة")
        go = gr.Button("Search", variant="primary")
        status = gr.Markdown()
        outs = []
        with gr.Row():
            for title in ("Keyword search (B2)", "MasriSeek"):
                with gr.Column():
                    gr.Markdown(f"### {title}")
                    for _ in range(N):
                        outs.append(gr.HTML())
                        outs.append(gr.Audio(type="numpy", interactive=False))
        gr.Examples(EXAMPLES, inputs=q)
        go.click(run, inputs=q, outputs=[status] + outs)
        q.submit(run, inputs=q, outputs=[status] + outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_test")
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--cached-verify", dest="cached", action="store_true",
                    help="use the GPU verification scores already in cache/verify for the split's queries")
    ap.add_argument("--align", action="store_true", help="play each result from the aligned start of the match")
    ap.add_argument("--share", action="store_true", help="public link: do NOT use with Casablanca audio")
    a = ap.parse_args()
    build(a.split, a.model, a.verify, a.cached, a.align).launch(share=a.share)
