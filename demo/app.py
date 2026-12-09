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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import gradio as gr  # noqa: E402
from service import N, Demo, examples  # noqa: E402  (Trust, Questions and Playback live in service.py)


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
    d = Demo(split, model_name, verify, cached, align, v2)
    trust = d.trust

    def card(side, h, probs, res, first):
        """HTML of one result, its audio and (MasriSeek, v2) the F0 plot."""
        full = d.audio(h.clip_id)
        r = d.result(side, h, probs, first, full)
        span = r["span_s"]
        audio = full[int(r["start_s"] * 16_000):] if span else full
        head = f"<b>#{h.rank}</b> <code>{h.clip_id}</code> score {h.score:.3f}"
        if trust:
            if r["prob"] is not None:
                head += f" · <b>{r['prob']:.0%}</b>"
                if r["check"]:
                    head += ' <span title="calibrated precision floor 0.90" style="color:#15803d">✓</span>'
            if r["question"]:
                head += ' · <span style="background:#e0e7ff;padding:0 4px;border-radius:4px">؟ said as a question</span>'
        if span:
            head += f" · plays from {span[0]:.1f} s"
        body = head + h.html
        plot = None
        if v2 and side == "masriseek":
            w = d.why(h.clip_id, res)
            why = [f"matched in Whisper hypothesis {w['hyp_rank']} of {w['n_hyps']}",
                   "learned edits used: " + (" ".join(html.escape(e) for e in w["edits"]) if w["edits"] else "none (exact)"),
                   f"verification Δ: {w['delta']:+.3f}" if w["delta"] is not None else "verification: not run for this query"]
            body += "<details><summary>why this result</summary><ul>" + "".join(f"<li>{x}</li>" for x in why) +                     "</ul></details>"
            plot = f0_figure(full, (span[0], span[1]) if span else None)
        return body, (16_000, audio), plot

    def run(query, only_questions=False):
        out = d.search(query, only_questions)
        res, vals = out["res"], []
        for side in ("b2", "masriseek"):
            hits, probs = out["sides"][side]["hits"], out["sides"][side]["probs"]
            for k in range(N):
                if k < len(hits):
                    body, audio, plot = card(side, hits[k], probs, res, k == 0 and not only_questions)
                    vals += [body, audio] + ([plot] if v2 and side == "masriseek" else [])
                else:
                    vals += ["", None] + ([None] if v2 and side == "masriseek" else [])
        notes = out["notes"]
        status = f"normalized query: {res['query_norm']} | {res['mode']} | B2 {res['ms_b2']} ms, "                  f"MasriSeek {res['ms_masriseek']} ms" + ("<br>" + "<br>".join(notes) if notes else "")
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
