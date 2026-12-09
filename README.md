# MasriSeek

Search Egyptian Arabic speech by typed phrase, even when Whisper mishears it.
Whisper large-v3 stays frozen; we train a small character-level error model with EM
(Ristad & Yianilos pair-HMM) and re-check the top candidates with Whisper itself.

DSAI 456 Speech Recognition · Ahmed Moatasem, Omar Zayed, Farida Ali, Malak Khaled.
The implementation plan (doc) is the source of truth for scope, schedule and rules.

## Results

From the single test run (commit tagged `final-run`), MRR@10:

| System | Casablanca EG-test (300 queries) | MGB-3 test, out of domain (200 queries) |
| --- | --- | --- |
| B0 exact match on the 1-best | 0.443 | 0.542 |
| B2 character n-gram + fuzzy search on the 5-best (best baseline) | 0.805 | 0.853 |
| S1 learned error model on the 5-best | 0.797 | 0.846 |
| **S2 = S1 + Whisper verification of the top 20** | **0.833** | **0.887** |
| O1 B2 on the human transcripts (ceiling) | 0.998 | 0.987 |

Whisper large-v3 WER on EG-test: 46.6% (CER 19.2%).

* **Registered test:** S2 vs B2-5b on EG-test, +0.028 (paired randomization p = 0.036, 95% CI
  +0.002 to +0.053). Significant, but below the +0.05 registered as the target, so the target is not met.
* **Q1:** the error model alone does not beat fuzzy search on the same 5-best (-0.008, not significant).
* **Q2:** Whisper verification adds +0.035 over stage 1 (Holm p < 0.001).
* **Q3:** at equal training text, an Egyptian-trained error model beats a Moroccan-trained one by +0.066
  on Egyptian speech (Holm p < 0.001). Its most likely edits follow Egyptian pronunciation
  (ث→س, ذ→ز, ظ→ز, ق dropped).

The decisions made on dev after the freeze (EG-train-only error model, the verification feature and the
fusion features) are logged with their numbers in `CHANGES.md`. Details: `notebooks/05_test_run.ipynb`.

## Quick start

```bash
uv venv && source .venv/bin/activate          # or: python -m venv .venv
uv pip install -r requirements.txt             # CPU work
```

## Notebooks

Each phase has a notebook that runs the scripts below and keeps its outputs (tables and plots).

| Notebook | Phase | Runs on | What it shows |
| --- | --- | --- | --- |
| `notebooks/01_data_audit.ipynb` | 0 (Week 1) | CPU | Casablanca Egypt audit, EG-train/dev/test splits, query sets |
| `notebooks/gpu_jobs.ipynb` | 0-2 | Kaggle / Colab GPU | Whisper 5-best decoding (smoke test, then every split) |
| `notebooks/02_asr_baselines_gate.ipynb` | 0 (Week 1) | CPU | Whisper WER/CER, baselines B0-B2 and O1, S1-U, the go/no-go gate, ranx cross-check |
| `notebooks/03_em_stage1.ipynb` | 1 | CPU | MGB-3 programme split, EM training curves, learned confusions, S1 and its ablations, Q3, minimal pairs, choice of the main model's training data |
| `notebooks/04_verify_fusion.ipynb` | 2 | CPU | verification feature check, fusion CV curves, out-of-fold S2 on dev, Q2 significance |
| `notebooks/05_test_run.ipynb` | 3 | CPU | the single test run (read from its output files): results, registered tests, minimal pairs, error analysis |

## Pipeline

| Step | Script | Owner | Runs on | Output |
| --- | --- | --- | --- | --- |
| Manifest + audit | `01_manifest_audit.py` | P1 | CPU | `data/manifest/*.jsonl` |
| Splits | `02_splits.py` | P1 | CPU | `data/splits/*.txt` (committed) |
| Queries + qrels | `03_queries.py` | P1 | CPU | `data/queries/*.jsonl`, `data/qrels/*.tsv` |
| Whisper 5-best | `04_decode.py` | P2 | GPU | `cache/nbest/*.jsonl` |
| WER / CER | `05_wer.py` | P3 | CPU | `results/wer/` |
| Baselines B0-B2, O1 | `06_baselines.py` | P3 | CPU | `runs/<split>/B*.tsv` |
| EM error model | `07_train_em.py` | P2 | CPU | `models/*.npz`, `results/curves/` |
| Stage 1 (S1, S1-U, ablations) | `08_stage1.py` | P2 | CPU | `runs/<split>/S1*.tsv` |
| Whisper verification | `09_verify.py` | P2 | GPU | `cache/verify/*.jsonl` |
| Fusion (S2) | `10_fuse.py` | P2 | CPU | `runs/<split>/S2.tsv`, `models/fusion.json` |
| Results table | `11_evaluate.py` | P3 | CPU | `results/tables/` |
| Significance | `12_significance.py` | P3 | CPU | `results/tables/*.significance.json` |
| Week-1 gate | `13_gate.py` | P3 | CPU | GO / NO-GO |
| Minimal pairs | `14_minimal_pairs.py` | P3 | CPU | `results/tables/minimal_pairs_<split>.json` |
| Error analysis | `15_error_analysis.py` | P3 | CPU | `results/tables/error_analysis_<split>.json` |
| The single test run | `final_run.sh` | P3 | CPU (+ GPU verify) | test tables and significance |
| Demo | `demo/app.py` | P4 | laptop | Gradio app |
| Demo example phrases, verified | `29_demo_examples.py` | P4 | GPU | `cache/verify/examples_<split>.jsonl` |
| Showcase site | `demo/site.py` | P4 | laptop | local site on 127.0.0.1; `--export` writes a numbers-only static copy |

The showcase site runs on the laptop only (Casablanca audio and transcripts never leave it):

```
python demo/site.py --offline                       # http://127.0.0.1:8000; no network once the caches exist
python demo/site.py --export ../masriseek-public    # numbers-only static copy; a person checks it before use
```

Open `/search.html?present=1` for presenter mode (arrow keys move between scenes, T switches to the dark stage theme).

## Shared interfaces (frozen in Week 1)

All formats are documented in `masriseek/io.py` and validated by `io.validate`.
Everyone imports the same normalizer (`masriseek/normalize.py`) and the same split files.
Runs are TREC-style TSV: `qid  Q0  clip_id  rank  score  system`.

## Rules

* **Test lock.** Scripts refuse `*_test` splits unless given `--i-am-running-the-final-test`.
  Only Person 3 passes it, once, on the first day of Week 6, from the commit tagged `final-run`.
* **Licence.** Casablanca is CC BY-NC-ND 4.0. Audio, transcripts and anything derived from them
  stay out of git and out of public places. Share caches through a private HF dataset repo
  (`scripts/sync_cache.py`). Perturbed audio is made in memory and never saved.
  This repo is public, so notebook outputs show counts, IDs and plots only, never transcript text.
* **Config.** Every value lives in `configs/default.yaml`; at the end of Week 1 it is copied to
  `configs/frozen.yaml` and tagged `spec-v1`. Later changes go in `CHANGES.md`.
* **Reviews.** One pull request per task; Data<->Modelling and Evaluation<->Demo review each other.
