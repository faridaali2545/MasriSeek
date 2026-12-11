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

### v2: a second registered run on sets never used before

The v2 claims were registered in `CHANGES.md` and every value frozen in `configs/frozen_v2.yaml` at the
commit tagged `spec-v2`; the untouched sets were then scored once with `scripts/final_run_v2.sh`. MRR@10:

| System | Official MGB-3 test, MGB-3u (500 queries) | Casablanca Morocco test (300 queries) |
| --- | --- | --- |
| B2 character n-gram + fuzzy search on the 5-best | 0.868 | 0.502 |
| S1 learned error model on the 5-best | 0.852 | 0.536 |
| **S2 = S1 + Whisper verification of the top 20** | **0.878** | **0.572** |
| O1 B2 on the human transcripts (ceiling) | 0.983 | 0.992 |

* **P1 (primary), not shown:** S2 vs B2-5b on MGB-3u, +0.010 (paired randomization p = 0.31, 95% CI
  -0.006 to +0.025). Keyword search is already at 0.868 there.
* **Holds:** S-1, verification adds +0.026 over S1 (Holm p < 0.001); Q-1 to Q-4, pitch adds +0.060 AUC to
  text for question detection on EG-test, unmarked questions end with a rise, wh-questions end lower, and
  rise-fall features help on Morocco (+0.022 AUC); C-1, the ✓ badge is right on 337 of 340 MGB-3u results
  (one-sided 95% bound 0.977, target 0.90).
* **Not shown:** S-3, a Moroccan error model on Moroccan speech (-0.018); S-4, an in-dialect model over six
  more Casablanca dialects (-0.005; five of six are positive, the Mauritanian model is not); S-5, ATWV at
  β = 40 (+0.018, Holm p = 0.16).
* **Descriptive:** Cllr 0.22 on MGB-3u and 0.48 on Morocco; "not in the archive" on 43% of absent and 4% of
  present queries; from 1,900 to 8,000 clips S1 loses 0.039 MRR@10 and its median latency grows to 1.8 s.
* **C-4, by ear:** one listener (two were registered, see `CHANGES.md`) heard the query in 97 of 99 ✓ results
  (precision 0.980, one-sided 95% bound 0.938) and in 37 of 50 results without ✓ (0.740).

Reruns after crashes during the run (same commit, no design change) are logged at the end of `CHANGES.md`.
Details: `notebooks/07_v2_run.ipynb`.

## Quick start

```bash
uv venv && source .venv/bin/activate          # or: python -m venv .venv
uv pip install -r requirements.txt             # every library, pinned
```

## Evaluate the trained models (Docker, CPU only)

One command loads the saved models and evaluates them on the test sets; nothing is trained.

```bash
docker pull <dockerhub-user>/dsai456-2627-<team-name>:final
docker run --rm <dockerhub-user>/dsai456-2627-<team-name>:final
docker run --rm -v "$PWD/out:/out" <dockerhub-user>/dsai456-2627-<team-name>:final   # also saves report.md and figures
```

`evaluate.py` (the image's default command; `python evaluate.py` runs the same thing outside Docker):

1. **Retrieval.** Rebuilds B2-5b, S1 and S2 on the Casablanca Egypt test (v1 primary, 300 queries) and the
   official MGB-3 test (v2 primary, 500 queries) from Whisper's 5-best, with the saved error model
   (`edit_eg.npz`), fusion weights (`fusion.json`) and tuned baseline, and prints MRR@10, Recall@5 and Recall@20.
2. **Registered tests.** The paired randomization tests of the v1 and v2 primary claims and S-1, with the fixed seed.
3. **Trust layer.** The ✓ badge's precision and bound, and "not in the archive" on absent phrases (`calibrator.json`).
4. **Training curves.** EM and fusion curves logged during training, and the error model's most likely edits.
5. **Error analysis.** The 30 worst Egypt-test queries of S2, by cause.

Every number is printed next to the registered run's value with a ✓ when they match. Whisper large-v3 is not
run in the image (decoding and verification need a GPU and hours): its 5-best lists and verification scores
come from the registered runs. Stage 1 runs on every CPU core in parallel: about 1.5 minutes on 4 cores.
Library versions are pinned (`requirements.txt`, core section) and every seed is fixed in `configs/`.

Building the image (team only, from a laptop that has the models and caches): `python docker/prepare_payload.py`
gathers the models, the test queries and labels, Whisper's 5-best for the test clips and its verification
scores (no audio, no human transcripts) into `docker/payload/`, then `docker build -t <name>:final .`. The
image holds data derived from CC BY-NC-ND recordings, so its Docker Hub repository stays private.

## Notebooks

Each phase has a notebook that runs the scripts below and keeps its outputs (tables and plots).

| Notebook | Phase | Runs on | What it shows |
| --- | --- | --- | --- |
| `notebooks/01_data_audit.ipynb` | 0 (Week 1) | CPU | Casablanca Egypt audit, EG-train/dev/test splits, query sets |
| `notebooks/02_asr_baselines_gate.ipynb` | 0 (Week 1) | CPU | Whisper WER/CER, baselines B0-B2 and O1, S1-U, the go/no-go gate, ranx cross-check |
| `notebooks/03_em_stage1.ipynb` | 1 | CPU | MGB-3 programme split, EM training curves, learned confusions, S1 and its ablations, Q3, minimal pairs, choice of the main model's training data, Whisper WER/CER per perturbation (L2) |
| `notebooks/04_verify_fusion.ipynb` | 2 | CPU | verification feature check, fusion CV curves, out-of-fold S2 on dev, Q2 significance |
| `notebooks/05_test_run.ipynb` | 3 | CPU | the single test run (read from its output files): results, registered tests, minimal pairs, error analysis |
| `notebooks/06_v2_dev.ipynb` | v2 | CPU | v2 on development data: trust layer, playback aligner, pitch and questions, dialect models, ladder dry run, S3, frozen values |
| `notebooks/07_v2_run.ipynb` | v2 | CPU | the single v2 run (read from its output files): claims, trust layer, questions, dialect matrix, scale, strata |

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
| Error analysis | `15_error_analysis.py` | P3 | CPU | `results/tables/error_analysis_<split>.json`; `--pack` / `--labels`: causes given by ear, `error_labels_<split>.json` |
| The single test run | `final_run.sh` | P3 | CPU (+ GPU verify) | test tables and significance |
| The single v2 run | `final_run_v2.sh` | P3 | CPU (+ GPU verify) | `results/v2/`, `results/v2/claims.md` |
| Demo example phrases, verified | `29_demo_examples.py` | P4 | GPU | `cache/verify/examples_<split>.jsonl`; `--score` (CPU): the phrases against the transcripts, `results/v2/examples_<split>.json` |
| What could come next (post-hoc, dev only) | `27_s3.py --explore` | P2 | CPU | `results/v2/s3_explore_eg_dev.json` |
| Showcase site | `demo/site.py` | P4 | laptop | local site on 127.0.0.1; `--export` writes a numbers-only static copy |
| Evaluation of the trained models | `evaluate.py` (Docker: `Dockerfile`, `docker/prepare_payload.py`) | P4 | CPU | test metrics, registered tests, trust layer, curves, error analysis; `docker/reference.json` holds the registered values |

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

* **Test lock.** Scripts refuse `*_test` splits unless given `--i-am-running-the-final-test`. The registered runs used
  it once each: v1 from the commit tagged `final-run` (4 Dec 2026) and v2 from `spec-v2` (9-10 Dec 2026). Anything
  computed on a test split after its run (error analysis by ear, descriptive breakdowns) is labelled post-hoc.
* **Licence.** Casablanca is CC BY-NC-ND 4.0. Audio, transcripts and anything derived from them
  stay out of git and out of public places. Perturbed audio is made in memory and never saved.
  This repo is public, so notebook outputs show counts, IDs and plots only, never transcript text.
* **Config.** Every value lives in `configs/default.yaml`; at the end of Week 1 it is copied to
  `configs/frozen.yaml` and tagged `spec-v1`. Later changes go in `CHANGES.md`.
