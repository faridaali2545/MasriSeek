# Spec changes after `spec-v1`

One line per change: date, who, what changed, why, which results it invalidates.
After Week 5 a change needs the whole team's agreement. The test split is never a reason.

| Date | Who | Change | Why | Invalidates |
| --- | --- | --- | --- | --- |
| 2026-12-04 | Ahmed Moatasem (team agreed) | The main error model `edit_eg` trains on EG-train only. The planned recipe (EG-train + snr10/phone copies + MGB-3 train) becomes the ablation `edit_eg_full`, next to `edit_eg_pert` and `edit_eg_mgb3`. | On EG-dev each addition lowered stage-1 MRR@10: EG-train only 0.857, + perturbations 0.842, + MGB-3 0.840, both 0.835 (S1 with the planned model vs EG-train only: -0.022, p = 0.0007). MGB-3 writes English in Latin script and teaches Latin-letter edits; the noisy copies teach errors clean Casablanca speech does not make. Decided on dev only (notebook 03, section 8). | No test result existed. Dev runs of S1 and its ablations were regenerated; S2 had not been trained yet. |
| 2026-12-04 | Ahmed Moatasem (team agreed) | Verification feature `delta_tok` → `delta_q` (`verify.feature`), and the fusion drops `best_hyp_rank` (features: s1, delta). | The config left the delta variant to be chosen on EG-dev. On the EG-dev verification cache: within-query AUC delta_tok 0.924, delta_q 0.970 (s1 0.966); best_hyp_rank AUC 0.506 (no signal). Out-of-fold S2 on EG-dev: delta_tok + 3 features 0.855, delta_q + 3 features 0.872, delta_q + s1 only 0.877 (S1 0.857). Picked as the best of 6 set-ups on dev, so the dev number is slightly optimistic. | No test result existed. 09_verify already stores all three variants; only the dev fusion and S2 runs were redone. |

# spec-v2 (frozen at the `spec-v2` tag, Wed 9 Dec 2026)

v2 adds a trust layer, the open course promises, question detection from pitch, and a replication on
data nobody has scored. Every v1 file, model, tag and result stays as it is. The plan, with the full
claims table, is the v2 Upgrade Plan doc; the claims table is copied below word for word.

What has been seen and what has not (5 Dec 2026):

* Seen: every v1 result on eg_test and mgb3_test. Any v2 number on them is post-hoc. mgb3_test is used
  as a second development set for v2 (calibration transfer), passing the test flag explicitly.
* Unseen until the tag: mgb3u_test (23 official MGB-3 dev/test programmes absent from our copy),
  ma_test, the six other Casablanca dialects' test splits, and the punctuation labels and pitch of the
  EG-test clips (a new task on clips v1 used for retrieval).
* Allowed before the tag: decoding (frozen spec-v1 settings) and query generation. Anything that scores,
  compares or plots system output against labels on an unseen set waits for the tag.
* Never used: NADI-2026 (its Egypt train split holds 778 of the 846 EG-test clips).

| Date | Who | Change | Why | Invalidates |
| --- | --- | --- | --- | --- |
| 2026-12-05 | Team | Casablanca corpus codes use ISO country codes (dz, jo, mr, ps, ae, ye); unknown configs raise an error. | The old fallback `dialect[:2]` maps Mauritania to "ma", Morocco's code. Egypt and Morocco keep "eg" and "ma". | Nothing: only the six new dialects use the new codes. |
| 2026-12-05 | Team | Calibration compares maps on within-query features (log-softmax over the top 20, gap to the best, log query length) besides the raw score, and is fitted and judged on present plus absent queries (100 per development index, from `16_absent_queries.py`). B2-5b: logreg[score,lsm,gap,loglen]. S2: chosen after its absent queries are verified. | On the raw S2 score no badge threshold reached the 0.90 bound (coverage at 5% risk 0.01; MTWV 0.586 against OTWV 0.878): the pairwise fusion loss fixes the order inside a query but not the level across queries. The within-query features fix that on present queries (S2 Cllr 0.428 → 0.214) but drop the level that signals "nothing here": fitted on present queries only, B2-5b gave about 40 badges to 100 absent eg_dev queries (badge precision 0.80 instead of 0.93). Only 3-4 of 100 absent queries are near-duplicates of a phrase in their top clip, so these are real false alarms. Development data only (eg_dev, mgb3_test). | Nothing in v1; spec-v2 draft values only. |
| 2026-12-05 | Team | tau must also give the test claim (✓ lower bound >= 0.90 on MGB-3u) at least 80% power: with the development precision as the true value and development coverage x 600 MGB-3u queries (500 present + 100 absent) as the number of badges. New keys `badge_power_min`, `badge_power_index`. Strata intervals also need >= 5 query groups (`min_stratum_clusters`). | A tau whose development bound only just reaches 0.90 has a development precision near 0.93, and 400 test badges at 0.928 reach the bound only 56% of the time (B2-5b: power 0.54 at tau 0.640, 0.84 at 0.755). A cluster bootstrap over one programme has no spread (mgb3_test's science stratum gave the interval [-0.031, -0.031]). Development data only. | Nothing in v1; spec-v2 draft values only. |
| 2026-12-05 | Team | Workstream C development choices (eg_qdev = 641 snippet-clean EG validation clips): pitch in semitones; text+pitch threshold 0.242 (max out-of-fold F1); H1/H2 statistic = final slope over the last 500 ms of speech (the window with the largest development Q-unmarked vs S delta); the detector's speaking rate uses Whisper's 1-best, not the reference; clips without an N-best get no text features (never zeros). A pitch x no-question-word interaction was tried and not kept. | The plan lists three windows and three units without fixing one; the test needs one of each, fixed before the tag. The reference must not feed a detector. The interaction gained 0.001-0.008 AUC across CV seeds, inside the seed-to-seed spread (0.713-0.728). Development data only. | Nothing in v1; spec-v2 draft values only. |
| 2026-12-05 | Team | Workstream B aligner: a character-level wav2vec2 CTC model with an Arabic letter vocabulary (jonatasgrosman/wav2vec2-large-xlsr-53-arabic) and our own CTC Viterbi (masriseek/timealign.py), instead of ctc-forced-aligner with MMS-300m and uroman. | The ctc-forced-aligner on PyPI is a different ONNX fork that needs a C++ build and downloads its model from an outside URL; Arabic letters need no romanisation. The model's greedy CER on 30 eg_dev clips is about 0.50 (it is trained on MSA), so the hand-marked spans decide whether it ships; the plan's fallback (Whisper word timestamps, then whole-clip playback) stays. | Nothing in v1. |
| 2026-12-06 | Team | Query files of the untouched sets generated and hashed (SHA-256 in `frozen_v2.yaml`, `queries.sha256`): mgb3u_test 500 + 100 absent; ma_test 300 + 100; dz, jo, mr, ps, ae, ye test 200 + 100 each. Six dialect manifests built from the transcripts only (`--metadata-only`, identical to the audio path on Egypt), split 70/30 by snippet. | Done two days before the plan's Tue 8 because no decode was needed; any later change to a query file shows as a hash mismatch. | Nothing. |
| 2026-12-06 | Team | S-4's sign-flip permutation flips the per-query differences within each query group (snippet) of each dialect; the statistic stays the mean over the six dialects of the in-dialect minus Egyptian MRR@10. The exact dialect-level test (64 sign patterns) is reported beside it. | With only six values the dialect-level test cannot give p below 2/64 = 0.031 (two-sided), so under Holm over five retrieval claims S-4 could pass only if every other claim passed first. | Nothing; S-4 not yet run. |
| 2026-12-06 | Team | The six new dialect error models use the character budget of ma_train (`--budget-from ma_train`), not EG-train's. | Egypt and Morocco reuse v1's q3_eg and q3_ma, which were trained on ma_train's budget; one budget for all eight keeps the matrix a comparison of dialects, not of data sizes. | Nothing; the models are not trained yet. |
| 2026-12-06 | Team | `09_verify.py --top-k 50` (workstream E) finds the best-matching hypothesis of candidates 21-50 the way S1 does (S1.bestrank.json covers the top 20); checked equal to the stored ranks on 400 of 400 top-20 pairs. Writes cache/verify/<split>_top50.jsonl; the default run is unchanged. | Otherwise those candidates would be spliced into hypothesis 1 whatever matched. | Nothing in v1. |
| 2026-12-08 | Team | S2 trust values set: calibrator logreg[score,lsm,gap,loglen] (pooled out-of-fold Cllr 0.266 against 0.285 for the next map), tau 0.748, tau_abs 0.111. Its 200 absent development queries were verified with the frozen edit_eg model on a local GPU instead of Kaggle (same script and settings). | S2 had no absent population until then, so its calibrator and thresholds stayed open. At tau 0.748, 293 of 650 development queries get a badge (precision 0.945, 95% lower bound 0.918, test power 0.84); 3 of 100 absent queries per index get one. Development data only (eg_dev, mgb3_test). | Nothing in v1; spec-v2 draft values only. |
| 2026-12-08 | Team | `load_hf` reads official MGB-3 (ArabicSpeech/MGB-3) one split file at a time (`data_files`); other datasets load as before. | Its train file has one transcript column and dev/test have four, so loading a split by name failed with a schema CastError before any audio was read (gpu_jobs.ipynb job A). Checked: row order matches the manifest's `hf_index` on dev (1,927 rows) and test (2,467 rows). | Nothing: mgb3u audio had not been decoded. |
| 2026-12-08 | Team | Moroccan question detector fitted on ma_qdev after job B (ma_dev decoded on a local GPU, same frozen Whisper settings): unit z, threshold 0.286, H feature st_slope_500; `prosody.unit` becomes per dialect ({eg: st, ma: z}). | 21_question.py picks the unit with the best out-of-fold text+pitch AUC per dialect, as it did for Egypt; on ma_qdev z gives 0.749 against 0.737 for semitones (Egypt: 0.728 st, 0.725 z). Development data only. | Nothing; Q-4 not yet run. |
| 2026-12-09 | Team | S3 not registered (`s3.registered: false`): out of fold on eg_dev, C1 +0.0026, C2 +0.0004 and C3 +0.0094 MRR@10 over C0 (S2, 0.8768), all under the 0.01 rule. eg_dev's top 50 were verified on Colab (job E, same script and settings). | The rule was fixed before any S3 number; S-2 drops out and Holm runs over four retrieval claims (S-1, S-3, S-4, S-5). Development data only. | Nothing; S-2 was never run. |
| 2026-12-11 | Team | The wav2vec2 aligner ships for playback from the matched second. | Scored against 100 hand-marked eg_dev spans (98 marked, one listener): hit 0.94 [0.87, 0.97] against 0.91 for the proportional guess, median start error 0.08 s against 0.28 s, start within 0.25 s for 82% against 47% (`24_align_spans.py score`, `results/v2/align_eg_dev.json`). The fallbacks of 5 Dec are not needed. | Nothing; development data, no claim (X-3). |

## Registered claims (spec-v2, 9 Dec 2026)

Copied word for word from section 10 of the v2 Upgrade Plan. S-2 is not registered (row of 9 Dec above),
so the retrieval family has m = 4.

| ID | Claim | Data | Metric | Test | Family |
| --- | --- | --- | --- | --- | --- |
| P1 | S2 beats B2-5b | MGB-3u, about 500 queries | MRR@10 | Paired randomization, 10k, two-sided, α = 0.05; bootstrap 95% CI | Primary |
| S-1 | Verification still adds (S2 over S1) | MGB-3u | MRR@10 | Paired randomization | Retrieval |
| S-2 | S3 beats S2, if registered | MGB-3u | MRR@10 | Paired randomization | Retrieval |
| S-3 | A Moroccan error model beats the Egyptian one on Moroccan | ma_test, 300 queries | S1 MRR@10 | Paired randomization | Retrieval |
| S-4 | An in-dialect error model beats the Egyptian one | Six dialect tests, 200 queries each | S1 MRR@10 | Sign-flip permutation on the mean of six differences | Retrieval |
| S-5 | S2 decides better than B2-5b | MGB-3u | ATWV, β = 40 | Paired randomization on per-query TWV | Retrieval |
| Q-1 | Pitch adds to text in question detection | EG-test | AUC difference | Snippet-clustered paired bootstrap, one-sided | Prosody |
| Q-2 | H1: unmarked questions end with a rise | EG-test | Final slope, semitones per second | Mann–Whitney U, one-sided; Cliff's δ | Prosody |
| Q-3 | H2: wh-questions end lower than unmarked ones | EG-test | Final slope | Mann–Whitney U, one-sided | Prosody |
| Q-4 | H4: rise-fall features help on Moroccan | ma_test | AUC difference | Clustered paired bootstrap, one-sided | Prosody |
| C-1 | ✓ precision of at least 0.90 | MGB-3u | Badge precision | One-sided 95% Clopper–Pearson bound | Criterion |
| C-2 | Calibration holds off-domain | MGB-3u, ma_test | Cllr, minCllr, Cllr_cal | Query-clustered bootstrap | Descriptive |
| C-3 | “Not in the archive” works | MGB-3u plus 100 absent queries | False-answer and miss rates, AURC | Clopper–Pearson, bootstrap | Descriptive |
| C-4 | The ✓ holds by ear | 150 MGB-3u results | Precision, Cohen's κ | Clopper–Pearson | Descriptive |
| D-1 | Scale curve | 1.9k to 16.7k clips | MRR@10, Recall@50, hit@20, latency p50 and p95 | 3 seeds, bootstrap | Descriptive |
| D-2 | Label uncertainty | MGB-3u | MRR@10 at 1, 2 and 3 of 4 references | Paired bootstrap | Descriptive |
| D-3 | Who it fails for | MGB-3u, ma_test | ΔMRR per stratum; CER by gender | Clustered bootstrap; Poisson GEE | Descriptive |

Holm families: P1 alone at α = 0.05, as in v1; retrieval S-1 to S-5 (m = 5, or 4 without S3); prosody Q-1 to Q-4 (m = 4). Post-hoc or exploratory, labelled as such: X-1 trust metrics on eg_test and mgb3_test, X-2 S3 on eg_test, X-3 playback offset on the dev spans, X-4 the question filter on eg_dev.

P1 succeeds if S2 − B2-5b is positive with p < 0.05. The +0.05 target from v1 is shown against the interval, not registered again.

Three rules hold from the tag on. Decoding and query generation may run before it, but anything that scores, compares or plots against labels on an untouched set waits for it. A crash or out-of-memory error is rerun from the same commit and logged; a design change after the tag makes that claim post-hoc. Every number on eg_test or mgb3_test carries the label “post-hoc”.

## Run log (spec-v2 final run, 9–10 Dec 2026)

Every step ran from the commit tagged `spec-v2`. Nothing below changes a design choice; each item is a rerun or a note on how a step ran.

- **Job F (verification of mgb3u_test, ma_test and their absent sets) ran on a local RTX 2050 (4 GB), not on Kaggle.** Colab returned HTTP 503 on both accounts through the night and Kaggle was not available. A wrapper outside the repo capped the scoring batch in `WhisperASR.score_ids` at 4 instead of 16; a smaller batch changes memory use, not the model or the scoring rule. Two CUDA out-of-memory crashes at the default batch were rerun.
- **The dialect matrix and EG-test prosody ran out of RAM** when they ran in parallel with the scale ladder on a 16 GB machine. Both were rerun one at a time; the matrix kept the runs it had already written.
- **The first scale-ladder run was stopped** because it shared the machine with Job F, which inflated its latency (p50 3.5 s against 0.9 s alone). It was rerun alone after Job F.
- **`18_detect.py` crashed on mgb3u_test** while printing ✓ to a Windows console in cp1252. The `after` steps were rerun from the start with UTF-8 output; fusion is deterministic and gave the same S2.
- **D-1 has three index sizes, not four.** The 16,700-clip size was skipped on all three seeds because only 16,677 clips were decoded; the curve covers 1,900, 4,000 and 8,000 clips.
- **Only the v1 steps (4 Dec) ran with `rapidfuzz`.** A rebuild from a fresh clone on 10 Dec found it missing from the Python install used from 5 Dec on. Without it, `masriseek/align.py` falls back to its pure-Python alignment, which breaks ties between equally short alignments differently. Edit distances are the same either way, so WER and CER totals, B2's fuzzy similarity (checked equal on 20,000 word pairs) and every search score are unaffected. Two things move. First, where EM cuts training pairs into chunks: `edit_eg`, its ablations, `q3_eg` and `q3_ma` were trained with `rapidfuzz` (EG-train gives 5,643 chunk pairs, as notebook 03 shows), and the six v2 dialect models without it (their logged iteration-0 likelihoods match the fallback). Second, the substitution/deletion/insertion split of WER: the EG-train perturbation table (notebook 03, section 9) was computed without it. `rapidfuzz` 3.14.3 is installed again. To retrain a v2 dialect model exactly, uninstall it first. Every reported number uses the models stored in the private cache.
- **C-4 was scored with one listener, not the two registered.** No second listener was available before the deadline, so the audit has no Cohen's kappa and no consensus label. The 150 MGB-3u items were answered blind by one team member on 10 Dec (`26_audit_score.py` with one answers file). `28_claims.py` gained a one-listener branch that reports that listener's ✓ precision and bound; every other claim it writes is unchanged. The 30-item eg_dev trial also has one listener. C-4 is descriptive, so no test changes, but it rests on one person's ears.
