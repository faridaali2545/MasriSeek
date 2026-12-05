# Spec changes after `spec-v1`

One line per change: date, who, what changed, why, which results it invalidates.
After Week 5 a change needs the whole team's agreement. The test split is never a reason.

| Date | Who | Change | Why | Invalidates |
| --- | --- | --- | --- | --- |
| 2026-12-04 | Ahmed Moatasem (team agreed) | The main error model `edit_eg` trains on EG-train only. The planned recipe (EG-train + snr10/phone copies + MGB-3 train) becomes the ablation `edit_eg_full`, next to `edit_eg_pert` and `edit_eg_mgb3`. | On EG-dev each addition lowered stage-1 MRR@10: EG-train only 0.857, + perturbations 0.842, + MGB-3 0.840, both 0.835 (S1 with the planned model vs EG-train only: -0.022, p = 0.0007). MGB-3 writes English in Latin script and teaches Latin-letter edits; the noisy copies teach errors clean Casablanca speech does not make. Decided on dev only (notebook 03, section 8). | No test result existed. Dev runs of S1 and its ablations were regenerated; S2 had not been trained yet. |
| 2026-12-04 | Ahmed Moatasem (team agreed) | Verification feature `delta_tok` → `delta_q` (`verify.feature`), and the fusion drops `best_hyp_rank` (features: s1, delta). | The config left the delta variant to be chosen on EG-dev. On the EG-dev verification cache: within-query AUC delta_tok 0.924, delta_q 0.970 (s1 0.966); best_hyp_rank AUC 0.506 (no signal). Out-of-fold S2 on EG-dev: delta_tok + 3 features 0.855, delta_q + 3 features 0.872, delta_q + s1 only 0.877 (S1 0.857). Picked as the best of 6 set-ups on dev, so the dev number is slightly optimistic. | No test result existed. 09_verify already stores all three variants; only the dev fusion and S2 runs were redone. |

# spec-v2 (draft until the `spec-v2` tag, planned Thu 10 Dec 2026)

v2 adds a trust layer, the open course promises, question detection from pitch, and a replication on
data nobody has scored. Every v1 file, model, tag and result stays as it is. The plan, with the full
claims table, is the v2 Upgrade Plan doc; the claims table is copied here word for word at the tag.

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
| 2026-12-05 | Claude (for the team) | Casablanca corpus codes use ISO country codes (dz, jo, mr, ps, ae, ye); unknown configs raise an error. | The old fallback `dialect[:2]` maps Mauritania to "ma", Morocco's code. Egypt and Morocco keep "eg" and "ma". | Nothing: only the six new dialects use the new codes. |
| 2026-12-05 | Claude (for the team) | Calibration compares maps on within-query features (log-softmax over the top 20, gap to the best, log query length) besides the raw score, and is fitted and judged on present plus absent queries (100 per development index, from `16_absent_queries.py`). B2-5b: logreg[score,lsm,gap,loglen]. S2: chosen after its absent queries are verified. | On the raw S2 score no badge threshold reached the 0.90 bound (coverage at 5% risk 0.01; MTWV 0.586 against OTWV 0.878): the pairwise fusion loss fixes the order inside a query but not the level across queries. The within-query features fix that on present queries (S2 Cllr 0.428 → 0.214) but drop the level that signals "nothing here": fitted on present queries only, B2-5b gave about 40 badges to 100 absent eg_dev queries (badge precision 0.80 instead of 0.93). Only 3-4 of 100 absent queries are near-duplicates of a phrase in their top clip, so these are real false alarms. Development data only (eg_dev, mgb3_test). | Nothing in v1; spec-v2 draft values only. |
| 2026-12-05 | Claude (for the team) | tau must also give the test claim (✓ lower bound >= 0.90 on MGB-3u) at least 80% power: with the development precision as the true value and development coverage x 600 MGB-3u queries (500 present + 100 absent) as the number of badges. New keys `badge_power_min`, `badge_power_index`. Strata intervals also need >= 5 query groups (`min_stratum_clusters`). | A tau whose development bound only just reaches 0.90 has a development precision near 0.93, and 400 test badges at 0.928 reach the bound only 56% of the time (B2-5b: power 0.54 at tau 0.640, 0.84 at 0.755). A cluster bootstrap over one programme has no spread (mgb3_test's science stratum gave the interval [-0.031, -0.031]). Development data only. | Nothing in v1; spec-v2 draft values only. |
