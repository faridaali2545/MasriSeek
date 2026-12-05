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
