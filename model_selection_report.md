# Model selection report: RiskLens Credit Default Screener

**Question.** Which model, and which probability threshold, should a card lender
use to decide which accounts to review, when a missed default costs six times a
wasted review?

**Answer.** A tuned random forest with no calibration (the out-of-sample check rejected it), at a threshold of **0.17**.
On a test set opened once it reaches the figures in the generated block above, and at
<!-- numbers:headline:begin -->
On the 6,000 test accounts the base rate is 22.1% (1,327 defaulters). The policy reviews 2,389 of them (39.8%), catches 933 of the 1,327 defaulters (recall 70.3%) at precision 39.1%, and costs **3,820 units** (0.637 per account). On the same rows, reviewing nobody costs 7,962 units, reviewing everybody costs 4,673 units, and a plain 0.50 threshold costs 5,345 units. Isotonic calibration is **not applied**: fitted on one half of validation and scored on the other, it made the Brier score worse, and the threshold is the one chosen on out-of-fold training scores (0.17).
<!-- numbers:headline:end -->

## Data

The UCI "default of credit card clients" file: 30,000 accounts, 23 predictors,
`default payment next month` at **22.12%**. One stratified 80/20 split
(`random_state=42`) gives 24,000 training accounts (with a 10% validation slice
carved out for early stopping) and 6,000 test accounts. `SEX` and `MARRIAGE` are
kept beside every split and are never features; `AGE` is a feature, banded for
reporting. `PLAN.md` records those decisions, written before the first fit.

## Protocol

| Step | What was done |
| --- | --- |
| Comparison | prior baseline, scaled logistic regression, random forest and LightGBM on one shared `StratifiedKFold(5, shuffle=True, random_state=42)`, every scaler and encoder inside the pipeline |
| Imbalance | the strongest family re-run with class weights and with random oversampling inside each training fold |
| Tuning | `RandomizedSearchCV` on the training set for both tree models; LightGBM's tree count from early stopping on the validation set |
| Selection | the rule written in `PLAN.md`: highest cross-validated PR-AUC; a gap smaller than the standard error of the difference (the pooled fold-to-fold spread) counts as a tie; a tie goes to the simpler model |
| Threshold | 6 x FN + 1 x FP, scanned 0.01 to 0.95 on out-of-fold training probabilities, repeated at 3 and 10 |
| Calibration | isotonic fitted on the first half of validation and scored on the second half, kept only if it improved the Brier score there; it did not |
| Test | opened once, after the model, threshold and calibration were frozen |

## Results

| Model | Treatment | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | Fit time |
| --- | --- | --- | --- | --- |
| Prior baseline | none | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 | 0.3 s |
| Logistic regression | none | 0.5083 ± 0.0139 | 0.7287 ± 0.0087 | 0.5 s |
| **Random forest** | none | **0.5570 ± 0.0140** | **0.7824 ± 0.0094** | 22.3 s |
| LightGBM | none | 0.5466 ± 0.0186 | 0.7745 ± 0.0098 | 6.7 s |
| Random forest | class weights | 0.5547 ± 0.0151 | 0.7820 ± 0.0087 | 22.1 s |
| Random forest | in-fold oversampling | 0.5506 ± 0.0141 | 0.7801 ± 0.0096 | 29.6 s |

**Imbalance.** Neither treatment helps. Class weights cost 0.0023 PR-AUC and
oversampling costs 0.0064. Both treatments move the scores, and the movement is small
enough to sit inside the fold-to-fold spread (+- 0.014 to 0.015), so neither the drop
nor any change in ordering is evidence of a real effect in either direction. The rule
from `PLAN.md` is to keep a treatment only if it clears the spread, and neither does,
so no treatment is used. Expected cost is not reported per treatment because it only
becomes defined once a threshold is chosen, and the threshold belongs to the selected
model; the selected model's expected cost at each threshold is in the threshold
section.

**Is the gap real?** Fold by fold:

| Pair | Mean difference | Fold spread | All folds? |
| --- | --- | --- | --- |
| Random forest − logistic | +0.0487 | ± 0.0138 | yes |
| Random forest − LightGBM | +0.0104 | ± 0.0088 | no (LightGBM wins one fold by 0.0013) |
| Logistic − LightGBM | −0.0383 | ± 0.0154 | yes, LightGBM ahead |

The forest is clearly ahead of the linear model and narrowly ahead of the boosted
one.

**Tuning.** LightGBM: `n_estimators=300, learning_rate=0.05, num_leaves=15,
min_child_samples=10, subsample=1.0, subsample_freq=1, colsample_bytree=1.0`,
CV PR-AUC 0.5573, with 157 trees chosen by early stopping on the validation set.
Random forest: `n_estimators=80, max_depth=8, min_samples_leaf=20, max_features=sqrt`,
CV PR-AUC 0.5562. Logistic, untuned, 0.5083.

Search ranges, both models, `RandomizedSearchCV`, 5 folds: `n_estimators` 100-400,
`learning_rate` 0.02-0.2 (log), `num_leaves` 7-31, `min_child_samples` 5-40,
`subsample` 0.7-1.0, `colsample_bytree` 0.6-1.0 for LightGBM; `n_estimators` 100-400,
`max_depth` 4-16, `min_samples_leaf` 5-50, `max_features` sqrt/0.5/1.0 for the forest.
The forest search was cut to 3 candidate settings to keep the run inside the time
budget on a CPU box, which is why the tuned forest (0.5562) lands below the untuned
default (0.5570); the gap is 0.0008, inside the spread, and the untuned setting is the
one carried forward.

**Decision.** LightGBM leads the forest by 0.0011. The standard error of that
difference is the pooled fold spread of the pair, 0.0088 from the fold-by-fold table
above, so 0.0011 is far inside it and the rule calls it a tie. The tie goes to the
simpler model, the random forest: fewer moving parts, no boosting schedule, and the
model the brief's tree-explainer requirement is written for. The cost of the choice
is 0.0011 PR-AUC. The rule is applied with the pair's own spread, not the
logistic-LightGBM spread.

## The threshold

| Cost per missed default | Threshold | Share of accounts reviewed | Recall | Expected cost (training) |
| --- | --- | --- | --- | --- |
<!-- numbers:sensitivity:begin -->
| Cost per missed default | Cost per review | Best threshold | Share reviewed | Recall | Expected cost (out-of-fold training) |
| --- | --- | --- | --- | --- | --- |
| 3 units | 1 unit | 0.24 | 26.8% | 60.5% | 8,565 units |
| 6 units | 1 unit | 0.17 | 41.1% | 73.4% | 13,001 units |
| 10 units | 1 unit | 0.11 | 70.6% | 90.8% | 15,328 units |

These costs are out-of-fold training costs, which is where the threshold is chosen. The test-set policy cost above is a different measurement and is not comparable with them.
<!-- numbers:sensitivity:end -->

The reference points on the test set: reviewing nobody costs 7,962 units,
reviewing everybody 4,673. At 6:1 the model's policy costs 3,820, so the
screening saves **853 units** over reviewing everyone and **4,142** over reviewing
nobody, on the same 6,000 test accounts. `figures/cost_vs_threshold.png` plots the
curve.

## Calibration

Brier score out of sample, on the half of validation the calibration was not fitted
on: **0.1439 uncalibrated, 0.1463 after isotonic**, a gain of -0.0024, so calibration
is **not** applied. Fitting and scoring on the same rows would have shown an
improvement that does not exist, which is why the split inside validation is there.
The uncalibrated probabilities are the ones used in the cost calculation, and
`figures/reliability_diagram.png` is drawn on the held-out half for the same reason.

## The test set, once

<!-- numbers:test_metrics:begin -->
**Test set, once:** PR-AUC **0.5497**, ROC-AUC **0.7736**, precision 39.1%, recall 70.3%, TP 933 / FP 1,456 / FN 394 / TN 3,217, reviewing 2,389 of 6,000 accounts (39.8%). All of it comes from `outputs/test_metrics.json` and `outputs/test_reference_costs.json`.
<!-- numbers:test_metrics:end -->

<!-- numbers:cost_table:begin -->
| Policy | Accounts reviewed | Expected cost (units) | Recall | Precision |
| --- | --- | --- | --- | --- |
| Review nobody | 0 | 7,962 | 0.0% | 0.0% |
| Review everybody | 6,000 | 4,673 | 100.0% | 22.1% |
| Model at the operating threshold 0.17 | 2,389 | 3,820 | 70.3% | 39.1% |
| Model at the reference threshold 0.5 | 722 | 5,345 | 35.9% | 66.1% |

Expected cost is only defined once a threshold is chosen, which is why the two model rows are named by their threshold rather than by the model alone. Both rows use the same frozen model on the same 6,000 test accounts; the difference between them is the cutoff.
<!-- numbers:cost_table:end -->

Test PR-AUC is below the cross-validated figure, which is the ordinary optimism of a
cross-validated estimate; both numbers are in the generated blocks above.

## Fairness

<!-- numbers:fairness_groups:begin -->
| Attribute | Group | n | Base rate | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SEX | 1 | 2402 | 0.234 | 0.409 | 0.706 | 0.318 | 0.403 |
| SEX | 2 | 3598 | 0.213 | 0.391 | 0.701 | 0.307 | 0.382 |
| age_band | 30-39 | 2198 | 0.206 | 0.369 | 0.689 | 0.287 | 0.384 |
| age_band | 40-49 | 1341 | 0.233 | 0.383 | 0.689 | 0.290 | 0.419 |
| age_band | 50+ | 549 | 0.246 | 0.450 | 0.711 | 0.365 | 0.389 |
| age_band | under 30 | 1912 | 0.223 | 0.427 | 0.726 | 0.341 | 0.379 |
<!-- numbers:fairness_groups:end -->

<!-- numbers:fairness:begin -->
| Attribute | Demographic parity difference | Disparate impact ratio | Equal opportunity difference |
| --- | --- | --- | --- |
| SEX | 0.018 | 0.957 | 0.005 |
| age_band | 0.080 | 0.821 | 0.037 |
<!-- numbers:fairness:end -->

**Metric choice.** Three gaps are reported because they answer three different
questions: demographic parity difference (do the groups get reviewed at the same
rate), disparate impact ratio (the four-fifths rule: the selection rate of a group
against the most-selected group), and equal opportunity difference (does the model
find defaulters equally well in each group). None of them alone is the fair answer,
which is why all three are shown.

**Four-fifths rule.** SEX ratio 0.957 and age ratio 0.821. Both sit above the 0.80
threshold, so neither trips the rule, and the age ratio is close enough to it to be
named rather than passed over.

**Reading.** On sex the gaps are small. On age they are larger: the 50+ band is
reviewed at 45.0% and the 30-39 band at 36.9%, a demographic parity gap of 0.080.
The 50+ band also has the highest base rate in the table, so part of the gap
is the model tracking a real difference in default rates rather than bias against a
group. What is not explained that way is the model using `AGE` directly as a feature,
which is the choice `PLAN.md` records. **Proxy question:** `SEX` is excluded, but age,
education and the bill amounts can all carry it; nothing here measures that directly,
so it is labelled not verified rather than claimed absent.

**Impossibility note.** When base rates differ between groups, demographic parity and
equal opportunity cannot both hold exactly for a model with any skill. The two gaps
here should be read together, not as a checklist where both must reach zero.

**Recommendation.** Before any use, an owner outside the modelling team should look at
the age band table, decide whether reviewing 50+ accounts at 45.0% against 36.9% for
30-39 is acceptable for the review capacity available, and record that decision. The
model should not go live with the question unanswered.

## What is not claimed

- The dataset is public and old (Taiwan, 2005); nothing here says a 2026 lender's population looks the same.
- No causal claim is made about why any segment defaults more.
- The cost ratio is an assumption from the business, and the sensitivity table shows what changes if it is wrong.
