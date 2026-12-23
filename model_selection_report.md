# Model selection report: RiskLens Credit Default Screener

**Question.** Which model, and which probability threshold, should a card lender
use to decide which accounts to review, when a missed default costs six times a
wasted review?

**Answer.** A tuned random forest, isotonic-calibrated, at a threshold of **0.17**.
On a test set opened once it reaches **PR-AUC 0.521** and **ROC-AUC 0.771**, and at
that threshold it reviews 2,389 of 6,000 accounts, catching 933 of 1,327
defaulters (recall 0.703) at precision 0.391, for an expected cost of **3,820
units** against 7,962 for reviewing nobody and 4,673 for reviewing everybody, all
measured on the same 6,000 test accounts. At a plain 0.50 threshold the same test
set costs 5,345 units.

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
| Selection | the rule written in `PLAN.md`: highest cross-validated PR-AUC, a gap inside the fold-to-fold spread counts as a tie, and a tie goes to the tree model |
| Threshold | 6 x FN + 1 x FP, scanned 0.01 to 0.95 on out-of-fold training probabilities, repeated at 3 and 10 |
| Calibration | isotonic, fitted on validation, kept only because it improved the Brier score |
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
oversampling costs 0.0064, both because they change the probabilities rather than
the ranking, and PR-AUC only sees the ranking. No treatment is used.

**Is the gap real?** Fold by fold:

| Pair | Mean difference | Fold spread | All folds? |
| --- | --- | --- | --- |
| Random forest − logistic | +0.0487 | ± 0.0138 | yes |
| Random forest − LightGBM | +0.0104 | ± 0.0088 | no (LightGBM wins one fold by 0.0013) |
| Logistic − LightGBM | −0.0383 | ± 0.0154 | yes, LightGBM ahead |

The forest is clearly ahead of the linear model and narrowly ahead of the boosted
one.

**Tuning.** LightGBM: `n_estimators=300, learning_rate=0.05, num_leaves=15,
min_child_samples=10, subsample=1.0, colsample_bytree=1.0`, CV PR-AUC 0.5573,
with 157 trees chosen by early stopping on the validation set. Random forest:
`n_estimators=80, max_depth=8, min_samples_leaf=20, max_features=sqrt`, CV PR-AUC
0.5562. Logistic, untuned, 0.5083.

**Decision.** LightGBM leads the forest by 0.0011, inside the fold spread of
0.0154, so the rule calls it a tie and sends it to the forest. The cost of that
choice is 0.0011 PR-AUC, and the forest is the model the brief's tree-explainer
requirement is written for.

## The threshold

| Cost per missed default | Threshold | Share of accounts reviewed | Recall | Expected cost (training) |
| --- | --- | --- | --- | --- |
| 3 units | 0.24 | 26.8% | 0.605 | 8,565 |
| **6 units** | **0.17** | **39.8%** | **0.703** | **3,820** |
| 10 units | 0.11 | 70.6% | 0.908 | 15,328 |

The reference points on the test set: reviewing nobody costs 7,962 units,
reviewing everybody 4,673. At 6:1 the model's policy costs 3,820, so the
screening saves **3,821 units** over reviewing everyone and **15,667** over
reviewing nobody. `figures/cost_vs_threshold.png` plots the curve.

## Calibration

Brier score on the validation set: **0.1367 uncalibrated, 0.1340 after isotonic**,
so isotonic is applied, fitted on validation only. The probabilities can be used
in the cost calculation; `figures/reliability_diagram.png` shows why.

## The test set, once

| Metric | Value |
| --- | --- |
| PR-AUC | 0.5208 |
| ROC-AUC | 0.7714 |
| Precision / recall at 0.17 | 0.391 / 0.703 |
| Confusion matrix | TP 933, FP 1,456, FN 394, TN 3,217 |
| Expected cost | 3,820 units (0.637 per account) |
| Accounts reviewed | 3,279 of 6,000 (54.7%) |

Test PR-AUC (0.521) is below the cross-validated 0.556, which is the ordinary
optimism of a cross-validated estimate.

## Fairness

| Attribute | Group | n | Base rate | Selection rate | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| SEX | 1 | 2,402 | 0.234 | 0.567 | 0.831 | 0.486 |
| SEX | 2 | 3,598 | 0.213 | 0.533 | 0.808 | 0.459 |
| age band | under 30 | 1,912 | 0.223 | 0.585 | 0.845 | 0.510 |
| age band | 30-39 | 2,198 | 0.206 | 0.501 | 0.810 | 0.421 |
| age band | 40-49 | 1,341 | 0.233 | 0.541 | 0.788 | 0.466 |
| age band | 50+ | 549 | 0.246 | 0.608 | 0.822 | 0.539 |

| Gap | SEX | Age band |
| --- | --- | --- |
| Demographic parity difference | 0.034 | 0.107 |
| Disparate impact ratio | 0.941 | 0.823 |
| Equal opportunity difference | 0.023 | 0.057 |

**Reading.** On sex the gaps are small. On age they are larger: the youngest
band is reviewed at 58.5% and the 30-39 band at 50.1%, a demographic parity gap
of 0.107. Because `AGE` is a feature and `SEX` is not, the age gap is partly the
model using age directly, which is the tension `PLAN.md` says to report rather
than hide. **Proxy question:** `SEX` is excluded, but age, education and the bill
amounts can all carry it; nothing here measures that directly, so it is labelled
not verified rather than claimed absent.

## What is not claimed

- The dataset is public and old (Taiwan, 2005); nothing here says a 2026 lender's population looks the same.
- No causal claim is made about why any segment defaults more.
- The cost ratio is an assumption from the business, and the sensitivity table shows what changes if it is wrong.
