# RiskLens Credit Default Screener

A cost-aware, explained and fairness-checked default-risk model with a model
selection report for a card lender.

**What it decides.** Which accounts a lender reviews this month, when a missed
default costs **6 units** of margin and a wasted review costs **1 unit**.

**Decision.** The tuned random forest uses a threshold of **0.17**. Test PR-AUC is **0.5497** and ROC-AUC is **0.7736**.

<!-- numbers:headline:begin -->
On 6,000 test accounts the default rate is 22.1% (1,327 defaults). The policy reviews 2,389 accounts (39.8%), catches 933 defaults (recall 0.703) and has precision 0.391. Expected cost is 3,820 units (0.637 per account). Reviewing nobody costs 7,962, reviewing everybody costs 4,673, and a threshold of 0.50 costs 5,345 units on the same accounts. Isotonic calibration was not applied after the held-out validation check.
<!-- numbers:headline:end -->

---

## 1. What is in this repository

| File | What it is |
| --- | --- |
| `PLAN.md` | the plan, written before the first fit: costs, split, threshold rule, model decision rule, the feature policy for `SEX`, `MARRIAGE` and `AGE` |
| `model_selection_report.md` | comparison, noise analysis, tuning, threshold, calibration, the one-time test result, fairness |
| `error_analysis_notes.md` | segment errors on out-of-fold predictions with bootstrap intervals |
| `ai_audit_log.md` | nine assistant suggestions, what was accepted, corrected or rejected, and the check that decided |
| `src/data.py` | data audit, documented code handling, the one split |
| `src/models.py` | candidates, imbalance treatments, paired fold comparison, tuning, early stopping |
| `src/evaluate.py` | cost threshold, calibration, fairness, segment errors, permutation importance, test metrics |
| `src/run_all.py` | the pipeline, in three stages: `compare`, `tune`, `evaluation` |
| `outputs/` | every number quoted here |
| `figures/` | cost curve, reliability diagram, SHAP bar, beeswarm and three waterfalls |

---

## 2. Where the data comes from and where the fitting happens

The dataset is the UCI *Default of Credit Card Clients* set (Taiwan, 2005), downloaded from
`https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients` on 21 December 2026 and
placed in `data/`; `data/credit_default.xls` is committed, so a fresh clone can run the pipeline
without downloading anything. Everything was built and run on Linux (Ubuntu 24.04)
with Python 3.11 on CPU. The brief's own copy of the data is `c3-t10-course-datasets.zip`.

| Model | Fitted in |
| --- | --- |
| Prior baseline | `src/models.py::candidates` (the `DummyClassifier` arm) |
| Imputer, scaler, one-hot encoder | `src/models.py::preprocessor`, a pipeline step, so it is fitted on the training rows of each fold and only transformed elsewhere |
| Logistic regression | `src/models.py::candidates`, the scaler is a step inside the same pipeline |
| Random forest | `src/models.py::candidates` builds it, `src/models.py::tune_random_forest` searches it |
| LightGBM | `src/models.py::fit_with_early_stopping`, early stopping on the validation rows, which are transformed by the training fit and never refitted |
| In-fold oversampling | `src/models.py::oversampled_candidates`, `RandomOverSampler` inside the imblearn pipeline, so each training fold is sampled after the split |
| Isotonic calibration | `src/evaluate.py::calibration_decision`, fitted on the first half of validation and scored on the second |
| Threshold | `src/evaluate.py::best_threshold`, scanned on out-of-fold training probabilities |

The one command in section 3 runs all of it in order.

## 3. Install and run

Python 3.10 or later. `data/credit_default.xls` ships with the repository.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run_all              # all three stages, about 5 minutes
python -m src.report_numbers --check
```

To rebuild only the Markdown and PDF reports from the existing outputs, run
`python -m src.report_numbers`. The check compares the generated files with
the checked-in versions, including the README headline and test tables.

The stages can be run separately, which is how they were built and is useful on a
small machine:

```bash
python -m src.run_all compare      # candidate comparison and imbalance treatments, ~90 s
python -m src.run_all tune         # randomized searches and early stopping, ~100 s
python -m src.run_all evaluation   # threshold, test set, fairness, SHAP, review list, ~105 s
```

Runtime on this machine (8 vCPU container): about 5 minutes in total, most of it
the random forest cross-validation. No platform-specific setup is needed; all
paths are built with `pathlib` from `src/config.py`.

---

## 4. The data audit, before any model

The first thing the code prints, and what `src/data.py` records:

- shape **30,000 x 25**, 23 predictors, one ID, one target;
- target renamed to `default_next_month`, default rate **22.12%**;
- split **21,600 / 2,400 / 6,000** (train / validation / test), stratified on the target;
- every column is `int64` in the file, so the categorical ones are coded integers;
- **undocumented codes found:** `EDUCATION` contains 0, which the dataset documentation does not define, and `MARRIAGE` contains 0. `EDUCATION` 0 is treated as missing and merged into `others` (4). The description defines only 1
  (graduate school), 2 (university), 3 (high school) and 4 (others), so 5 and 6 are **not documented
  levels**: they are kept as their own unknown category and are never read as more education than 4. `MARRIAGE` is not a feature, so its 0 is left in the data and only recorded. The repayment-status
  columns document -1 (paid in full) and 1-9 (months of delay); -2 and 0 are not defined by the
  description and are audited as undefined codes rather than given a meaning. In the segment table
  code 0 is its own band of 10,573 accounts, which is where the model's misses concentrate.

**Feature policy** (decided in `PLAN.md`, before fitting): `SEX` and `MARRIAGE` are
not features; `AGE` is, banded for reporting; `EDUCATION` enters as a
categorical column. `src/data.py` asserts the exclusions, so a later change
cannot quietly reintroduce them.

---

## 5. Protocol

| Step | What was done |
| --- | --- |
| Split | one stratified 80/20 split, `random_state=42`; a 10% validation slice of the training part for early stopping only |
| Cross-validation | one `StratifiedKFold(5, shuffle=True, random_state=42)` reused by every model |
| Imbalance | no treatment, class weights, and random oversampling inside each training fold, for the strongest family |
| Tuning | `RandomizedSearchCV` on the training set; LightGBM's tree count from early stopping on validation (145 trees, with the validation rows only transformed by the training-fitted preprocessor) |
| Selection | the three-criterion rule in `PLAN.md`: highest CV PR-AUC; if the gap is inside the paired fold spread, lower expected cost on out-of-fold predictions; if that ties, lower fit time |
| Threshold | 6 x FN + 1 x FP on out-of-fold training probabilities, scanned 0.01 to 0.95, repeated at 3 and 10 |
| Calibration | isotonic fitted on the first half of validation, scored on the second half: Brier 0.1439 uncalibrated against 0.1463 isotonic, so it was **not** used |
| Test | opened once, after everything above was frozen |

**Why this model, and which criterion decided.** The tuned finalists are **lightgbm_tuned** at CV PR-AUC 0.5610 and **random_forest_tuned** at 0.5562: a gap of 0.0047, inside the paired fold spread of 0.0062 between those two, so ranking cannot separate them. The second criterion does - expected cost on out-of-fold predictions is 13,001 units for random_forest_tuned against 13,113 for lightgbm_tuned, a difference of 112 units - so **random_forest_tuned is frozen on the second criterion** and the third (fit time) is never reached. The rule was changed on 29 December 2026, after the round-8 review pointed out that a rule ending in 'a tie goes to the tree model' cannot separate two tree candidates. The earlier rule had one criterion and one final tie-break; this one adds expected cost and then fit time before that final tie-break, and it was written down before the run that applies it. Nothing in the results was re-picked by hand: the run applies the rule as written and prints which criterion decided.

---

## 6. Results

| Model | Treatment | PR-AUC | ROC-AUC |
| --- | --- | --- | --- |
| Prior baseline | none | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 |
| Logistic regression | none | 0.5083 ± 0.0139 | 0.7287 ± 0.0087 |
| **Random forest (selected)** | none | **0.5570 ± 0.0140** | **0.7824 ± 0.0094** |
| LightGBM | none | 0.5504 ± 0.0157 | 0.7763 ± 0.0088 |
| Random forest | class weights | 0.5547 ± 0.0151 | 0.7820 ± 0.0087 |
| Random forest | in-fold oversampling | 0.5506 ± 0.0141 | 0.7801 ± 0.0096 |

The forest beats logistic on all five folds (+0.0487 ± 0.0138) and LightGBM on
four of five (+0.0066 ± 0.0074), a difference the paired spread cannot separate
from noise. Neither imbalance treatment helps **on ranking**: class weights cost
0.0023 and oversampling 0.0064 PR-AUC, because both move probabilities and PR-AUC
only sees the ranking. **Both of them lower expected cost**, which is the number
the lender actually pays: 12,861 units with class weights and 13,083 with in-fold
oversampling, against 13,109 for the plain forest. The conclusion this report
draws is therefore not that the treatments fail but that they trade ranking for
cost, and since the decision is a threshold on cost, the weighted forest is the
better operating model once its own threshold (0.34) is retuned on out-of-fold
probabilities. It is reported as a treatment result, not adopted, because the
selection rule was written for the untuned comparison and changing the selected
model after seeing these numbers is exactly what the rule forbids.

**Test results:** PR-AUC 0.5497, ROC-AUC 0.7736, precision 0.391, recall 0.703. TP 933 / FP 1,456 / FN 394 / TN 3,217. Expected cost: 3,820 units.

---

## 7. The threshold

| Cost per missed default | Threshold | Share reviewed | Recall | Expected cost |
| --- | --- | --- | --- | --- |
<!-- numbers:sensitivity:begin -->
| Cost per missed default | Cost per review | Best threshold | Share reviewed | Recall | Expected cost (out-of-fold training) |
| --- | --- | --- | --- | --- | --- |
| 3 units | 1 unit | 0.24 | 26.8% | 60.5% | 8,565 units |
| 6 units | 1 unit | 0.17 | 41.1% | 73.4% | 13,001 units |
| 10 units | 1 unit | 0.11 | 70.6% | 90.8% | 15,328 units |

These costs are out-of-fold training costs, which is where the threshold is chosen. The test-set policy cost above is a different measurement and is not comparable with them.
<!-- numbers:sensitivity:end -->

On the same test accounts, the policy saves 853 units against reviewing everybody and 4,142 against reviewing nobody. `figures/cost_vs_threshold.png`
is the curve.

---

## 8. Explanations

Permutation importance on the test set (PR-AUC), top six:

| Feature | Importance |
| --- | --- |
| PAY_0 | 0.1762 |
| PAY_2 | 0.0162 |
| PAY_5 | 0.0075 |
| BILL_AMT1 | 0.0066 |
| PAY_AMT1 | 0.0060 |
| LIMIT_BAL | 0.0048 |

`PAY_0` dominates, which matches the segment table: repayment status is where the
signal is. The bill amounts are strongly correlated with each other
(`BILL_AMT1` to `BILL_AMT6`), so their individual importances are shared out and
should not be read as "the bills do not matter"; the sum of their importances is
what matters.

**Noise sanity check.** A separate copy of the model was refitted with a
`random_noise` column included, and permuting that column moves PR-AUC by
**−0.0006**, effectively zero, against 0.176 for `PAY_0`.

**SHAP.** Bar, beeswarm and three waterfalls (a correct high-risk case, a correct
low-risk case and a false negative) are in `figures/`. SHAP values for the selected random forest are in probability units. Additivity is checked on every one of the 6,000 test rows: the SHAP sum plus the base value reproduces the model probability to within **1e-12**, which is floating-point noise at this scale, and the example customer's check is printed in `outputs/shap_additivity.json`.

---

## 9. Fairness

<!-- numbers:fairness:begin -->
| Attribute | Demographic parity difference | Disparate impact ratio | Equal opportunity difference |
| --- | --- | --- | --- |
| SEX | 0.018 | 0.957 | 0.005 |
| age_band | 0.080 | 0.821 | 0.037 |
<!-- numbers:fairness:end -->

The full per-group table is in `outputs/fairness_by_group.csv` and in the model
selection report. **Proxy discussion:** `SEX` is excluded, but age, education and
the bill amounts can carry it, and nothing in these outputs measures that. It is
labelled not verified rather than claimed absent. The age gap is partly the model
using `AGE` directly, which is a deliberate choice documented in `PLAN.md`.

---

## 10. Segment analysis

`outputs/segment_errors.csv` reports n, default rate, error rate, recall and precision with
bootstrap 95% intervals for education, age band and repayment band, on the out-of-fold training
predictions at the chosen threshold. Segments under 100 rows are flagged rather than interpreted.

| Segment | n | Default rate | Recall (95% CI) | Precision (95% CI) |
| --- | --- | --- | --- | --- |
| education 3 | 3,530 | 0.249 | 0.768 (0.740-0.795) | 0.404 (0.381-0.427) |
| education 2 | 10,103 | 0.238 | 0.734 (0.715-0.752) | 0.410 (0.396-0.425) |
| education 1 | 7,618 | 0.193 | 0.717 (0.694-0.739) | 0.376 (0.359-0.394) |
| education 5 | 211 | 0.066 | 0.500 (0.286-0.786) | 0.119 (0.034-0.203) |
| age 50+ | 1,938 | 0.251 | 0.764 (0.725-0.801) | 0.415 (0.384-0.448) |
| age under 30 | 6,944 | 0.230 | 0.760 (0.740-0.780) | 0.396 (0.378-0.413) |

Recall is stable across the large education and age segments, so the policy is not quietly
abandoning one of them. The small education-5 group (211 rows, 6.6% default rate) is where recall
and precision fall, and its interval is wide enough that it should be read as "we do not know",
not as a finding.

---

## 11. Explanations, in plain English

`PAY_0` is the repayment status last month, and it carries most of the signal: moving it by one
step is worth more than everything else in the model put together. A reviewer reading the SHAP
waterfalls sees the same thing in the order the contributions appear. The bill amounts matter
together rather than individually, because they move with each other. SHAP values are in
**probability units** - percentage points of default probability, the same units the model outputs -
and additivity is checked against
that margin.

---

## 12. AI audit log

`ai_audit_log.md` records every place AI assistance was used in building this project, what it
produced, and what was checked by hand before it was kept. It is the record the brief asks for,
and it is written to be read by someone who wants to know which decisions were mine.

---

## 13. What this tool is not

This is a **screening tool for a human review queue, not a lending decision**. It ranks accounts
by the probability of default and recommends who a human should look at first. It does not
approve, decline, price or limit any credit, it is not a score used to decide an application, and
no account should be refused on its output. The fairness tables describe how the ranking behaves
across groups; they are not a fair-lending compliance assessment, and the data is a 2005 public
sample that no live decision should rest on.

---

## 14. Limitations

1. **The data is old and public** (Taiwan, 2005). A 2026 lender's population and products differ, and nothing here transfers without re-fitting.
2. **The 6:1 cost ratio is an assumption.** The sensitivity table shows the threshold moving from 0.24 to 0.11 as the ratio moves from 3 to 10.
3. **The screen misses the accounts it is most useful for.** Recall is 0.573 among accounts with no repayment delay, against 0.985 among those one to two months late (out-of-fold, intervals do not overlap).
4. **Test PR-AUC is 0.5497**. It is well above the 0.22 base rate and far from decisive.
5. **Age is a feature and produces a real selection-rate gap** (0.080 in the generated table). The choice is documented, not hidden, and no mitigation was applied.
6. **Proxy risk is unmeasured.** `SEX` is excluded as a feature, but the features that remain can carry it.
7. **Two education groups are tiny** (41 and 97 accounts) and their rates are flagged, not findings.
8. The selected model's CV PR-AUC is 0.5562 and its test PR-AUC is 0.5497. Tuning can make CV estimates optimistic.
