# RiskLens Credit Default Screener

A cost-aware, explained and fairness-checked default-risk model with a model
selection report for a card lender.

**What it decides.** Which accounts a lender reviews this month, when a missed
default costs **6 units** of margin and a wasted review costs **1 unit**.

**Headline.** A tuned random forest, isotonic-calibrated, at a threshold of
**0.17** reaches **PR-AUC 0.521** and **ROC-AUC 0.771** on a test set opened once.
It reviews 3,279 of 6,000 accounts, catches **1,085 of 1,327 defaulters** (recall
0.818) at precision 0.331, and costs **3,646 units** against 28,668 for reviewing
nobody and 16,822 for reviewing everybody.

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

## 2. Install and run

Python 3.10 or later. `data/credit_default.xls` ships with the repository.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run_all              # all three stages, about 5 minutes
```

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

## 3. The data audit, before any model

The first thing the code prints, and what `src/data.py` records:

- shape **30,000 x 25**, 23 predictors, one ID, one target;
- target renamed to `default_next_month`, default rate **22.12%**;
- every column is `int64` in the file, so the categorical ones are coded integers;
- **undocumented codes found:** `EDUCATION` contains 0, which the dataset documentation does not define, and `MARRIAGE` contains 0. `EDUCATION` 0 is treated as missing and merged into `others` (4); 5 and 6 stay as the documented "unknown" levels. `MARRIAGE` is not a feature, so its 0 is left in the data and only recorded.

**Feature policy** (decided in `PLAN.md`, before fitting): `SEX` and `MARRIAGE` are
not features; `AGE` is, banded for reporting; `EDUCATION` enters as a
categorical column. `src/data.py` asserts the exclusions, so a later change
cannot quietly reintroduce them.

---

## 4. Protocol

| Step | What was done |
| --- | --- |
| Split | one stratified 80/20 split, `random_state=42`; a 10% validation slice of the training part for early stopping only |
| Cross-validation | one `StratifiedKFold(5, shuffle=True, random_state=42)` reused by every model |
| Imbalance | no treatment, class weights, and random oversampling inside each training fold, for the strongest family |
| Tuning | `RandomizedSearchCV` on the training set; LightGBM's tree count from early stopping on validation (157 trees) |
| Selection | the rule in `PLAN.md`: highest CV PR-AUC, a gap inside the fold spread is a tie, a tie goes to the tree model |
| Threshold | 6 x FN + 1 x FP on out-of-fold training probabilities, scanned 0.01 to 0.95, repeated at 3 and 10 |
| Calibration | isotonic on validation, kept because Brier improved (0.1367 to 0.1340) |
| Test | opened once, after everything above was frozen |

---

## 5. Results

| Model | Treatment | PR-AUC | ROC-AUC |
| --- | --- | --- | --- |
| Prior baseline | none | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 |
| Logistic regression | none | 0.5083 ± 0.0139 | 0.7287 ± 0.0087 |
| **Random forest (selected)** | none | **0.5570 ± 0.0140** | **0.7824 ± 0.0094** |
| LightGBM | none | 0.5466 ± 0.0186 | 0.7745 ± 0.0098 |
| Random forest | class weights | 0.5547 ± 0.0151 | 0.7820 ± 0.0087 |
| Random forest | in-fold oversampling | 0.5506 ± 0.0141 | 0.7801 ± 0.0096 |

The forest beats logistic on all five folds (+0.0487 ± 0.0138) and LightGBM on
four of five (+0.0104 ± 0.0088). Neither imbalance treatment helps: class weights
cost 0.0023 and oversampling 0.0064 PR-AUC, because both move probabilities and
PR-AUC only sees the ranking.

**Test set, once:** PR-AUC 0.5208, ROC-AUC 0.7714, precision 0.331, recall 0.818,
TP 1,085 / FP 2,194 / FN 242 / TN 2,479, expected cost 3,646 units.

---

## 6. The threshold

| Cost per missed default | Threshold | Share reviewed | Recall | Expected cost |
| --- | --- | --- | --- | --- |
| 3 units | 0.24 | 26.8% | 0.605 | 8,565 |
| **6 units** | **0.17** | **41.1%** | **0.734** | **13,001** |
| 10 units | 0.11 | 70.6% | 0.908 | 15,328 |

Against 28,668 units for reviewing nobody and 16,822 for reviewing everybody on
the same training accounts, the 6:1 policy saves 3,821 units against reviewing
everyone. `figures/cost_vs_threshold.png` is the curve.

---

## 7. Explanations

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
low-risk case and a false negative) are in `figures/`. Additivity is checked on
every row: the SHAP sum plus the base value reproduces `predict_proba` to
**2.22e-15** across 6,000 accounts, and the check for the false-negative example
is printed in `outputs/shap_additivity.json`.

---

## 8. Fairness

| Attribute | Gap | Value |
| --- | --- | --- |
| SEX | demographic parity difference | 0.034 |
| SEX | disparate impact ratio | 0.941 |
| SEX | equal opportunity difference | 0.023 |
| Age band | demographic parity difference | 0.107 |
| Age band | disparate impact ratio | 0.823 |
| Age band | equal opportunity difference | 0.057 |

The full per-group table is in `outputs/fairness_by_group.csv` and in the model
selection report. **Proxy discussion:** `SEX` is excluded, but age, education and
the bill amounts can carry it, and nothing in these outputs measures that. It is
labelled not verified rather than claimed absent. The age gap is partly the model
using `AGE` directly, which is a deliberate choice documented in `PLAN.md`.

---

## 9. Limitations

1. **The data is old and public** (Taiwan, 2005). A 2026 lender's population and products differ, and nothing here transfers without re-fitting.
2. **The 6:1 cost ratio is an assumption.** The sensitivity table shows the threshold moving from 0.24 to 0.11 as the ratio moves from 3 to 10.
3. **The screen misses the accounts it is most useful for.** Recall is 0.573 among accounts with no repayment delay, against 0.985 among those one to two months late (out-of-fold, intervals do not overlap).
4. **PR-AUC around 0.52 is modest.** It is well above the 0.22 base rate and far from decisive.
5. **Age is a feature and produces a real selection-rate gap** (0.107). The choice is documented, not hidden, and no mitigation was applied.
6. **Proxy risk is unmeasured.** `SEX` is excluded as a feature, but the features that remain can carry it.
7. **Two education groups are tiny** (41 and 97 accounts) and their rates are flagged, not findings.
8. **Cross-validated PR-AUC (0.556) is optimistic** against the test result (0.521), as it usually is.
