# RiskLens Credit Default Screener: the plan, written before any model was fitted

Written 16 December 2026, before the first fit. Nothing below was changed after
the test set was opened.

## The question

A card lender can review only a fraction of its accounts each month. A default
it fails to flag costs six times what a wasted review costs, so the decision is
not "who will default" but "who is worth reviewing at six to one".

| Outcome | Cost |
| --- | --- |
| A default the screen misses (false negative) | **6 units** |
| A review of an account that would have paid (false positive) | **1 unit** |

The sensitivity of the threshold to that ratio is checked at 3 and at 10.

## Data

The UCI "default of credit card clients" file, 30,000 accounts, 23 predictors and
a binary target, `default payment next month`, at **22.12%**. It ships with the
course and is stored at `data/credit_default.xls`.

## Decisions, fixed now

| Decision | Value |
| --- | --- |
| Target name | `default_next_month`, 1 = defaulted |
| Split | one stratified 80/20 split, `random_state=42`; the test set is not touched until the final evaluation |
| Validation set | a stratified 10% of the training part, used only for early stopping |
| Cross-validation | one `StratifiedKFold(5, shuffle=True, random_state=42)` object, shared by every model |
| Models | DummyClassifier baseline, scaled logistic regression, random forest, LightGBM |
| Imbalance | for the strongest family: none, class weights, and oversampling inside each training fold only |
| Tuning | `RandomizedSearchCV` on the training set for the other hyperparameters, tree count by early stopping on the validation set |
| Threshold | out-of-fold training probabilities, minimising 6 x FN + 1 x FP, scanned 0.01 to 0.95, repeated at FN = 3 and FN = 10 |
| Calibration | reliability diagram and Brier score; calibration is fitted inside the training data only |
| Explanations | permutation importance on the test set with a random-noise column in a separate sanity copy, plus SHAP bar, beeswarm and three waterfalls (correct high-risk, correct low-risk, false negative) |
| Fairness | selection rate, TPR and FPR by `SEX` and by an age band, with demographic parity difference, disparate impact ratio and equal opportunity difference |
| Segments | error analysis on out-of-fold training predictions, never the test set |

## The feature policy, decided before fitting

- **`SEX` is not a feature.** Lending decisions on sex are not defensible, and the dataset's own documentation calls it a demographic attribute. It is kept beside every split for the fairness check.
- **`MARRIAGE` is not a feature.** It has an undocumented code (0, 54 rows), no clear risk mechanism, and it would be a proxy for household status the business cannot act on. Documented and excluded.
- **`AGE` is a feature**, banded into four groups for reporting (under 30, 30-39, 40-49, 50+). Age is a standard credit-risk factor and excluding it would cost real discrimination; the fairness table reports what that choice does, and the report states the tension plainly rather than claiming neutrality.
- **Undocumented codes.** `EDUCATION` contains 0, which the dataset documentation does not define: 0 is treated as missing and merged into `others` (4), while 5 and 6 stay as their documented "unknown" level. `MARRIAGE` also contains 0; since the column is not a feature, it is left untouched in the data and the code only records that it was found.

## The model decision rule

1. Rank the tuned candidates by mean cross-validated PR-AUC.
2. If the leader's lead over the next candidate is no larger than the standard deviation of the
   fold-by-fold PR-AUC differences between those two, they are tied on ranking, and the decision goes
   to the second criterion.
3. **Second criterion: expected cost** on out-of-fold predictions at that model's own cost-minimising
   threshold. This is the decision the lender actually takes, and it separates two candidates that
   ranking cannot.
4. **Third criterion: fit time**, if the two are within one unit of expected cost.
5. If all three agree, the tie goes to the tree model, because the brief asks for SHAP on a tree model
   and a tree needs no scaling assumption.

The rule lives in `src/config.py::TIE_BREAK_RULE` and is applied by `src/models.py::select_by_rule`,
which raises rather than guessing when the paired spread for the two candidates is missing. The run
prints which criterion decided, and the report quotes it.

**This rule was changed after the results were seen, and this paragraph is the record of it.** The
earlier version had two criteria and a final tie-break: a tie on ranking went straight to the tree
model. That cannot separate two tree candidates, which is exactly the situation the tuned finalists
turned out to be in (LightGBM 0.5573 against random forest 0.5562, a gap of 0.0011 inside a paired
spread of 0.0050). The change was made on 29 December 2026 in response to the round-8 review, before
the run that applies it; nothing in the results was re-picked by hand, and the report says the same
thing in its Results section.

## What would make this project fail its own standard

- Using `SEX` or `MARRIAGE` as a feature, or reporting a fairness gap without the group base rates beside it.
- Choosing the threshold on the test set, or touching the test set more than once.
- Fitting a scaler, an oversampler or a calibration map outside the training rows.
- Reporting accuracy as the headline on a 22%-positive problem.
- Presenting SHAP values without the additivity check.
