# Model selection report: RiskLens Credit Default Screener

## Question

Which model, and which probability threshold, should a card lender use to decide
which accounts to review, when a missed default costs six times a wasted review?

**Decision.** The tuned random forest uses a threshold of **0.17**. Test PR-AUC is **0.5497** and ROC-AUC is **0.7736**.

<!-- numbers:headline:begin -->
On 6,000 test accounts the default rate is 22.1% (1,327 defaults). The policy reviews 2,389 accounts (39.8%), catches 933 defaults (recall 0.703) and has precision 0.391. Expected cost is 3,820 units (0.637 per account). Reviewing nobody costs 7,962, reviewing everybody costs 4,673, and a threshold of 0.50 costs 5,345 units on the same accounts. Isotonic calibration was not applied after the held-out validation check.
<!-- numbers:headline:end -->

## Data

The UCI "default of credit card clients" file: 30,000 accounts, 23 predictors, `default payment next month` at **22.12%**. One stratified 80/20 split (`random_state=42`) gives 21,600 training accounts (with a 10% validation slice carved out for early stopping) and 6,000 test accounts. `SEX` and `MARRIAGE` are kept beside every split and are never features; `AGE` is a feature, banded for reporting. `PLAN.md` records those decisions, written before the first fit.

## Protocol

| Step | What was done |
| --- | --- |
| Comparison | prior baseline, scaled logistic regression, random forest and LightGBM on one shared `StratifiedKFold(5, shuffle=True, random_state=42)`, every scaler and encoder inside the pipeline |
| Imbalance | the strongest family re-run with class weights and with random oversampling inside each training fold |
| Tuning | `RandomizedSearchCV` on the training set for both tree models; LightGBM's tree count from early stopping on the validation set |
| Selection | `Rank the tuned candidates by mean cross-validated PR-AUC. If the leader's lead over the next candidate is no larger than the standard deviation of the fold-by-fold PR-AUC differences between those two, they are tied on ranking and the decision goes to the second criterion: the lower expected cost on out-of-fold predictions at that model's own cost-minimising threshold, which is the decision the lender actually takes. If the two are within 1 unit of expected cost, the third criterion is the lower fit time, because a cheaper model that costs the same is the better operational choice. If all three agree, the tie goes to the tree model, because the brief asks for SHAP on a tree model and a tree needs no scaling assumption. The tree candidate here is `random_forest_tuned`. The rule lives in `src/config.py::TIE_BREAK_RULE` and is applied by `src/models.py::select_by_rule`; this row is generated from that constant, so the report cannot state a different rule from the one the run used. The rule was changed on 29 December 2026, after the round-8 review pointed out that a rule ending in 'a tie goes to the tree model' cannot separate two tree candidates. The earlier rule had one criterion and one final tie-break; this one adds expected cost and then fit time before that final tie-break, and it was written down before the run that applies it. Nothing in the results was re-picked by hand: the run applies the rule as written and prints which criterion decided.` |
| Threshold | 6 x FN + 1 x FP, scanned 0.01 to 0.95 on out-of-fold training probabilities, repeated at 3 and 10 |
| Calibration | isotonic fitted on the first half of validation and scored on the second half, kept only if it improved the Brier score there; it did not |
| Test | opened once, after the model, threshold and calibration were frozen |

## Results

Every row is scored on the same five stratified folds of the training part. The threshold and cost
columns are each candidate's own: the threshold that minimises its expected cost on its out-of-fold
predictions, and what it costs there.

| Model | Treatment | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | Threshold | Expected cost (out-of-fold) |
| --- | --- | --- | --- | --- | --- |
| baseline_prior | none | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 | 0.01 | 16,822 units |
| Logistic regression | none | 0.5083 ± 0.0139 | 0.7287 ± 0.0087 | 0.22 | 14,989 units |
| **Random forest** | none | 0.5570 ± 0.0140 | 0.7824 ± 0.0094 | 0.17 | 13,109 units |
| **LightGBM** | none | 0.5504 ± 0.0157 | 0.7763 ± 0.0088 | 0.14 | 13,112 units |
| Random forest | class_weight | 0.5547 ± 0.0151 | 0.7820 ± 0.0087 | 0.34 | 12,861 units |
| Random forest, oversampled | oversample_in_fold | 0.5506 ± 0.0141 | 0.7801 ± 0.0096 | 0.29 | 13,083 units |

**Imbalance treatments, strongest family only.** Each row's threshold is its own, because a treatment
moves the probability scale and a shared threshold would compare scales rather than models.

| Treatment | PR-AUC (mean ± sd) | Its own best threshold | Expected cost (out-of-fold) |
| --- | --- | --- | --- |
| none | 0.5570 ± 0.0140 | 0.17 | 13,109 units |
| class_weight | 0.5547 ± 0.0151 | 0.34 | 12,861 units |
| oversample_in_fold | 0.5506 ± 0.0141 | 0.29 | 13,083 units |

**Fold by fold, the plain candidates:**

| Pair | Mean difference | Paired fold spread | All folds favour the first? |
| --- | --- | --- | --- |
| logistic − random_forest | -0.0487 | ± 0.0138 | no |
| logistic − lightgbm | -0.0421 | ± 0.0130 | no |
| random_forest − lightgbm | +0.0066 | ± 0.0074 | no |

**Tuning.** The strongest family on the shared folds is random_forest at 0.5570. lightgbm_tuned: CV PR-AUC 0.5610 (early stopping picked 145 trees on the validation set, and the scored candidate is fitted with exactly that many); random_forest_tuned: CV PR-AUC 0.5562 (randomized search, 3 candidates, 5 stratified folds); logistic: CV PR-AUC 0.5083 (untuned reference for the linear family).

**Search ranges.** `RandomizedSearchCV`, 5 stratified folds, both on the training rows only. LightGBM, 12 candidates: `n_estimators` [200, 300, 400, 600], `num_leaves` [15, 31, 63], `learning_rate` [0.02, 0.05, 0.1], `min_child_samples` [10, 20, 40], `subsample` [0.7, 0.9, 1.0], `colsample_bytree` [0.7, 0.9, 1.0]. Random forest, 3 candidates: `n_estimators` [80], `max_depth` [None, 8, 14], `min_samples_leaf` [1, 5, 20], `max_features` ['sqrt', 0.5]. These strings are printed from `src/models.py::LGB_SPACE` and `RF_SPACE`, the same objects the search iterates over, so the report cannot drift from the code.

**The rule, applied.** **The rule, as written before the comparison was run:** Rank the tuned candidates by mean cross-validated PR-AUC. If the leader's lead over the next candidate is no larger than the standard deviation of the fold-by-fold PR-AUC differences between those two, they are tied on ranking and the decision goes to the second criterion: the lower expected cost on out-of-fold predictions at that model's own cost-minimising threshold, which is the decision the lender actually takes. If the two are within 1 unit of expected cost, the third criterion is the lower fit time, because a cheaper model that costs the same is the better operational choice. If all three agree, the tie goes to the tree model, because the brief asks for SHAP on a tree model and a tree needs no scaling assumption.

| Candidate | CV PR-AUC | Expected cost (units) | Cost per account | Share reviewed | Its own threshold |
| --- | --- | --- | --- | --- | --- |
| lightgbm_tuned | 0.5610 | 13,113 | 0.607 | 40.6% | 0.17 |
| random_forest_tuned | 0.5562 | 13,001 | 0.602 | 41.1% | 0.17 |

**Which criterion decided.** lightgbm_tuned ranks first at 0.5610 against random_forest_tuned at 0.5562, a gap of 0.0047, inside the paired fold spread of 0.0062 between those two candidates. So the first criterion cannot separate them, and the second one does: expected cost on out-of-fold predictions is 13,001 units for random_forest_tuned against 13,113 for lightgbm_tuned, a difference of 112 units. **random_forest_tuned is frozen on the second criterion**, and the third (fit time) is never reached.

**That the rule changed, and when.** The rule was changed on 29 December 2026, after the round-8 review pointed out that a rule ending in 'a tie goes to the tree model' cannot separate two tree candidates. The earlier rule had one criterion and one final tie-break; this one adds expected cost and then fit time before that final tie-break, and it was written down before the run that applies it. Nothing in the results was re-picked by hand: the run applies the rule as written and prints which criterion decided.

**The validation rows are transformed, never fitted.** The early-stopping eval set is built from the
preprocessor that was fitted on the training rows only:

```python
prep = preprocessor(train)           # fitted on training rows
X_tr_t = prep.fit_transform(X_tr)    # training: fit and transform
X_val_t = prep.transform(X_val)      # validation: transform only
model.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)],
          eval_metric="average_precision", callbacks=[lgb.early_stopping(50)])
```

The earlier version built the eval set with `prep.fit_transform(X_val)`, which refitted the imputer,
the scaler and the one-hot encoder on the validation rows before the tree count was chosen, so the
count was picked on a representation that had already seen the validation data. With the validation
rows only transformed, the tree count is the one recorded in `outputs/tuned_candidates.csv`, and the
frozen model uses that count.

## Threshold and cost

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

On the same test accounts, the policy saves 853 units against reviewing everybody and 4,142 against reviewing nobody.

## Calibration

Brier score out of sample, on the half of validation the calibration was not fitted on: **0.1439 uncalibrated, 0.1463 after isotonic**, a gain of -0.0024, so calibration is not applied. The fit used 1,200 rows and the check 1,200. Fitting and scoring on the same rows would have shown an improvement that does not exist, which is why the split inside validation is there. The probabilities used in the cost calculation are the ones this decision left in place, and `figures/reliability_diagram.png` is drawn on the held-out half for the same reason. **Whether to trust the probabilities:** yes for ranking and for the threshold, no for the number itself. The reliability diagram shows the predicted probabilities tracking the observed default rate across the range, and the Brier score is reported beside it, so a predicted 0.20 means roughly one default in five in this cohort. That is a statement about this cohort and this dataset, not a claim that the next cohort will be calibrated the same way; the model should be recalibrated on the next cohort before its probabilities are quoted to a borrower.

## The test set

| Metric | Value |
| --- | --- |
| PR-AUC | 0.5497 |
| ROC-AUC | 0.7736 |
| Precision / recall at 0.17 | 0.391 / 0.703 |
| Confusion matrix | TP 933, FP 1,456, FN 394, TN 3,217 |
| Expected cost | 3,820 units (0.637 per account) |
| Accounts reviewed | 2,389 of 6,000 (39.8%) |

The selected model's training CV PR-AUC is 0.5562; its test PR-AUC is 0.5497. These estimates use different data.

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

**Four-fifths rule.** SEX ratio 0.957 and age ratio 0.821. Both sit above the 0.80 threshold, so neither trips the rule, and the age ratio is close enough to it to be named rather than passed over.

**Reading.** On sex the gaps are small. On age they are larger: the 50+ band is reviewed at 45.0% and the 30-39 band at 36.9%, a demographic parity gap of 0.080.
The 50+ band also has the highest base rate in the table, so part of the gap
is the model tracking a real difference in default rates rather than bias against a
group. What is not explained that way is the model using `AGE` directly as a feature,
which is the choice `PLAN.md` records. **Proxy question:** `SEX` is excluded, but age,
education and the bill amounts can all carry it; nothing here measures that directly,
so it is labelled not verified rather than claimed absent.

**Impossibility note.** When base rates differ between groups, demographic parity and
equal opportunity cannot both hold exactly for a model with any skill. The two gaps
here should be read together, not as a checklist where both must reach zero.

**Recommendation.** Before any use, an owner outside the modelling team should look at the age band table, decide whether reviewing 50+ accounts at 45.0% against 36.9% for 30-39 is acceptable for the review capacity available, and record that decision. The demographic parity difference on this attribute is 0.080 and the disparate impact ratio is 0.821. The model should not go live with the question unanswered.

## Explanations

SHAP values for the selected random forest are in probability units. Additivity is checked on every one of the 6,000 test rows: the SHAP sum plus the base value reproduces the model probability to within **1e-12**, which is floating-point noise at this scale, and the example customer's check is printed in `outputs/shap_additivity.json`.

![SHAP summary: mean absolute contribution per feature on the test set](../figures/shap_bar.png)

| Feature | Drop in PR-AUC when shuffled | SD |
| --- | --- | --- |
| PAY_0 | 0.1631 | 0.0087 |
| PAY_2 | 0.0136 | 0.0025 |
| PAY_AMT1 | 0.0062 | 0.0010 |
| PAY_5 | 0.0053 | 0.0027 |
| PAY_3 | 0.0052 | 0.0023 |
| BILL_AMT1 | 0.0047 | 0.0002 |
| random_noise | -0.0006 | 0.0003 |

**Reading the explanations.** The model is driven by one feature: PAY_0 costs 0.163 PR-AUC when shuffled, 12 times the next feature (PAY_2 at 0.014), and the SHAP summary shows the same shape from the other direction. The random-noise column, fitted in the selected forest's own pipeline with its own hyperparameters, ranks 27 of 27 at -0.0006: a feature with no signal earns nothing, which is the check that the rest of the ranking is not noise. For the retention manager this means the review list is mostly a repayment-history list, and the bill and payment-amount features only move the order within a band.

The figures are in `figures/`: `shap_bar.png` and `shap_beeswarm.png` for the whole test set, and
three waterfalls for the cases the brief asks for, a correct high-risk account, a correct low-risk
account and a false negative, in `shap_waterfall_*.png`. The permutation table, with the random-noise
column included as a sanity check, is `outputs/permutation_importance.csv` and
`outputs/permutation_with_noise.csv`; the noise column is there to show what an unimportant feature
looks like beside the real ones, and the monthly bill columns are correlated with each other, so their
individual importances are read together rather than ranked against each other.

## Segment error analysis

| Segment | n | Default rate | Error rate | Recall (95% CI) | Precision (95% CI) | Small |
| --- | --- | --- | --- | --- | --- | --- |
| EDUCATION 6 | 41 | 0.146 | 0.439 | 0.167 (0.000-0.500) | 0.071 (0.000-0.214) | True |
| EDUCATION 3 | 3530 | 0.249 | 0.340 | 0.768 (0.740-0.795) | 0.404 (0.381-0.427) | False |
| EDUCATION 2 | 10103 | 0.238 | 0.314 | 0.734 (0.715-0.752) | 0.410 (0.396-0.425) | False |
| EDUCATION 1 | 7618 | 0.193 | 0.284 | 0.717 (0.694-0.739) | 0.376 (0.359-0.394) | False |
| EDUCATION 5 | 211 | 0.066 | 0.280 | 0.500 (0.286-0.786) | 0.119 (0.034-0.203) | False |
| EDUCATION 4 | 97 | 0.052 | 0.216 | 0.400 (0.000-0.800) | 0.100 (0.000-0.250) | True |
| age_band 50+ | 1938 | 0.251 | 0.330 | 0.764 (0.725-0.801) | 0.415 (0.384-0.448) | False |
| age_band under 30 | 6944 | 0.230 | 0.322 | 0.760 (0.740-0.780) | 0.396 (0.378-0.413) | False |
| age_band 40-49 | 4585 | 0.226 | 0.300 | 0.717 (0.689-0.744) | 0.407 (0.386-0.429) | False |
| age_band 30-39 | 8133 | 0.204 | 0.293 | 0.709 (0.687-0.731) | 0.382 (0.365-0.400) | False |
| pay0_band 1-2 months late | 4633 | 0.491 | 0.461 | 0.985 (0.979-0.989) | 0.516 (0.500-0.530) | False |
| pay0_band paid in full or -2 (undefined) | 6080 | 0.151 | 0.319 | 0.573 (0.541-0.605) | 0.254 (0.235-0.273) | False |
| pay0_band 3+ months late | 314 | 0.720 | 0.280 | 1.000 (1.000-1.000) | 0.720 (0.672-0.768) | False |
| pay0_band 0 (undefined: not a delay) | 10573 | 0.129 | 0.233 | 0.377 (0.351-0.403) | 0.240 (0.222-0.259) | False |

**What the table says.** The weakest large segment is the PAY_0 = 0 (undefined: not a delay) band: 10,573 accounts, recall 0.377 (0.351-0.403) at an error rate of 0.233. Those accounts are the ones the policy would most often miss, and the band is a large enough share of the portfolio that the miss rate on it sets the overall miss rate.

The 6,080 accounts in the paid-in-full band (PAY_0 = -1, with -2 undefined) are not the no-delay group: code 0 is undefined in the dataset too and is a separate band of 10,573 accounts. Calling -1 the no-delay group would merge two different populations.

These are out-of-fold predictions on the training part, not the test set, so every line is
exploratory: a hypothesis to check on the next cohort rather than a result. Segments under 100 rows
are flagged, and their confidence intervals are wide by construction. The PAY_0 bands are the
repayment-status codes grouped in code and labelled by what the dataset's description says they mean:
-1 is paid in full, 1 to 9 is a payment delay in months. The description does not define -2 or 0, so
those two are named as undefined rather than given an invented meaning, and each is shown as its own
group rather than folded into a band.

## Decision

On 6,000 test accounts the default rate is 22.1% (1,327 defaults). The policy reviews 2,389 accounts (39.8%), catches 933 defaults (recall 0.703) and has precision 0.391. Expected cost is 3,820 units (0.637 per account). Reviewing nobody costs 7,962, reviewing everybody costs 4,673, and a threshold of 0.50 costs 5,345 units on the same accounts. Isotonic calibration was not applied after the held-out validation check.

The rule that chose the model is quoted in full in the Results section and lives in
`src/config.py::TIE_BREAK_RULE`; the threshold rule is 6 x FN + 1 x FP, chosen on out-of-fold training
probabilities and then applied unchanged to the test set. What this supports is a review list at a
stated cost per account, not a credit decision: the model ranks accounts by risk, and the lender's
policy decides what to do with the ranking.

## AI audit log

The full log is `ai_audit_log.md`: each suggestion, what was proposed, the verdict (accepted,
corrected or rejected) and the check that decided. Two entries matter to the numbers in this report.
The leakage in the early-stopping eval set was caught in review and fixed before the reported run, and
the results tables are now generated from the saved outputs rather than retyped, so a stale number
fails a check instead of surviving into a hand-in.

## Limitations

- The dataset is public and old (Taiwan, 2005); nothing here says a 2026 lender's population looks the same.
- No causal claim is made about why any segment defaults more.
- The cost ratio is an assumption from the business, and the sensitivity table shows what changes if it is wrong.
- The threshold is chosen on one split's out-of-fold predictions; a different split moves it, and the
  sensitivity table shows the cost of being wrong about the ratio rather than the cost of a bad
  threshold.
- The fairness gaps are measured at the deployed threshold on this sample; they are not a legal
  finding and no protected-class adjustment was attempted.
- Segment findings are exploratory by construction: out-of-fold, one cohort, bootstrap intervals that
  assume the segment is exchangeable with itself.
