# Model selection report: RiskLens Credit Default Screener

## Question

Which model, and which probability threshold, should a card lender use to decide
which accounts to review, when a missed default costs six times a wasted review?

${headline}

<!-- numbers:headline:begin -->
${policy}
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

Every row is scored on the same five stratified folds of the training part. The threshold and cost
columns are each candidate's own: the threshold that minimises its expected cost on its out-of-fold
predictions, and what it costs there.

${results_table}

**Imbalance treatments, strongest family only.** Each row's threshold is its own, because a treatment
moves the probability scale and a shared threshold would compare scales rather than models.

${treatment_table}

**Fold by fold, the plain candidates:**

${paired_table}

**Tuning.** ${tuning_paragraph}

**Search ranges.** ${search_ranges}

**The rule, applied.** ${selection_paragraph}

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
${sensitivity}
<!-- numbers:sensitivity:end -->

${cost_summary}

## Calibration

Brier score out of sample, on the half of validation the calibration was not fitted
on: **0.1439 uncalibrated, 0.1463 after isotonic**, a gain of -0.0024, so calibration
is **not** applied. Fitting and scoring on the same rows would have shown an
improvement that does not exist, which is why the split inside validation is there.
The uncalibrated probabilities are the ones used in the cost calculation, and
`figures/reliability_diagram.png` is drawn on the held-out half for the same reason.

## The test set

${test_table}

${test_comparison}

## Fairness

<!-- numbers:fairness_groups:begin -->
${fairness_groups}
<!-- numbers:fairness_groups:end -->

<!-- numbers:fairness:begin -->
${fairness}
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

## Explanations

${shap}

The figures are in `figures/`: `shap_bar.png` and `shap_beeswarm.png` for the whole test set, and
three waterfalls for the cases the brief asks for, a correct high-risk account, a correct low-risk
account and a false negative, in `shap_waterfall_*.png`. The permutation table, with the random-noise
column included as a sanity check, is `outputs/permutation_importance.csv` and
`outputs/permutation_with_noise.csv`; the noise column is there to show what an unimportant feature
looks like beside the real ones, and the monthly bill columns are correlated with each other, so their
individual importances are read together rather than ranked against each other.

## Segment error analysis

${segment_table}

These are out-of-fold predictions on the training part, not the test set, so every line is
exploratory: a hypothesis to check on the next cohort rather than a result. Segments under 100 rows
are flagged, and their confidence intervals are wide by construction. The PAY_0 bands are the
repayment-status codes grouped in code, with the code-0 segment (no months of delay) shown on its own
so the largest and most stable group is visible rather than folded into a band.

## Decision

${policy}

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
