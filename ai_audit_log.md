# AI audit log

The assistant was used as a reviewer and drafting helper. Each suggestion below
was checked against the code or the numbers, and the check decided. No customer
row was ever pasted into an assistant; the data is a public dataset and was
described, not copied.

| # | Suggestion | Verdict | How it was checked |
| --- | --- | --- | --- |
| 1 | "Use `accuracy` as the headline: 78% looks strong." | **Rejected** | Predicting "nobody defaults" scores 77.9% accuracy here and catches zero defaulters out of 1,327. The report leads with PR-AUC, recall, precision and expected cost. |
| 2 | "Pick the threshold that maximises F1; it balances the two errors." | **Rejected** | F1 weights a miss and a wasted review equally. The business weights them 6 to 1, so the cost curve decides. The F1-optimal threshold would review far fewer accounts than 6:1 justifies. |
| 3 | "Drop `PAY_0` and keep the six bill amounts; the repayment status leaks the future." | **Rejected** | `PAY_0` is the September repayment status, measured before the October default it predicts, so it is not future information. It is also the strongest feature by a wide margin (permutation importance 0.176 against 0.016 for the next). Dropping it would throw away most of the signal for no leakage gain. |
| 4 | "Standardise the bill amounts before splitting so the scaler is stable." | **Rejected** | Every scaler sits inside the pipeline and is fitted per fold on training rows. Fitting it on all 30,000 rows would leak test statistics, which is exactly what `PLAN.md` forbids. |
| 5 | "Use `SEX` as a feature: it improves AUC slightly and the lender already collects it." | **Rejected** | Lending decisions on sex are not defensible, and the fairness check would become meaningless. `SEX` stays beside every split as a reporting column, and `src/data.py` asserts it is not a feature. |
| 6 | "Report the age fairness gap as evidence that age is a proxy for sex." | **Rejected** | Nothing in the outputs measures that. The gap is real (demographic parity 0.107) and is reported as a gap; the proxy question is labelled **not verified**. |
| 7 | "Oversample the training data once before cross-validation to save time." | **Rejected** | Resampling before the split duplicates rows across folds and inflates PR-AUC. The comparison uses `imblearn`'s pipeline so the sampler runs inside each fold, and it still loses to no treatment (0.5506 against 0.5570). |
| 8 | "Tune the threshold on the test set as well; it is only one number." | **Rejected** | The threshold comes from out-of-fold training probabilities and the test set is scored once. A threshold fitted on test would make the reported cost meaningless. |
| 9 | "Add the random-noise column to the model's features and report its permutation importance." | **Accepted, with a correction** | Implemented as a separate sanity copy that is refitted with the noise column included, because adding a column the pipeline never selects would produce a zero by construction and prove nothing. The noise column ranks at −0.0006, effectively zero, against 0.176 for `PAY_0`. |
