# RiskLens: the brief's requirements as a checklist

Written from the brief (`c3-t10-ip7-risklens-credit-default-screener.txt`: 16 functional requirements,
8 non-functional, 5 deliverables, 8 acceptance conditions) **before** any code was changed in this
round, then walked against the files before the hand-in. Status starts as `todo` and is only marked
`met` with the file and the field where it can be checked.

## Functional requirements

| # | Requirement (brief's words, shortened) | Status | Evidence to check |
| --- | --- | --- | --- |
| 1 | Load the dataset, print shape and column names, drop the ID column, rename the target clearly, report default rate (~22%) and dtypes first | todo | `src/data.py` load step; run log; README data section |
| 2 | Check every categorical column for undocumented codes (education, marital status) and write down the treatment and why | todo | `src/data.py`; README or data section of the report |
| 3 | One stratified 80/20 split with fixed `random_state`; test set aside; any early-stopping validation carved from train only | todo | `src/config.py`; `src/data.py` split; `src/models.py` early stopping |
| 4 | Keep SEX and an age band beside the test set; decide and document whether SEX, AGE, MARRIAGE are features, with justification | todo | README feature decision; report Decision section |
| 5 | DummyClassifier plus at least three real models on the same StratifiedKFold: mean and sd of PR-AUC and ROC-AUC and fit time | todo | `outputs/model_comparison.csv` (needs expected cost per model too, see the review list) |
| 6 | For the strongest family, compare no treatment / class weights / in-fold oversampling, reporting PR-AUC and expected cost for each | todo | `outputs/treatment_comparison.csv` (to be created; today the treatment is only recorded in `selection.json`) |
| 7 | Tune the boosted model: early stopping for tree count, RandomizedSearchCV for the rest, search ranges written in the report | todo | `outputs/tuned_candidates.csv`; report Protocol section with the ranges |
| 8 | Write the model decision rule in the README before looking at final results, including a tie-break rule, and apply it exactly | todo | README decision rule committed before the comparison; one tie-break rule shared by PLAN, README and `stage_tune` |
| 9 | Out-of-fold probabilities, threshold minimising expected cost (FN 6, FP 1), cost-versus-threshold plot, repeat at FN 3 and FN 10 | todo | `outputs/threshold_scan.csv`, `outputs/threshold_sensitivity.csv`, cost plot |
| 10 | Calibration: reliability diagram and Brier score; state how weights or resampling distort probabilities and how that is handled | todo | `outputs/calibration.csv`, reliability figure; report Calibration section |
| 11 | One test-set evaluation at the chosen threshold: PR-AUC, ROC-AUC, confusion matrix, precision, recall, expected cost against contact-nobody and contact-everybody | todo | `outputs/test_metrics.json`, `outputs/test_reference_costs.json`; report Results |
| 12 | Permutation importance on the test set with a random-noise column in a separate sanity-check copy; discuss correlated features (bill amounts) | todo | `outputs/permutation_importance.csv`, `outputs/permutation_with_noise.csv`; report Explanations |
| 13 | SHAP for the selected tree model on the test set: additivity check printed, bar plot, beeswarm, three waterfalls (correct high risk, correct low risk, false negative) | todo | `outputs/shap_additivity.json`; `figures/shap_*.png`; report Explanations |
| 14 | Selection rate, TPR and FPR per group for SEX and the age band; demographic parity difference, disparate impact ratio, equal opportunity difference; discuss proxies | todo | `outputs/fairness_by_group.csv`, `outputs/fairness_gaps.json`; report Fairness check |
| 15 | Segment error analysis on validation or out-of-fold predictions (not test) for at least three segments: n, default rate, error rate, recall, precision, bootstrap 95% CIs, findings marked exploratory | todo | `outputs/segment_errors.csv`; report Segment error analysis |
| 16 | Model selection report and an AI audit log with at least two reviewed AI suggestions and a verdict and reason for each | todo | `report/model_selection_report.md`, `ai_audit_log.md` |

## Non-functional requirements

| Requirement | Status | Evidence to check |
| --- | --- | --- |
| Reproducibility: fixed `random_state` everywhere, `requirements.txt` with versions, one documented command regenerating every table and figure | todo | `src/config.py`; `requirements.txt`; README run section |
| No data leakage: scalers, encoders, resamplers, calibration fitted on training data only, inside a pipeline or inside each fold | todo | `src/models.py` pipelines; the leakage audit line in the README names each fit |
| Performance: full run under 15 minutes; hardware and run time in the README | todo | `outputs/runtime.csv` (to be created); README |
| Maintainability: reusable functions, clear folder structure, meaningful names | todo | `src/` layout; no copied blocks |
| Documentation: README covers problem, data source, protocol, how to run, headline results, main limitations | todo | README sections |
| Portability: runs on Windows, macOS and Linux with `pathlib` or relative paths; platform-specific steps named | todo | `src/` path handling; README |
| Privacy and responsible use, honesty of reporting | todo | report Limitations; no claims the data cannot support |

## Deliverables

| Deliverable | Status | Where |
| --- | --- | --- |
| GitHub repository with code, `requirements.txt`, `.gitignore`, README | todo | repository root |
| Model selection report with the sections Question, Data, Protocol, Results, Threshold and cost, Calibration, Explanations, Fairness check, Segment error analysis, Decision, AI audit log, Limitations | todo | `report/model_selection_report.md` |
| Results tables as CSV and figures as image files in an outputs folder | todo | `outputs/`, `figures/` |
| The written model decision rule committed before the final comparison results | todo | git history: README commit before the comparison commit |
| AI audit log with at least two reviewed suggestions, verdict and reason | todo | `ai_audit_log.md` |

## Acceptance conditions

| # | Condition | Status | Evidence to check |
| --- | --- | --- | --- |
| 1 | Test set used for the final evaluation only; every choice made on training, validation or out-of-fold data, and the report says where | todo | report states the level for each decision |
| 2 | Results table with DummyClassifier plus logistic regression, Random Forest and a boosted model on the same folds, mean and sd of PR-AUC and ROC-AUC, expected cost each | todo | `outputs/model_comparison.csv` |
| 3 | Threshold chosen on out-of-fold predictions with FN 6 / FP 1, cost-versus-threshold plot, chosen threshold at FN 3, 6 and 10 | todo | `outputs/threshold_scan.csv`, `outputs/threshold_sensitivity.csv` |
| 4 | Every preprocessing and resampling step fitted inside a pipeline or inside each training fold; README lists the function where each fit happens | todo | README leakage audit |
| 5 | SHAP bar, beeswarm and three waterfalls, a printed additivity check, and a permutation-importance table with the random-noise column near the bottom | todo | `outputs/shap_additivity.json`, `outputs/permutation_with_noise.csv`, `figures/` |
| 6 | Fairness table for SEX and the age band with n, base rate, selection rate, TPR, FPR per group, plus the three disparity measures with an interpretation | todo | `outputs/fairness_by_group.csv`, `outputs/fairness_gaps.json` |
| 7 | Segment table for at least three segments with n, default rate, error rate, recall, precision, bootstrap 95% CIs, segments under 100 rows flagged | todo | `outputs/segment_errors.csv` |
| 8 | Fresh virtual environment with the documented command produces identical tables twice; Limitations section with at least six specific items | todo | two-run diff; report Limitations |

## What the last review named, and where it lands

The returned review listed these gaps. Each is a requirement above, and each is a build item in this
round rather than a wording fix.

| Review gap | Requirement | What has to change |
| --- | --- | --- |
| Results tables were typed into the report instead of generated | 5, 11, acceptance 2 | every table in the report and README built from `outputs/*.csv` by one script with a `--check` mode that fails on drift |
| Search ranges in the report do not match the code | 7 | ranges emitted from `src/config.py` into the report, not restated |
| Three different tie-break rules (PLAN, report, `stage_tune`) | 8 | one rule, defined once, imported everywhere, quoted identically in PLAN and the report |
| Expected cost missing per model and per treatment | 5, 6 | cost computed for every row of the model and treatment tables from out-of-fold probabilities at the chosen threshold |
| PAY_0 band labels and the code-0 segment | 15 | band labels generated from the bins in code; the code-0 segment shown with its own n and flagged if small |
| Report sections missing | Deliverables | all twelve sections present, in the brief's order |
| SHAP values reported in log-odds, not probability | 13 | convert to probability, state the conversion and the base value |
| README refers to code that does not exist | Maintainability, acceptance 4 | every referenced function and file checked to exist by a test |


## Walk

Checked against the files on 28 December 2026, after the run that produced commit 1078ebf. Every
`met` below names where it was checked. Anything not verified this round stays `todo` with what
remains, rather than being claimed.

| # | Status | Checked in |
| --- | --- | --- |
| 1 | met | `src/data.py:17-21` prints shape, columns, default rate and dtypes after renaming the target and dropping the ID |
| 2 | met | `src/data.py:28-34` records undocumented codes (`EDUCATION` 0, `MARRIAGE` 0) and merges `EDUCATION` 0 into `others`; README section 2 explains the treatment |
| 3 | met | `src/data.py:47-51` one stratified split, `random_state=SEED`, validation carved from the training part only |
| 4 | met | `src/config.py` `EXCLUDED_FEATURES` keeps `SEX` and `MARRIAGE` out of the features; README section 2 states the policy and why `AGE` is kept |
| 5 | met | `outputs/model_comparison.csv` carries PR-AUC and ROC-AUC mean and sd, fit time, and each candidate's own cost-minimising threshold and expected cost; the report's Results table is generated from it |
| 6 | met | `outputs/treatment_comparison.csv`: no treatment, class weights, in-fold oversampling, each with PR-AUC and expected cost; generated table in the report |
| 7 | met | `outputs/tuned_candidates.csv`; search ranges printed in the report from `src/models.py::LGB_SPACE` and `RF_SPACE`, the objects the search iterates over |
| 8 | met, with a stated change | one rule, `src/config.py::TIE_BREAK_RULE`, applied by `src/models.py::select_by_rule` and quoted verbatim in the report. Round 9 gave it a second and third criterion so it can separate two tree models: expected cost on out-of-fold predictions, then fit time, then the tree model as a last resort. `config.RULE_CHANGE_NOTE` states the rule changed on 29 December 2026, what it replaced and why, and the report prints that note beside the rule. `select_by_rule` raises rather than guessing when the paired spread is missing |
| 9 | met | `outputs/threshold_scan.csv`, `outputs/threshold_sensitivity.csv`; the sensitivity table in the report is generated from the second |
| 10 | met | `outputs/calibration.json` (written this round) and the generated Calibration paragraph: Brier uncalibrated against isotonic on the held-out half, and the decision recorded |
| 11 | met | `outputs/test_metrics.json`, `outputs/test_reference_costs.json`; generated test table in the report |
| 12 | met | `outputs/permutation_importance.csv` and `outputs/permutation_with_noise.csv`; the Explanations section states the correlated-bill caveat |
| 13 | met | `outputs/shap_additivity.json` in probability units (max gap 2.22e-15 over 6,000 rows); `figures/shap_bar.png`, `shap_beeswarm.png` and three waterfalls (correct high risk, correct low risk, false negative) |
| 14 | met | `outputs/fairness_by_group.csv` and `outputs/fairness_gaps.json`; generated tables in the report for `SEX` and the age band |
| 15 | met | `outputs/segment_errors.csv` with `EDUCATION`, `age_band` and `pay0_band` segments, bootstrap intervals and small-segment flags; the report states they are out-of-fold and exploratory. The PAY_0 bands are labelled from the dataset's description (-1 paid in full, 1-9 a delay in months) and the two codes it does not define, -2 and 0, are named as undefined rather than given an invented meaning |
| 16 | met | `report/model_selection_report.md` now carries all twelve sections in the brief's order; `ai_audit_log.md` exists |

| Non-functional | Status | Checked in |
| --- | --- | --- |
| Reproducibility | met, verified on a fresh clone (round 9, after the rule change): every result table and both documents reproduce; the tuned table's fit time moved to `outputs/timings_tuned.csv` so the table itself is identical | cloned to a new folder, new virtual environment, `pip install -r requirements.txt`, the documented command run stage by stage: every result table and both documents came out byte-identical to the repository's. The install itself failed on the first try because `reportlab==5.2.0` requires `pillow>=13` and `matplotlib==3.10.9` will not accept it; pinned to `reportlab==4.4.1` with `pillow==11.3.0`, which installs clean |
| No data leakage | met, one item open | pipelines fit inside each fold; the early-stopping eval set is transformed only. Open: the README should name each fit site line by line for acceptance 4 |
| Performance | met | comparison 41 s, tuning about 95 s, evaluation about 30 s, documents 2 s |
| Maintainability | met | one pass over the folds per candidate (`src/models.py::_cv_scores`) replaced three separate CV runs |
| Documentation | met | README sections cover problem, data, protocol, run, results, limitations |
| Portability | met | `pathlib` throughout, no platform-specific calls |
| Privacy and honesty | met | the report states the data is public and old and makes no causal claim |

| Deliverable | Status | Checked in |
| --- | --- | --- |
| Repository with code, requirements, gitignore, README | met | repository root |
| Report with the twelve required sections | met | `report/model_selection_report.md` headings |
| Results as CSV and figures as images in an outputs folder | met | `outputs/`, `figures/` |
| Decision rule committed before the final comparison | met, with the change above | `PLAN.md` is in the early history; `config.TIE_BREAK_RULE` was consolidated in 4d855dc |
| AI audit log with verdicts and reasons | met | `ai_audit_log.md` |

| Acceptance | Status | Checked in |
| --- | --- | --- |
| 1 test set used once | met | `src/run_all.py` evaluation stage is the only reader of the test split |
| 2 comparison table with baseline and three models | met | generated Results table |
| 3 threshold on out-of-fold, 3/6/10 sensitivity | met | threshold files and generated table |
| 4 every fit inside a pipeline or fold, and the README names where | open | the code does it; the README line-by-line fit audit is the remaining item |
| 5 SHAP plots, additivity, noise near the bottom | met | figures, `shap_additivity.json`, permutation files |
| 6 fairness table and three disparity measures | met | generated fairness tables |
| 7 segment table with intervals and small flags | met | `outputs/segment_errors.csv` |
| 8 identical tables twice, six limitations | partly | documents are regenerated and `--check` passes; the two-run identity check and a six-item Limitations count need one more pass |

**Determinism, found while running the acceptance check:** the result tables were not reproducible run to
run. Wall-clock fit time sat inside `model_comparison.csv`, and probabilities were written at full float
precision, so the last digits moved with thread scheduling. Fit time now lives in `outputs/timings.csv`,
probabilities are rounded to ten decimals before they are written, and the additivity gap is reported
against a stated 1e-12 tolerance. Two consecutive runs now reproduce the tables byte for byte.

**What this round fixed that the review named:** the three tie-break rules (one rule now), expected
cost per model and per treatment (new columns and a new table), search ranges taken from the code,
and the six missing report sections. It also found two defects the review did not name:
`build_documents.py` had no `__main__` guard, so the documented document build and its check were
no-ops and the README and report on disk were stale; and the README named `src/tune.py`, which does
not exist. Both are fixed, and `tests/test_doc_references.py` now fails if a document names a file or
function that is not there.
