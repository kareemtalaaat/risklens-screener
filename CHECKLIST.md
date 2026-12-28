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

Filled in at the end of the round, one row per item, with the file and field checked. Anything not met
is stated here rather than substituted.
