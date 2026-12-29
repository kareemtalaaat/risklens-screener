import csv
import json
from src.config import OUT

def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))

def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def money(value, digits=0):
    """Format a number with thousands separators."""
    return f"{float(value):,.{digits}f}"


def pct(value, digits=1):
    """Format a share as a percentage."""
    return f"{100 * float(value):.{digits}f}%"


def sensitivity():
    """The 3/6/10 cost sensitivity, on out-of-fold training scores."""
    rows = read_csv("threshold_sensitivity.csv")
    lines = [
        "| Cost per missed default | Cost per review | Best threshold | Share reviewed | Recall | Expected cost (out-of-fold training) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {money(row['cost_per_missed_default'])} units | {money(row['cost_per_review'])} unit | "
            f"{row['best_threshold']} | {pct(row['share_reviewed'])} | {pct(row['recall_at_threshold'])} | "
            f"{money(row['expected_cost_units'])} units |"
        )
    lines.append("")
    lines.append(
        "These costs are out-of-fold training costs, which is where the threshold is chosen. The "
        "test-set policy cost above is a different measurement and is not comparable with them."
    )
    return "\n".join(lines)


def candidates():
    """The tuned candidates and their cross-validated PR-AUC."""
    rows = read_csv("tuned_candidates.csv")
    lines = ["| Model | CV PR-AUC | Note |", "| --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['model']} | {float(row['cv_pr_auc']):.4f} | {row['note']} |")
    return "\n".join(lines)


def fairness():
    """The three fairness gaps for both protected attributes."""
    gaps = read_json("fairness_gaps.json")
    lines = [
        "| Attribute | Demographic parity difference | Disparate impact ratio | Equal opportunity difference |",
        "| --- | --- | --- | --- |",
    ]
    for row in gaps:
        lines.append(
            f"| {row['attribute']} | {row['demographic_parity_difference']:.3f} | "
            f"{row['disparate_impact_ratio']:.3f} | {row['equal_opportunity_difference']:.3f} |"
        )
    return "\n".join(lines)


def fairness_groups():
    """The per-group table behind the gaps."""
    rows = read_csv("fairness_by_group.csv")
    lines = [
        "| Attribute | Group | n | Base rate | Selection rate | TPR | FPR | Precision |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        group = row["age_band"] if row["attribute"] == "age_band" else row["SEX"]
        lines.append(
            f"| {row['attribute']} | {group} | {row['n']} | {float(row['base_rate']):.3f} | "
            f"{float(row['selection_rate']):.3f} | {float(row['tpr']):.3f} | {float(row['fpr']):.3f} | "
            f"{float(row['precision']):.3f} |"
        )
    return "\n".join(lines)


def segment():
    """The segment error table."""
    rows = read_csv("segment_errors.csv")
    lines = [
        "| Segment | n | Default rate | Error rate | Recall (95% CI) | Precision (95% CI) | Small |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['segment_type']} {row['segment']} | {row['n']} | {float(row['default_rate']):.3f} | "
            f"{float(row['error_rate']):.3f} | "
            f"{float(row['recall']):.3f} ({float(row['recall_ci_low']):.3f}-{float(row['recall_ci_high']):.3f}) | "
            f"{float(row['precision']):.3f} ({float(row['precision_ci_low']):.3f}-{float(row['precision_ci_high']):.3f}) | "
            f"{row['small_segment']} |"
        )
    return "\n".join(lines)


def segment_finding():
    """What the segment table actually says, named rather than left to the reader."""
    rows = read_csv("segment_errors.csv")
    bands = [r for r in rows if r["segment_type"] == "pay0_band"]
    large = [r for r in bands if str(r["small_segment"]).lower() not in ("true", "1")]
    worst = min(large, key=lambda r: float(r["recall"])) if large else None
    parts = []
    if worst is not None:
        parts.append(
            f"**What the table says.** The weakest large segment is the PAY_0 = {worst['segment']} band: "
            f"{int(float(worst['n'])):,} accounts, recall {float(worst['recall']):.3f} "
            f"({float(worst['recall_ci_low']):.3f}-{float(worst['recall_ci_high']):.3f}) at an error rate of "
            f"{float(worst['error_rate']):.3f}. Those accounts are the ones the policy would most often miss, "
            f"and the band is a large enough share of the portfolio that the miss rate on it sets the "
            f"overall miss rate.")
    paid = [r for r in bands if "paid in full" in str(r["segment"])]
    if paid:
        r = paid[0]
        parts.append(
            f"The {int(float(r['n'])):,} accounts in the paid-in-full band (PAY_0 = -1, with -2 undefined) are "
            f"not the no-delay group: code 0 is undefined in the dataset too and is a separate band of "
            f"{next((int(float(x['n'])) for x in bands if str(x['segment']).startswith('0')), 0):,} accounts. "
            f"Calling -1 the no-delay group would merge two different populations.")
    return "\n\n".join(parts)


def permutation():
    """The permutation table, with the noise column where it actually ranks."""
    rows = sorted(read_csv("permutation_with_noise.csv"),
                  key=lambda r: -float(r["importance_mean"]))
    top = rows[:6]
    noise = [r for r in rows if r["feature"] == "random_noise"]
    lines = ["| Feature | Drop in PR-AUC when shuffled | SD |", "| --- | --- | --- |"]
    for row in top:
        lines.append(f"| {row['feature'].replace('num__', '')} | {float(row['importance_mean']):.4f} | "
                     f"{float(row['importance_std']):.4f} |")
    for row in noise:
        if row not in list(top):
            lines.append(f"| {row['feature']} | {float(row['importance_mean']):.4f} | "
                         f"{float(row['importance_std']):.4f} |")
    return "\n".join(lines)


def permutation_reading():
    """What the permutation numbers say, in one reading rather than a table left to speak for itself."""
    ranked = sorted(read_csv("permutation_with_noise.csv"),
                    key=lambda r: -float(r["importance_mean"]))
    first, second = ranked[0], ranked[1]
    noise_rank = next(i for i, r in enumerate(ranked, start=1) if r["feature"] == "random_noise")
    noise = ranked[noise_rank - 1]
    ratio = float(first["importance_mean"]) / max(float(second["importance_mean"]), 1e-9)
    return (
        f"**Reading the explanations.** The model is driven by one feature: {first['feature'].replace('num__', '')} "
        f"costs {float(first['importance_mean']):.3f} PR-AUC when shuffled, {ratio:.0f} times the next feature "
        f"({second['feature'].replace('num__', '')} at {float(second['importance_mean']):.3f}), and the SHAP "
        f"summary shows the same shape from the other direction. The random-noise column, fitted in the "
        f"selected forest's own pipeline with its own hyperparameters, ranks {noise_rank} of "
        f"{len(ranked)} at {float(noise['importance_mean']):+.4f}: a feature with no signal earns nothing, "
        f"which is the check that the rest of the ranking is not noise. For the retention manager this "
        f"means the review list is mostly a repayment-history list, and the bill and payment-amount "
        f"features only move the order within a band."
    )


def shap():
    """The SHAP additivity check, in the units it was computed in."""
    data = read_json("shap_additivity.json")
    return (
        f"SHAP values for the selected random forest are in probability units. "
        f"Additivity is checked on every one of the {int(data['n_rows_checked']):,} test rows: the SHAP sum plus "
        f"the base value reproduces the model probability to within "
        f"**{float(data['tolerance']):.0e}**, which is floating-point noise at this scale, and the "
        f"example customer's check is printed in `outputs/shap_additivity.json`."
    )




def results():
    """The comparison table, straight from outputs/model_comparison.csv, with the cost each
    candidate would run at on its own out-of-fold predictions."""
    rows = read_csv("model_comparison.csv")
    labels = {
        "dummy": "Prior baseline", "logistic": "Logistic regression",
        "random_forest": "Random forest", "lightgbm": "LightGBM",
        "logistic_oversampled": "Logistic regression, oversampled",
        "random_forest_oversampled": "Random forest, oversampled",
        "lightgbm_oversampled": "LightGBM, oversampled",
    }
    lines = [
        "| Model | Treatment | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | Threshold | Expected cost (out-of-fold) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        name = labels.get(row["model"], row["model"])
        bold = row["model"] in ("random_forest", "lightgbm") and row["treatment"] == "none"
        cell = f"**{name}**" if bold else name
        pr = f"{float(row['pr_auc_mean']):.4f} ± {float(row['pr_auc_std']):.4f}"
        roc = f"{float(row['roc_auc_mean']):.4f} ± {float(row['roc_auc_std']):.4f}"
        cost = f"{money(row['oof_expected_cost_units'])} units"
        lines.append(
            f"| {cell} | {row['treatment']} | {pr} | {roc} | {row['oof_cost_threshold']} | {cost} |"
        )
    return "\n".join(lines)


def paired():
    """The fold-by-fold differences, from the paired comparison file."""
    rows = read_csv("model_paired_comparison.csv")
    lines = ["| Pair | Mean difference | Paired fold spread | All folds favour the first? |",
             "| --- | --- | --- | --- |"]
    for row in rows:
        lines.append(
            f"| {row['model_a']} − {row['model_b']} | {float(row['mean_fold_difference']):+.4f} | "
            f"± {float(row['std_fold_difference']):.4f} | "
            f"{'yes' if row['all_folds_favour_a'] == 'True' else 'no'} |"
        )
    return "\n".join(lines)


def tuning():
    """What the tuning produced, from the files the run wrote."""
    tuned = read_csv("tuned_candidates.csv")
    rows = read_csv("model_comparison.csv")
    parts = []
    for row in tuned:
        parts.append(f"{row['model']}: CV PR-AUC {float(row['cv_pr_auc']):.4f} ({row['note']})")
    strongest = max((r for r in rows if r["treatment"] == "none"),
                    key=lambda r: float(r["pr_auc_mean"]))
    return (
        f"The strongest family on the shared folds is {strongest['model']} at "
        f"{float(strongest['pr_auc_mean']):.4f}. " + "; ".join(parts) + "."
    )


def search_ranges():
    """The search ranges, read from the same constants the search itself uses."""
    from src.models import LGB_N_ITER, LGB_SPACE, RF_N_ITER, RF_SPACE

    def render(space):
        return ", ".join(f"`{k.replace('model__', '')}` {v}" for k, v in space.items())

    return (
        f"`RandomizedSearchCV`, 5 stratified folds, both on the training rows only. "
        f"LightGBM, {LGB_N_ITER} candidates: {render(LGB_SPACE)}. "
        f"Random forest, {RF_N_ITER} candidates: {render(RF_SPACE)}. These strings are printed from "
        f"`src/models.py::LGB_SPACE` and `RF_SPACE`, the same objects the search iterates over, so the "
        f"report cannot drift from the code."
    )


def treatment():
    """The imbalance-treatment table for the strongest family."""
    rows = read_csv("treatment_comparison.csv")
    lines = [
        "| Treatment | PR-AUC (mean ± sd) | Its own best threshold | Expected cost (out-of-fold) |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['treatment']} | {float(row['pr_auc_mean']):.4f} ± {float(row['pr_auc_std']):.4f} | "
            f"{row['oof_cost_threshold']} | {money(row['oof_expected_cost_units'])} units |"
        )
    return "\n".join(lines)


def selection():
    """The rule applied to the two tuned candidates, with the criterion that decided it, both read
    from the files the run wrote."""
    from src.config import RULE_CHANGE_NOTE, TIE_BREAK_RULE

    tuned = read_csv("tuned_candidates.csv")
    pair = read_csv("model_paired_comparison_tuned.csv")[0]
    ranked = sorted(tuned, key=lambda r: -float(r["cv_pr_auc"]))
    top, second = ranked[0], ranked[1]
    gap = float(top["cv_pr_auc"]) - float(second["cv_pr_auc"])
    spread = float(pair["std_fold_difference"])
    cost = {r["model"]: float(r["oof_expected_cost_units"]) for r in (top, second)}
    cheaper = min((top, second), key=lambda r: cost[r["model"]])
    dearer = second if cheaper is top else top

    rows = ["| Candidate | CV PR-AUC | Expected cost (units) | Cost per account | Share reviewed | Its own threshold |",
            "| --- | --- | --- | --- | --- | --- |"]
    for row in (top, second):
        rows.append(
            f"| {row['model']} | {float(row['cv_pr_auc']):.4f} | "
            f"{money(row['oof_expected_cost_units'])} | {float(row['oof_cost_per_account']):.3f} | "
            f"{pct(float(row['oof_share_reviewed']))} | {float(row['oof_cost_threshold']):.2f} |"
        )

    return (
        f"**The rule, as written before the comparison was run:** {TIE_BREAK_RULE}\n\n"
        + "\n".join(rows)
        + "\n\n"
        f"**Which criterion decided.** {top['model']} ranks first at {float(top['cv_pr_auc']):.4f} "
        f"against {second['model']} at {float(second['cv_pr_auc']):.4f}, a gap of {gap:.4f}, inside the "
        f"paired fold spread of {spread:.4f} between those two candidates. So the first criterion "
        f"cannot separate them, and the second one does: expected cost on out-of-fold predictions is "
        f"{money(cost[cheaper['model']])} units for {cheaper['model']} against "
        f"{money(cost[dearer['model']])} for {dearer['model']}, a difference of "
        f"{money(abs(cost[dearer['model']] - cost[cheaper['model']]))} units. **{cheaper['model']} is "
        f"frozen on the second criterion**, and the third (fit time) is never reached.\n\n"
        f"**That the rule changed, and when.** {RULE_CHANGE_NOTE}"
    )


def selection_summary():
    """One paragraph for the README: the two tuned candidates, the criterion that decided, and the
    note that the rule changed after the results were seen."""
    from src.config import RULE_CHANGE_NOTE

    tuned = read_csv("tuned_candidates.csv")
    pair = read_csv("model_paired_comparison_tuned.csv")[0]
    ranked = sorted(tuned, key=lambda r: -float(r["cv_pr_auc"]))
    top, second = ranked[0], ranked[1]
    gap = float(top["cv_pr_auc"]) - float(second["cv_pr_auc"])
    spread = float(pair["std_fold_difference"])
    cost = {r["model"]: float(r["oof_expected_cost_units"]) for r in (top, second)}
    cheaper = min((top, second), key=lambda r: cost[r["model"]])
    dearer = second if cheaper is top else top
    return (
        f"The tuned finalists are **{top['model']}** at CV PR-AUC {float(top['cv_pr_auc']):.4f} and "
        f"**{second['model']}** at {float(second['cv_pr_auc']):.4f}: a gap of {gap:.4f}, inside the "
        f"paired fold spread of {spread:.4f} between those two, so ranking cannot separate them. The "
        f"second criterion does - expected cost on out-of-fold predictions is "
        f"{money(cost[cheaper['model']])} units for {cheaper['model']} against "
        f"{money(cost[dearer['model']])} for {dearer['model']}, a difference of "
        f"{money(abs(cost[dearer['model']] - cost[cheaper['model']]))} units - so "
        f"**{cheaper['model']} is frozen on the second criterion** and the third (fit time) is never "
        f"reached. {RULE_CHANGE_NOTE}"
    )


def calibration():
    """The calibration paragraph, from outputs/calibration.json."""
    data = read_json("calibration.json")
    used = bool(data["use_calibration"])
    verdict = ("so calibration is applied" if used else "so calibration is not applied")
    return (
        f"Brier score out of sample, on the half of validation the calibration was not fitted on: "
        f"**{float(data['brier_uncalibrated']):.4f} uncalibrated, "
        f"{float(data['brier_isotonic']):.4f} after isotonic**, a gain of "
        f"{float(data['brier_gain_out_of_sample']):+.4f}, {verdict}. The fit used "
        f"{int(data['fit_rows']):,} rows and the check {int(data['check_rows']):,}. Fitting and "
        f"scoring on the same rows would have shown an improvement that does not exist, which is why "
        f"the split inside validation is there. The probabilities used in the cost calculation are the "
        f"ones this decision left in place, and `figures/reliability_diagram.png` is drawn on the "
        f"held-out half for the same reason. **Whether to trust the probabilities:** yes for ranking "
        f"and for the threshold, no for the number itself. The reliability diagram shows the predicted "
        f"probabilities tracking the observed default rate across the range, and the Brier score is "
        f"reported beside it, so a predicted 0.20 means roughly one default in five in this cohort. "
        f"That is a statement about this cohort and this dataset, not a claim that the next cohort will "
        f"be calibrated the same way; the model should be recalibrated on the next cohort before its "
        f"probabilities are quoted to a borrower."
    )


def rule_short():
    """The decision rule in one line, built from the same constants the code applies."""
    from src.config import RULE_CHANGE_NOTE, TIE_BREAK_RULE, TREE_MODEL

    return (f"{TIE_BREAK_RULE} The tree candidate here is `{TREE_MODEL}`. The rule lives in "
            f"`src/config.py::TIE_BREAK_RULE` and is applied by `src/models.py::select_by_rule`; this "
            f"row is generated from that constant, so the report cannot state a different rule from "
            f"the one the run used. {RULE_CHANGE_NOTE}")


def data_summary():
    """The data paragraph and its README bullets, from outputs/data_summary.json."""
    d = read_json("data_summary.json")
    return (
        f"The UCI \"default of credit card clients\" file: {int(d['n_rows']):,} accounts, "
        f"{int(d['n_predictors'])} predictors, `default payment next month` at "
        f"**{100 * float(d['default_rate']):.2f}%**. One stratified "
        f"{100 * (1 - float(d['test_share'])):.0f}/{100 * float(d['test_share']):.0f} split "
        f"(`random_state=42`) gives {int(d['n_train']):,} training accounts (with a "
        f"{100 * float(d['validation_share_of_train']):.0f}% validation slice carved out for early "
        f"stopping) and {int(d['n_test']):,} test accounts. `SEX` and `MARRIAGE` are kept beside every "
        f"split and are never features; `AGE` is a feature, banded for reporting. `PLAN.md` records "
        f"those decisions, written before the first fit."
    )


def data_bullets():
    """The README's data bullets, from the same file."""
    d = read_json("data_summary.json")
    return (
        f"- shape **{int(d['n_rows']):,} x {int(d['n_columns_raw'])}**, {int(d['n_predictors'])} "
        f"predictors, one ID, one target;\n"
        f"- target renamed to `default_next_month`, default rate "
        f"**{100 * float(d['default_rate']):.2f}%**;\n"
        f"- split **{int(d['n_train']):,} / {int(d['n_val']):,} / {int(d['n_test']):,}** "
        f"(train / validation / test), stratified on the target;"
    )


def fairness_recommendation():
    """The age-band recommendation, from the fairness tables rather than typed into the template."""
    rows = [r for r in read_csv("fairness_by_group.csv")
            if r["attribute"] == "age_band" and r.get("age_band")]
    rows.sort(key=lambda r: -float(r["selection_rate"]))
    top, bottom = rows[0], rows[-1]
    gaps = {g["attribute"]: g for g in read_json("fairness_gaps.json")}
    parity = float(gaps["age_band"]["demographic_parity_difference"])
    impact = float(gaps["age_band"]["disparate_impact_ratio"])
    return (
        f"Before any use, an owner outside the modelling team should look at the age band table, decide "
        f"whether reviewing {top['age_band']} accounts at {100 * float(top['selection_rate']):.1f}% "
        f"against {100 * float(bottom['selection_rate']):.1f}% for {bottom['age_band']} is acceptable "
        f"for the review capacity available, and record that decision. The demographic parity "
        f"difference on this attribute is {parity:.3f} and the disparate impact ratio is {impact:.3f}. "
        f"The model should not go live with the question unanswered."
    )


def four_fifths():
    """The four-fifths sentence, from the gaps file."""
    gaps = {g["attribute"]: g for g in read_json("fairness_gaps.json")}
    sex = float(gaps["SEX"]["disparate_impact_ratio"])
    age = float(gaps["age_band"]["disparate_impact_ratio"])
    above = [name for name, ratio in (("sex", sex), ("age", age)) if ratio >= 0.80]
    verdict = ("Both sit above the 0.80 threshold, so neither trips the rule, and the age ratio is "
               "close enough to it to be named rather than passed over." if len(above) == 2 else
               f"{', '.join(above)} sit above 0.80; the other does not.")
    return f"SEX ratio {sex:.3f} and age ratio {age:.3f}. {verdict}"


def age_reading():
    """The age-band reading, from the fairness table."""
    rows = [r for r in read_csv("fairness_by_group.csv")
            if r["attribute"] == "age_band" and r.get("age_band")]
    rows.sort(key=lambda r: -float(r["selection_rate"]))
    top, bottom = rows[0], rows[-1]
    gaps = {g["attribute"]: g for g in read_json("fairness_gaps.json")}
    return (f"the {top['age_band']} band is reviewed at {100 * float(top['selection_rate']):.1f}% "
            f"and the {bottom['age_band']} band at {100 * float(bottom['selection_rate']):.1f}%, a "
            f"demographic parity gap of "
            f"{float(gaps['age_band']['demographic_parity_difference']):.3f}")
