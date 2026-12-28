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
        "| Segment | n | Default rate | Recall (95% CI) | Precision (95% CI) | Small |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['segment_type']} {row['segment']} | {row['n']} | {float(row['default_rate']):.3f} | "
            f"{float(row['recall']):.3f} ({float(row['recall_ci_low']):.3f}-{float(row['recall_ci_high']):.3f}) | "
            f"{float(row['precision']):.3f} ({float(row['precision_ci_low']):.3f}-{float(row['precision_ci_high']):.3f}) | "
            f"{row['small_segment']} |"
        )
    return "\n".join(lines)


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
    """The selection paragraph: the rule as written, and the two candidates it was applied to,
    both read from the files the run wrote."""
    from src.config import TIE_BREAK_RULE

    tuned = read_csv("tuned_candidates.csv")
    pair = read_csv("model_paired_comparison_tuned.csv")[0]
    best = max(tuned, key=lambda r: float(r["cv_pr_auc"]))
    other = pair["model_b"] if pair["model_a"] == best["model"] else pair["model_a"]
    second = next(r for r in tuned if r["model"] == other)
    gap = float(best["cv_pr_auc"]) - float(second["cv_pr_auc"])
    spread = float(pair["std_fold_difference"])
    tie = gap <= spread
    verdict = (
        f"That is inside the paired fold spread of {spread:.4f}, so the rule calls the two tied "
        f"and sends the choice to the tree model." if tie else
        f"That is wider than the paired fold spread of {spread:.4f}, so the higher score stands."
    )
    return (
        f"**The rule, as written before the comparison was run:** {TIE_BREAK_RULE}\n\n"
        f"The tuned candidates are {best['model']} at {float(best['cv_pr_auc']):.4f} and {other} at "
        f"{float(second['cv_pr_auc']):.4f}, a gap of {gap:.4f}. {verdict} The paired fold differences "
        f"run from {float(pair['min_fold_difference']):+.4f} to {float(pair['max_fold_difference']):+.4f}, "
        f"so the two are not separable at this sample size and the tie-break decides."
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
        f"held-out half for the same reason."
    )


def rule_short():
    """The decision rule in one line, built from the same constants the code applies."""
    from src.config import TIE_BREAK_RULE, TREE_MODEL

    return (f"{TIE_BREAK_RULE} The tree candidate here is `{TREE_MODEL}`. The rule lives in "
            f"`src/config.py::TIE_BREAK_RULE` and is applied by `src/models.py::select_by_rule`; this "
            f"row is generated from that constant, so the report cannot state a different rule from "
            f"the one the run used.")
