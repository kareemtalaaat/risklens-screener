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
        f"the base value reproduces the model probability to "
        f"**{data['max_abs_gap_in_probability']:.2e}**, and the example customer's check is printed in "
        f"`outputs/shap_additivity.json`."
    )


