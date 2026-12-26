"""Build the numbers in the report and the README from outputs/, so the two cannot disagree."""

import csv
import json
import sys
from pathlib import Path

OUT = Path("outputs")
DOCS = ["README.md", "model_selection_report.md"]


def read_json(name):
    """Load one JSON file from outputs."""
    return json.loads((OUT / name).read_text())


def read_csv(name):
    """Load one CSV file from outputs as a list of dictionaries."""
    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def money(value, digits=0):
    """Format a number with thousands separators."""
    return f"{float(value):,.{digits}f}"


def pct(value, digits=1):
    """Format a share as a percentage."""
    return f"{100 * float(value):.{digits}f}%"


def headline():
    """The paragraph both documents have to agree on."""
    metrics = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    test = refs["reference_costs_test"]
    policy = refs["policy_cost_at_threshold"]
    half = refs["policy_cost_at_0_50"]
    n_test = int(test["n_defaults"]) + int(test["n_paid"])
    calibration = (
        "Isotonic calibration is **not applied**: fitted on one half of validation and scored on the other, "
        "it made the Brier score worse"
        if not metrics["calibration_used"]
        else "Isotonic calibration is applied"
    )
    return (
        f"On the {n_test:,} test accounts the base rate is {pct(metrics['base_rate'])} "
        f"({int(test['n_defaults']):,} defaulters). The policy reviews "
        f"{int(metrics['n_reviewed']):,} of them ({pct(metrics['share_reviewed'])}), catches "
        f"{int(metrics['tp']):,} of the {int(test['n_defaults']):,} defaulters (recall {pct(metrics['recall'])}) "
        f"at precision {pct(metrics['precision'])}, and costs **{money(policy['cost_units'])} units** "
        f"({policy['cost_per_account']:.3f} per account). On the same rows, reviewing nobody costs "
        f"{money(test['review_nobody_units'])} units, reviewing everybody costs "
        f"{money(test['review_everybody_units'])} units, and a plain 0.50 threshold costs "
        f"{money(half['cost_units'])} units. {calibration}, and the threshold is the one chosen on "
        f"out-of-fold training scores ({metrics['threshold']})."
    )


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
        f"SHAP values are in **log-odds** (the model's raw margin), not in probability units. "
        f"Additivity is checked on every one of the {int(data['n_rows_checked']):,} test rows: the SHAP sum plus "
        f"the base value reproduces the model's margin to "
        f"**{data['max_abs_gap_in_probability']:.2e}**, and the example customer's check is printed in "
        f"`outputs/shap_additivity.json`."
    )


def test_metrics():
    """The single test evaluation, every figure from the metrics file."""
    m = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    test = refs["reference_costs_test"]
    return (
        f"**Test set, once:** PR-AUC **{m['pr_auc']:.4f}**, ROC-AUC **{m['roc_auc']:.4f}**, "
        f"precision {pct(m['precision'])}, recall {pct(m['recall'])}, "
        f"TP {int(m['tp']):,} / FP {int(m['fp']):,} / FN {int(m['fn']):,} / TN {int(m['tn']):,}, "
        f"reviewing {int(m['n_reviewed']):,} of {int(test['n_defaults']) + int(test['n_paid']):,} accounts "
        f"({pct(m['share_reviewed'])}). All of it comes from `outputs/test_metrics.json` and "
        f"`outputs/test_reference_costs.json`."
    )


def cost_table():
    """Expected cost at the two stated thresholds, beside the naive policies."""
    m = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    test = refs["reference_costs_test"]
    policy = refs["policy_cost_at_threshold"]
    half = refs["policy_cost_at_0_50"]
    rows = [
        ("Review nobody", 0, test["review_nobody_units"], 0.0, 0.0),
        ("Review everybody", int(test["n_defaults"]) + int(test["n_paid"]), test["review_everybody_units"], 1.0, pct(m["base_rate"])),
        (f"Model at the operating threshold {policy['threshold']}", int(policy["tp"]) + int(policy["fp"]), policy["cost_units"], policy["tp"] / int(test["n_defaults"]), policy["tp"] / (policy["tp"] + policy["fp"])),
        (f"Model at the reference threshold {half['threshold']}", int(half["tp"]) + int(half["fp"]), half["cost_units"], half["tp"] / int(test["n_defaults"]), half["tp"] / (half["tp"] + half["fp"])),
    ]
    lines = [
        "| Policy | Accounts reviewed | Expected cost (units) | Recall | Precision |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, reviewed, cost, recall, precision in rows:
        precision_text = precision if isinstance(precision, str) else pct(precision)
        lines.append(f"| {name} | {reviewed:,} | {money(cost)} | {pct(recall)} | {precision_text} |")
    lines.append("")
    lines.append(
        "Expected cost is only defined once a threshold is chosen, which is why the two model rows "
        "are named by their threshold rather than by the model alone. Both rows use the same frozen "
        "model on the same 6,000 test accounts; the difference between them is the cutoff."
    )
    return "\n".join(lines)


BLOCKS = {
    "test_metrics": test_metrics,
    "cost_table": cost_table,
    "headline": headline,
    "sensitivity": sensitivity,
    "candidates": candidates,
    "fairness": fairness,
    "fairness_groups": fairness_groups,
    "segment": segment,
    "shap": shap,
}


def main():
    """Rewrite every generated block in the documents, or check that they are current."""
    check = "--check" in sys.argv
    stale = []
    for doc in DOCS:
        path = Path(doc)
        if not path.exists():
            continue
        text = path.read_text()
        original = text
        for name, builder in BLOCKS.items():
            start = f"<!-- numbers:{name}:begin -->"
            end = f"<!-- numbers:{name}:end -->"
            if start not in text or end not in text:
                continue
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            text = f"{head}{start}\n{builder()}\n{end}{tail}"
        if text != original:
            stale.append(doc)
            if not check:
                path.write_text(text)
    if check:
        if stale:
            print("stale numbers in:", ", ".join(stale))
            sys.exit(1)
        print("every generated block matches outputs/")
        return
    print("updated:", ", ".join(stale) if stale else "nothing to change")


if __name__ == "__main__":
    main()
