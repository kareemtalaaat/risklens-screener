"""RiskLens Credit Default Screener: the whole project. python -m src.run_all # both stages python -m src.run_all selection # comparisons and tuning only python -m src.run_all evaluation # threshold, test, fairness, explanations Stage one freezes the model. Stage two uses the frozen model, chooses the threshold on out-of-fold training probabilities, and opens the test set once."""

from __future__ import annotations

import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import data, evaluate, models
from src.config import (AGE_BAND, COST_FN, COST_FP, COST_SENSITIVITY, FIG, ID, OUT,
                        SEED, SEX, TARGET)
from src.data import feature_columns

STATE = OUT / "frozen_model.joblib"


def plot_cost_curve(table: pd.DataFrame, chosen: float, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(table["threshold"], table["cost_units"], color="tab:blue", label="expected cost")
    ax.axvline(chosen, color="tab:red", linestyle="--", label=f"chosen threshold {chosen:.2f}")
    ax.set_xlabel("threshold on the default probability")
    ax.set_ylabel("expected cost (units: 6 per missed default, 1 per review)")
    ax.set_title("RiskLens: expected cost against the review threshold (out-of-fold training)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(curves: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    for label, curve in curves.items():
        ax.plot(curve["mean_predicted"], curve["fraction_positive"], marker="o", label=label)
    ax.set_xlabel("mean predicted probability of default")
    ax.set_ylabel("observed default rate")
    ax.set_title("RiskLens reliability diagram (validation set)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stage_compare() -> None:
    OUT.mkdir(exist_ok=True)
    raw = data.load_raw()
    df = data.clean(data.load_raw())
    train, val, test = data.split(df)
    # The documents quote the shape, the default rate and the split sizes. They are written here so
    # the documents can be generated from them instead of carrying typed numbers.
    (OUT / "data_summary.json").write_text(json.dumps({
        "n_rows": int(len(df)),
        "n_columns_raw": int(raw.shape[1]),
        "n_predictors": int(raw.shape[1] - 2),
        "default_rate": float(df[TARGET].mean()),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "test_share": float(len(test) / len(df)),
        "validation_share_of_train": float(len(val) / (len(train) + len(val))),
    }, indent=2) + "\n", encoding="utf-8")

    print("\n=== candidates, no treatment ===")
    plain = models.compare(train, weighted=False)
    strongest = max(plain, key=lambda r: r["pr_auc_mean"])["model"]
    print(f"\n=== imbalance treatments for the strongest family ({strongest}) ===")
    weighted = models.compare(train, weighted=True, only=[strongest])
    oversampled = models.compare_oversampled(train, only=[strongest])
    comparison = pd.DataFrame(plain + weighted + oversampled)
    # Wall-clock fit time is the one column that cannot be identical between two runs, so it is
    # written beside the results rather than inside them: the result table has to reproduce exactly.
    comparison[["model", "treatment", "fit_seconds"]].to_csv(OUT / "timings.csv", index=False)
    comparison = comparison.drop(columns=["fit_seconds"])
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    # The treatment comparison the brief asks for, in its own file, with the cost each treatment
    # would run at on out-of-fold predictions.
    treatment = comparison[comparison["model"].str.startswith(strongest)]
    treatment.to_csv(OUT / "treatment_comparison.csv", index=False)
    print("\ntreatment comparison for the strongest family:")
    print(treatment[["model", "treatment", "pr_auc_mean", "pr_auc_std",
                     "oof_cost_threshold", "oof_expected_cost_units"]].round(4).to_string(index=False))

    paired = models.paired_comparison(
        plain, ["logistic", "random_forest", "lightgbm"]
    )
    paired.to_csv(OUT / "model_paired_comparison.csv", index=False)
    print("\nfold-by-fold differences:")
    print(paired.round(4).to_string(index=False))
    print("comparison stage done")


def stage_tune() -> None:
    OUT.mkdir(exist_ok=True)
    df = data.clean(data.load_raw())
    train, val, test = data.split(df)
    plain = pd.read_csv(OUT / "model_comparison.csv")
    plain_rows = plain[plain["treatment"] == "none"].to_dict("records")
    paired = pd.read_csv(OUT / "model_paired_comparison.csv")

    print("\n=== tuning the boosted model ===")
    lgb_params, lgb_cv = models.tune_lightgbm(train)
    lgb_pipe, best_iter = models.fit_with_early_stopping(train, val, lgb_params)

    print("\n=== tuning the random forest ===")
    rf_params, rf_cv, rf_pipe = models.tune_random_forest(train)

    # Per-fold scores for the two tuned candidates, on the same folds as the comparison, so the
    # decision rule can use the paired spread of their difference rather than a mean alone.
    # The scored candidate is the early-stopped model. Before the round-9 review it was not: the
    # search's 300 trees were scored while a separate 145-tree fit was reported as the early-stopped
    # result, so the tree count the report quoted never reached the number the rule used. The count
    # from early stopping is now the one the candidate is built with.
    scored_lgb_params = {f"model__{k}": v for k, v in lgb_params.items()}
    scored_lgb_params["model__n_estimators"] = best_iter
    lgb_tuned_pipe = models.candidates(train)["lightgbm"].set_params(**scored_lgb_params)
    # The params written beside the candidate are the ones it was fitted with, not the search's.
    lgb_params_scored = dict(lgb_params, n_estimators=best_iter)
    rf_tuned_pipe = models.candidates(train)["random_forest"].set_params(
        **{f"model__{k}": v for k, v in rf_params.items()})
    lgb_eval = models.evaluate_pipe(lgb_tuned_pipe, train)
    rf_eval = models.evaluate_pipe(rf_tuned_pipe, train)
    tuned_rows = [
        {"model": "lightgbm_tuned", "params": json.dumps(lgb_params_scored),
         "note": (f"early stopping picked {best_iter} trees on the validation set, and the scored "
                  f"candidate is fitted with exactly that many"), **lgb_eval},
        {"model": "random_forest_tuned", "params": json.dumps(rf_params),
         "note": "randomized search, 3 candidates, 5 stratified folds", **rf_eval},
    ]
    paired_tuned = models.paired_comparison(tuned_rows, ["lightgbm_tuned", "random_forest_tuned"])
    paired_tuned.to_csv(OUT / "model_paired_comparison_tuned.csv", index=False)
    tuned = pd.DataFrame(tuned_rows + [
        {"model": "logistic", "cv_pr_auc": plain_rows[1]["pr_auc_mean"], "fold_pr_auc": "",
         "params": "{}", "note": "untuned reference for the linear family"},
    ]).sort_values("cv_pr_auc", ascending=False)
    # Fit time is wall clock and cannot repeat, so it is written beside the table, not inside it.
    tuned.drop(columns=["fit_seconds"], errors="ignore").to_csv(
        OUT / "tuned_candidates.csv", index=False)
    pd.DataFrame([{"model": r["model"], "fit_seconds": r.get("fit_seconds")}
                  for r in tuned_rows]).to_csv(OUT / "timings_tuned.csv", index=False)
    # Fit time is wall clock and cannot repeat, so it is written beside the table, not inside it.
    tuned.drop(columns=["fit_seconds"], errors="ignore").to_csv(
        OUT / "tuned_candidates.csv", index=False)
    pd.DataFrame([{"model": r["model"], "fit_seconds": r.get("fit_seconds")}
                  for r in tuned_rows]).to_csv(OUT / "timings_tuned.csv", index=False)
    print(tuned.to_string(index=False))

    from src.config import RULE_CHANGE_NOTE, TIE_BREAK_RULE

    selected, reason = models.select_by_rule(tuned_rows, paired_tuned)
    print(f"\n=== model decision rule ===\n{TIE_BREAK_RULE}\n{RULE_CHANGE_NOTE}")
    print(f"applied: {reason}")
    print(f"selected model: {selected}")
    pipe = rf_pipe if selected == "random_forest_tuned" else lgb_pipe

    joblib.dump({"pipe": pipe, "selected": selected, "best_iter": best_iter,
                 "cv_pr_auc_lightgbm": lgb_cv, "cv_pr_auc_random_forest": rf_cv},
                STATE)
    print(f"frozen model saved to {STATE}")


def stage_evaluation() -> None:
    state = joblib.load(STATE)
    pipe, selected = state["pipe"], state["selected"]
    df = data.clean(data.load_raw())
    train, val, test = data.split(df)

    X_train, y_train = train[feature_columns(train)], train[TARGET].to_numpy()
    print("\n=== out-of-fold probabilities on the training set ===")
    oof = cross_val_predict(pipe, X_train, y_train, cv=models.make_cv(),
                            method="predict_proba", n_jobs=-1)[:, 1]

    threshold, scan = evaluate.best_threshold(y_train, oof)
    scan.to_csv(OUT / "threshold_scan.csv", index=False)
    plot_cost_curve(scan, threshold, FIG / "cost_vs_threshold.png")
    refs = evaluate.reference_costs(y_train)
    (OUT / "threshold_reference_costs.json").write_text(json.dumps(refs, indent=2) + "\n")
    print(f"reference costs on the training set: {refs}")

    sensitivity = []
    for cost_fn in COST_SENSITIVITY:
        t, table = evaluate.best_threshold(y_train, oof, cost_fn=cost_fn, cost_fp=COST_FP)
        row = table.loc[table["threshold"] == t].iloc[0]
        sensitivity.append({
            "cost_per_missed_default": cost_fn, "cost_per_review": COST_FP,
            "best_threshold": t, "expected_cost_units": float(row["cost_units"]),
            "share_reviewed": float(row["share_reviewed"]),
            "recall_at_threshold": float(row["tp"] / max(row["tp"] + row["fn"], 1)),
        })
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT / "threshold_sensitivity.csv", index=False)
    print(sensitivity.round(4).to_string(index=False))
    print(f"cost-optimal threshold {threshold:.2f} at 6:1")

    print("\n=== calibration on the validation set ===")
    X_val = val[feature_columns(val)]
    val_proba = pipe.predict_proba(X_val)[:, 1]
    calib = evaluate.calibration_decision(val_proba, val[TARGET].to_numpy())
    curves = {"uncalibrated": evaluate.reliability(calib["check_proba"], calib["check_y"])}
    if calib["use_calibration"]:
        curves["isotonic, out of sample"] = evaluate.reliability(
            calib["isotonic_check"].predict(calib["check_proba"]), calib["check_y"])
    plot_reliability(curves, FIG / "reliability_diagram.png")
    (OUT / "calibration.json").write_text(json.dumps(
        {k: v for k, v in calib.items()
         if isinstance(v, (int, float, bool, str, type(None)))}, indent=2), encoding="utf-8")
    print(f"Brier on the held-out half of validation: uncalibrated "
          f"{calib['brier_uncalibrated']:.4f} | isotonic {calib['brier_isotonic']:.4f} | "
          f"gain {calib['brier_gain_out_of_sample']:.4f} | use calibration: "
          f"{calib['use_calibration']} (fitted on {calib['fit_rows']}, scored on "
          f"{calib['check_rows']})")

    print("\n=== segment error analysis on out-of-fold training predictions ===")
    oof_frame = train.copy()
    # PAY_0 bands, labelled by what the dataset's description says each code means. The description
    # defines -1 as paid in full and 1-9 as a payment delay in months; it does not define -2 or 0, so
    # those two are named as undefined rather than given an invented meaning.
    oof_frame["pay0_band"] = pd.cut(
        oof_frame["PAY_0"], bins=[-3, -1, 0, 2, 9],
        labels=["paid in full or -2 (undefined)", "0 (undefined: not a delay)",
                "1-2 months late", "3+ months late"])
    segments = pd.concat([
        evaluate.segment_analysis(oof_frame, oof, threshold, "EDUCATION"),
        evaluate.segment_analysis(oof_frame, oof, threshold, AGE_BAND),
        evaluate.segment_analysis(oof_frame, oof, threshold, "pay0_band"),
    ], ignore_index=True)
    segments.to_csv(OUT / "segment_errors.csv", index=False)
    print(segments.round(3).to_string(index=False))

    print("\n=== the test set, opened once ===")
    X_test = test[feature_columns(test)]
    test_proba = pipe.predict_proba(X_test)[:, 1]
    if calib["use_calibration"]:
        test_proba = calib["isotonic"].predict(test_proba)
    y_test = test[TARGET].to_numpy()
    metrics = evaluate.test_metrics(y_test, test_proba, threshold)
    refs_test = evaluate.reference_costs(y_test)
    cost_at_best = evaluate.expected_cost(y_test, test_proba, threshold)
    cost_at_half = evaluate.expected_cost(y_test, test_proba, 0.5)
    (OUT / "test_reference_costs.json").write_text(json.dumps(
        {"reference_costs_test": refs_test, "policy_cost_at_threshold": cost_at_best,
         "policy_cost_at_0_50": cost_at_half,
         "note": "every reference and every policy cost here is computed on the test set, the same rows the policy is scored on"},
        indent=2) + "\n")
    print(f"\nreference costs on the test set: {refs_test}")
    print(f"policy cost at threshold {threshold:.2f}: {cost_at_best['cost_units']:.0f} units "
          f"({cost_at_best['cost_per_account']:.3f} per account)")
    print(f"policy cost at threshold 0.50: {cost_at_half['cost_units']:.0f} units "
          f"({cost_at_half['cost_per_account']:.3f} per account)")
    metrics.update({"threshold": threshold, "selected_model": selected,
                    "reference_cost_review_nobody_units": refs_test["review_nobody_units"],
                    "reference_cost_review_everybody_units": refs_test["review_everybody_units"],
                    "cost_at_threshold_0_50_units": cost_at_half["cost_units"],
                    "trees_from_early_stopping": state["best_iter"],
                    "calibration_used": calib["use_calibration"],
                    "cv_pr_auc_lightgbm": state["cv_pr_auc_lightgbm"],
                    "cv_pr_auc_random_forest": state["cv_pr_auc_random_forest"]})
    (OUT / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    print("\n=== fairness by SEX and by age band ===")
    fair_parts, gaps = [], []
    for column in (SEX, AGE_BAND):
        table = evaluate.group_table(test, test_proba, threshold, column)
        table.insert(0, "attribute", column)
        fair_parts.append(table)
        gaps.append({"attribute": column, **evaluate.fairness_gaps(table)})
    fairness = pd.concat(fair_parts, ignore_index=True)
    fairness.to_csv(OUT / "fairness_by_group.csv", index=False)
    (OUT / "fairness_gaps.json").write_text(json.dumps(gaps, indent=2) + "\n")
    print(fairness.round(3).to_string(index=False))
    print(json.dumps(gaps, indent=2))

    print("\n=== permutation importance, with a random-noise sanity copy ===")
    perm = evaluate.permutation_table(pipe, X_test, test[TARGET].to_numpy())
    perm.to_csv(OUT / "permutation_importance.csv", index=False)
    print(perm.round(4).to_string(index=False))

    # The noise column is a like-for-like copy: the selected model's own preprocessing and the
    # selected model's own hyperparameters, refitted with one standard-normal column added. The
    # round-9 review caught the earlier version using a fresh 100-tree forest with a different leaf
    # size, which makes the noise column a comparison of two models rather than of one feature.
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance

    rng = np.random.default_rng(SEED)
    prep_sel = pipe.named_steps["prep"]
    X_train_t = prep_sel.transform(train[feature_columns(train)])
    X_test_t = prep_sel.transform(test[feature_columns(test)])
    noise_train = rng.normal(0, 1, (X_train_t.shape[0], 1))
    noise_test = rng.normal(0, 1, (X_test_t.shape[0], 1))
    X_train_n = np.hstack([X_train_t, noise_train])
    X_test_n = np.hstack([X_test_t, noise_test])
    sanity = clone(pipe.named_steps["model"])
    sanity.fit(X_train_n, train[TARGET])
    sanity_result = permutation_importance(
        sanity, X_test_n, test[TARGET].to_numpy(), scoring="average_precision",
        n_repeats=3, random_state=SEED, n_jobs=1)
    names = list(prep_sel.get_feature_names_out()) + ["random_noise"]
    sanity_perm = (pd.DataFrame({"feature": names,
                                 "importance_mean": sanity_result.importances_mean,
                                 "importance_std": sanity_result.importances_std})
                   .sort_values("importance_mean", ascending=False).reset_index(drop=True))
    sanity_perm.to_csv(OUT / "permutation_with_noise.csv", index=False)
    print(sanity_perm.tail(3).round(4).to_string(index=False))

    print("\n=== SHAP ===")
    prep = pipe.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    X_trans = prep.transform(X_test)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    values = explainer.shap_values(X_trans)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(np.ravel(base)[-1])
    expl = shap.Explanation(values=values, base_values=np.full(len(X_trans), base),
                            data=X_trans, feature_names=names)
    shap.plots.bar(expl, show=False)
    plt.savefig(FIG / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    shap.plots.beeswarm(expl, show=False)
    plt.savefig(FIG / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    y_test = test[TARGET].to_numpy()
    raw_proba = pipe.predict_proba(X_test)[:, 1]
    cases = {
        "correct_high_risk": int(np.where((y_test == 1) & (raw_proba >= threshold))[0][
            np.argmax(raw_proba[(y_test == 1) & (raw_proba >= threshold)])]),
        "correct_low_risk": int(np.where((y_test == 0) & (raw_proba < threshold))[0][
            np.argmin(raw_proba[(y_test == 0) & (raw_proba < threshold)])]),
        "false_negative": int(np.where((y_test == 1) & (raw_proba < threshold))[0][
            np.argmax(raw_proba[(y_test == 1) & (raw_proba < threshold)])]),
    }
    written = []
    for label, idx in cases.items():
        shap.plots.waterfall(expl[idx], show=False)
        path = FIG / f"shap_waterfall_{label}_{int(test.iloc[idx][ID])}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        written.append(path.name)
    additivity = float(np.max(np.abs(values.sum(axis=1) + base - raw_proba)))
    (OUT / "shap_additivity.json").write_text(json.dumps({
        "max_abs_gap_in_probability": round(float(additivity), 12), "tolerance": 1e-12, "n_rows_checked": int(len(raw_proba)),
        "base_value_probability": float(base),
        "example_customer": {
            "case": "false_negative",
            "row": int(cases["false_negative"]),
            "shap_sum_plus_base": float(values[cases["false_negative"]].sum() + base),
            "predict_proba": round(float(raw_proba[cases["false_negative"]]), 10),
        },
        "note": "compared against predict_proba of the uncalibrated model"}, indent=2) + "\n")
    print(f"waterfall plots: {written}")
    print(f"SHAP additivity: largest gap {additivity:.2e} over {len(raw_proba)} rows")

    print("\n=== the review list ===")
    review = test[[ID, SEX, AGE_BAND, "LIMIT_BAL", "PAY_0"]].copy()
    review["default_probability"] = test_proba
    review["actual_default"] = y_test
    review = review[review["default_probability"] >= threshold].sort_values(
        "default_probability", ascending=False)
    for column in review.columns:
        if review[column].dtype.kind == "f":
            review[column] = review[column].round(10)
    review.to_csv(OUT / "review_list.csv", index=False)
    print(f"review list: {len(review)} of {len(test)} accounts")


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if stage in ("all", "selection", "compare"):
        stage_compare()
    if stage in ("all", "selection", "tune"):
        stage_tune()
    if stage in ("all", "evaluation"):
        stage_evaluation()
    if stage == "all":
        from src.report_numbers import main as write_reports
        write_reports([])


if __name__ == "__main__":
    main()
