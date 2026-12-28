"""Candidate models, imbalance treatments and tuning, all inside the pipeline. Every scaler, encoder, oversampler and model lives inside one pipeline, so cross-validation refits all of them on the training rows of each fold."""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID, N_FOLDS, SEED, TARGET
from src.data import feature_columns

CATEGORICAL = ["EDUCATION"]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(df) if c not in CATEGORICAL]


def preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")),
         ("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )
    return ColumnTransformer(
        [("num", numeric, numeric_columns(df)), ("cat", categorical, CATEGORICAL)]
    )


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def _model(kind: str, weighted: bool, seed: int = SEED):
    cw = "balanced" if weighted else None
    if kind == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.9, random_state=seed, verbose=-1,
            scale_pos_weight=(1 if not weighted else 4.0),
        )
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=80, min_samples_leaf=20, max_depth=14, class_weight=cw,
            random_state=seed, n_jobs=2,
        )
    if kind == "logistic":
        return LogisticRegression(max_iter=3000, class_weight=cw, random_state=seed)
    raise ValueError(kind)


def candidates(df: pd.DataFrame, weighted: bool = False) -> dict:
    prep = preprocessor(df)
    return {
        "baseline_prior": Pipeline(
            [("prep", prep), ("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic": Pipeline([("prep", preprocessor(df)), ("model", _model("logistic", weighted))]),
        "random_forest": Pipeline(
            [("prep", preprocessor(df)), ("model", _model("random_forest", weighted))]
        ),
        "lightgbm": Pipeline(
            [("prep", preprocessor(df)), ("model", _model("lightgbm", weighted))]
        ),
    }


def _cv_scores(pipe, X: pd.DataFrame, y: pd.Series, cv) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One pass over the folds: per-fold PR-AUC and ROC-AUC, the out-of-fold probabilities and the
    fit time. One fit per fold instead of three, so the comparison and the cost columns come from
    the same predictions and the run stays inside the brief's time budget."""
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, roc_auc_score

    pr, roc = [], []
    oof = np.zeros(len(y))
    start = time.perf_counter()
    for train_idx, test_idx in cv.split(X, y):
        fold = clone(pipe)
        fold.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = fold.predict_proba(X.iloc[test_idx])[:, 1]
        oof[test_idx] = proba
        pr.append(average_precision_score(y.iloc[test_idx], proba))
        roc.append(roc_auc_score(y.iloc[test_idx], proba))
    return np.array(pr), np.array(roc), oof, time.perf_counter() - start


def evaluate_pipe(pipe, train: pd.DataFrame) -> dict:
    """One pass over the folds for a configured pipeline: per-fold PR-AUC, out-of-fold cost at its
    own best threshold, and the fit time. Everything the decision rule needs about a candidate."""
    X, y = train[feature_columns(train)], train[TARGET]
    pr, _, oof, elapsed = _cv_scores(pipe, X, y, make_cv())
    return {"fold_pr_auc": list(np.round(pr, 4)), "cv_pr_auc": float(pr.mean()),
            "fit_seconds": float(elapsed), **_cost_columns(y, oof)}


def fold_pr_auc(pipe, train: pd.DataFrame) -> np.ndarray:
    """Per-fold PR-AUC for one configured pipeline, on the same folds as everything else."""
    X, y = train[feature_columns(train)], train[TARGET]
    pr, _, _, _ = _cv_scores(pipe, X, y, make_cv())
    return pr


def _cost_columns(y: pd.Series, oof: np.ndarray) -> dict:
    """The candidate's own cost-minimising threshold and what it costs there, on out-of-fold
    training predictions only."""
    from src import evaluate

    threshold, _ = evaluate.best_threshold(y.to_numpy(), oof)
    cost = evaluate.expected_cost(y.to_numpy(), oof, threshold)
    return {"oof_cost_threshold": float(threshold),
            "oof_expected_cost_units": cost["cost_units"],
            "oof_cost_per_account": cost["cost_per_account"],
            "oof_share_reviewed": cost["share_reviewed"]}


def select_by_rule(rows: list[dict], paired: pd.DataFrame) -> tuple[str, str]:
    """Apply TIE_BREAK_RULE exactly as written, using the paired spread for the two candidates
    actually being compared rather than the widest spread anywhere in the table."""
    from src.config import TIE_BREAK_RULE, TREE_MODEL

    ranked = sorted(rows, key=lambda r: -float(r["cv_pr_auc"]))
    top = ranked[0]
    rest = [r for r in ranked if r["model"] != top["model"]]
    if not rest:
        return top["model"], "only one candidate was scored"
    second = rest[0]
    pair = paired[
        ((paired["model_a"] == top["model"]) & (paired["model_b"] == second["model"]))
        | ((paired["model_a"] == second["model"]) & (paired["model_b"] == top["model"]))
    ]
    if not len(pair):
        raise ValueError(
            f"no paired fold comparison for {top['model']} and {second['model']}: the rule cannot "
            "be applied without the fold-by-fold spread of their difference"
        )
    spread = float(pair["std_fold_difference"].iloc[0])
    gap = float(top["cv_pr_auc"]) - float(second["cv_pr_auc"])
    if not (np.isfinite(spread) and gap <= spread):
        return top["model"], (
            f"{top['model']} leads {second['model']} by {gap:.4f}, wider than the paired fold spread "
            f"of {spread:.4f}, so the ranking decides and no tie-break is needed"
        )

    # Tied on ranking: expected cost decides, then fit time, then the tree model as a last resort.
    tied = [top, second]
    cost = {r["model"]: float(r.get("oof_expected_cost_units", float("nan"))) for r in tied}
    if all(np.isfinite(v) for v in cost.values()):
        cheaper = min(tied, key=lambda r: cost[r["model"]])
        dearer = [r for r in tied if r["model"] != cheaper["model"]][0]
        if abs(cost[cheaper["model"]] - cost[dearer["model"]]) > 1.0:
            return cheaper["model"], (
                f"{top['model']} and {second['model']} are tied on ranking ({gap:.4f} inside the "
                f"paired spread of {spread:.4f}); expected cost separates them: "
                f"{cost[cheaper['model']]:,.0f} against {cost[dearer['model']]:,.0f} units, so "
                f"{cheaper['model']} wins on the second criterion"
            )
    fit = {r["model"]: float(r.get("fit_seconds", float("nan"))) for r in tied}
    if all(np.isfinite(v) for v in fit.values()):
        faster = min(tied, key=lambda r: fit[r["model"]])
        slower = [r for r in tied if r["model"] != faster["model"]][0]
        if fit[slower["model"]] - fit[faster["model"]] > 0.5:
            return faster["model"], (
                f"{top['model']} and {second['model']} are tied on ranking and within 1 unit of "
                f"expected cost; fit time separates them: {fit[faster['model']]:.1f}s against "
                f"{fit[slower['model']]:.1f}s, so {faster['model']} wins on the third criterion"
            )
    tree = next((r for r in ranked if r["model"] == TREE_MODEL), None)
    if tree is not None and tree["model"] in (top["model"], second["model"]):
        return TREE_MODEL, (
            f"{top['model']} and {second['model']} are tied on ranking, within 1 unit of expected "
            f"cost and within half a second of fit time; the rule's last criterion sends it to the "
            f"tree model, {TREE_MODEL}"
        )
    return top["model"], (
        f"{top['model']} and {second['model']} are tied on ranking, cost and fit time, and neither is "
        f"the tree candidate, so the higher score stands"
    )


def compare(train: pd.DataFrame, weighted: bool = False,
            only: list[str] | None = None) -> list[dict]:
    cv = make_cv()
    X, y = train[feature_columns(train)], train[TARGET]
    rows = []
    for name, pipe in candidates(train, weighted).items():
        if only is not None and name not in only:
            continue
        pr, roc, oof, elapsed = _cv_scores(pipe, X, y, cv)
        rows.append(
            {
                "model": name,
                "treatment": "class_weight" if weighted else "none",
                "pr_auc_mean": float(pr.mean()), "pr_auc_std": float(pr.std()),
                "roc_auc_mean": float(roc.mean()), "roc_auc_std": float(roc.std()),
                "fit_seconds": elapsed, "fold_pr_auc": list(np.round(pr, 4)),
                **_cost_columns(y, oof),
            }
        )
        print(f"{name:15s} PR-AUC {pr.mean():.4f} +/- {pr.std():.4f} | "
              f"ROC-AUC {roc.mean():.4f} +/- {roc.std():.4f} | {elapsed:.1f}s")
    return rows


def oversampled_candidates(df: pd.DataFrame) -> dict:
    """The strongest family with in-fold random oversampling."""
    prep = preprocessor(df)
    return {
        "logistic_oversampled": ImbPipeline(
            [("prep", prep), ("sampler", RandomOverSampler(random_state=SEED)),
             ("model", _model("logistic", False))]
        ),
        "random_forest_oversampled": ImbPipeline(
            [("prep", preprocessor(df)), ("sampler", RandomOverSampler(random_state=SEED)),
             ("model", _model("random_forest", False))]
        ),
        "lightgbm_oversampled": ImbPipeline(
            [("prep", preprocessor(df)), ("sampler", RandomOverSampler(random_state=SEED)),
             ("model", _model("lightgbm", False))]
        ),
    }


def compare_oversampled(train: pd.DataFrame, only: list[str] | None = None) -> list[dict]:
    cv = make_cv()
    X, y = train[feature_columns(train)], train[TARGET]
    rows = []
    for name, pipe in oversampled_candidates(train).items():
        if only is not None and not any(name.startswith(o) for o in only):
            continue
        pr, roc, oof, elapsed = _cv_scores(pipe, X, y, cv)
        rows.append(
            {
                "model": name, "treatment": "oversample_in_fold",
                "pr_auc_mean": float(pr.mean()), "pr_auc_std": float(pr.std()),
                "roc_auc_mean": float(roc.mean()), "roc_auc_std": float(roc.std()),
                "fit_seconds": elapsed, "fold_pr_auc": list(np.round(pr, 4)),
                **_cost_columns(y, oof),
            }
        )
        print(f"{name:26s} PR-AUC {pr.mean():.4f} +/- {pr.std():.4f} | "
              f"ROC-AUC {roc.mean():.4f} +/- {roc.std():.4f} | {elapsed:.1f}s")
    return rows


def paired_comparison(rows: list[dict], names: list[str]) -> pd.DataFrame:
    by_model = {r["model"]: np.array(r["fold_pr_auc"], dtype=float) for r in rows}
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = by_model[names[i]], by_model[names[j]]
            diff = a - b
            out.append(
                {
                    "model_a": names[i], "model_b": names[j],
                    "mean_pr_auc_a": float(a.mean()), "mean_pr_auc_b": float(b.mean()),
                    "mean_fold_difference": float(diff.mean()),
                    "std_fold_difference": float(diff.std(ddof=1)),
                    "min_fold_difference": float(diff.min()),
                    "max_fold_difference": float(diff.max()),
                    "all_folds_favour_a": bool((diff > 0).all()),
                    "looks_like_noise": bool(abs(diff.mean()) < diff.std(ddof=1)),
                }
            )
    return pd.DataFrame(out)


LGB_SPACE = {
    "model__n_estimators": [200, 300, 400, 600],
    "model__num_leaves": [15, 31, 63],
    "model__learning_rate": [0.02, 0.05, 0.1],
    "model__min_child_samples": [10, 20, 40],
    "model__subsample": [0.7, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.9, 1.0],
}
RF_SPACE = {
    "model__n_estimators": [80],
    "model__max_depth": [None, 8, 14],
    "model__min_samples_leaf": [1, 5, 20],
    "model__max_features": ["sqrt", 0.5],
}
LGB_N_ITER = 12
RF_N_ITER = 3


def tune_lightgbm(train: pd.DataFrame) -> tuple[dict, float]:
    X, y = train[feature_columns(train)], train[TARGET]
    pipe = candidates(train)["lightgbm"]
    space = LGB_SPACE
    search = RandomizedSearchCV(
        pipe, space, n_iter=LGB_N_ITER, scoring="average_precision", cv=make_cv(),
        random_state=SEED, n_jobs=1, refit=False,
    )
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"best lightgbm params {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_)


def tune_random_forest(train: pd.DataFrame, n_iter: int = RF_N_ITER):
    X, y = train[feature_columns(train)], train[TARGET]
    pipe = candidates(train)["random_forest"]
    space = RF_SPACE
    search = RandomizedSearchCV(
        pipe, space, n_iter=n_iter, scoring="average_precision", cv=make_cv(),
        random_state=SEED, n_jobs=-1, refit=True,
    )
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"best random forest params {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_), search.best_estimator_


def fit_with_early_stopping(train: pd.DataFrame, val: pd.DataFrame, params: dict):
    X_tr, y_tr = train[feature_columns(train)], train[TARGET]
    X_val, y_val = val[feature_columns(val)], val[TARGET]
    # The preprocessor is fitted on the training rows only, and the validation rows are passed
    # through transform. Fitting it again on the validation rows would leak their distributions
    # (and, for the target encoder, their labels) into the early-stopping decision.
    prep = preprocessor(train)
    X_tr_t = prep.fit_transform(X_tr)
    X_val_t = prep.transform(X_val)
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=params.get("learning_rate", 0.05),
        num_leaves=params.get("num_leaves", 31),
        min_child_samples=params.get("min_child_samples", 20),
        subsample=params.get("subsample", 0.9), subsample_freq=1,
        colsample_bytree=params.get("colsample_bytree", 0.9),
        random_state=SEED, verbose=-1,
    )
    model.fit(
        X_tr_t, y_tr,
        eval_set=[(X_val_t, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    pipe = Pipeline([("prep", prep), ("model", model)])
    best_iter = int(pipe.named_steps["model"].best_iteration_ or 0)
    print(f"early stopping picked {best_iter} trees on the validation set")
    return pipe, best_iter
