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


def compare(train: pd.DataFrame, weighted: bool = False,
            only: list[str] | None = None) -> list[dict]:
    cv = make_cv()
    X, y = train[feature_columns(train)], train[TARGET]
    rows = []
    for name, pipe in candidates(train, weighted).items():
        if only is not None and name not in only:
            continue
        start = time.perf_counter()
        pr = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        roc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "model": name,
                "treatment": "class_weight" if weighted else "none",
                "pr_auc_mean": float(pr.mean()), "pr_auc_std": float(pr.std()),
                "roc_auc_mean": float(roc.mean()), "roc_auc_std": float(roc.std()),
                "fit_seconds": elapsed, "fold_pr_auc": list(np.round(pr, 4)),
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
        start = time.perf_counter()
        pr = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        roc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "model": name, "treatment": "oversample_in_fold",
                "pr_auc_mean": float(pr.mean()), "pr_auc_std": float(pr.std()),
                "roc_auc_mean": float(roc.mean()), "roc_auc_std": float(roc.std()),
                "fit_seconds": elapsed, "fold_pr_auc": list(np.round(pr, 4)),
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


def tune_lightgbm(train: pd.DataFrame) -> tuple[dict, float]:
    X, y = train[feature_columns(train)], train[TARGET]
    pipe = candidates(train)["lightgbm"]
    space = {
        "model__n_estimators": [200, 300, 400, 600],
        "model__num_leaves": [15, 31, 63],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__min_child_samples": [10, 20, 40],
        "model__subsample": [0.7, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.9, 1.0],
    }
    search = RandomizedSearchCV(
        pipe, space, n_iter=12, scoring="average_precision", cv=make_cv(),
        random_state=SEED, n_jobs=1, refit=False,
    )
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"best lightgbm params {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_)


def tune_random_forest(train: pd.DataFrame, n_iter: int = 3):
    X, y = train[feature_columns(train)], train[TARGET]
    pipe = candidates(train)["random_forest"]
    space = {
        "model__n_estimators": [80],
        "model__max_depth": [None, 8, 14],
        "model__min_samples_leaf": [1, 5, 20],
        "model__max_features": ["sqrt", 0.5],
    }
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
