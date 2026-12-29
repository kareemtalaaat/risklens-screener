"""Load, document and split the UCI credit card default file. SEX and MARRIAGE are kept beside every split for the fairness check and are never model features. See PLAN.md for why."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (AGE_BAND, AGE_BINS, AGE_LABELS, DATA, EXCLUDED_FEATURES, ID,
                        SEED, TARGET, TEST_SIZE, VAL_SIZE)

RAW_TARGET = "default payment next month"


def load_raw() -> pd.DataFrame:
    """The file has a two-row header; row 1 holds the real column names."""
    df = pd.read_excel(DATA / "credit_default.xls", header=1)
    print(f"shape {df.shape}")
    print(f"columns {df.columns.tolist()}")
    df = df.rename(columns={RAW_TARGET: TARGET})
    print(f"default rate {df[TARGET].mean():.4%}")
    print(f"dtypes\n{df.dtypes.value_counts().to_string()}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Documented code handling, then the age band used for fairness only."""
    df = df.copy()
    # Only 1-4 are documented for EDUCATION. Codes 5 and 6 appear in the file and in many copies of
    # the dataset but the UCI description does not define them, so they are flagged here rather than
    # counted as documented levels (round-9 review).
    undocumented = {
        "EDUCATION": sorted(set(df["EDUCATION"].unique()) - {1, 2, 3, 4}),
        "MARRIAGE": sorted(set(df["MARRIAGE"].unique()) - {1, 2, 3}),
    }
    # The repayment-status columns document -1 (paid in full) and 1-9 (months of delay). -2 and 0
    # appear in the data and are not defined; they are audited here so nothing downstream has to
    # invent a meaning for them.
    for column in ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        documented = {-1} | set(range(1, 10))  # -1 paid in full, 1-9 months of delay; 0 is undefined
        undocumented[column] = sorted(set(df[column].unique()) - documented)
    print(f"undocumented codes found: {undocumented}")
                                                                                          
    df.loc[df["EDUCATION"] == 0, "EDUCATION"] = 4
    df[AGE_BAND] = pd.cut(df["AGE"], bins=AGE_BINS, labels=AGE_LABELS, right=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c not in {ID, TARGET, AGE_BAND, *EXCLUDED_FEATURES}]
    assert "SEX" not in cols and "MARRIAGE" not in cols
    return cols


def split(df: pd.DataFrame):
    """One stratified 80/20 split, then a stratified validation slice of the training part."""
    train_all, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    train, val = train_test_split(
        train_all, test_size=VAL_SIZE, stratify=train_all[TARGET], random_state=SEED
    )
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5s} n={len(part):6,} default rate={part[TARGET].mean():.4%}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    frame = clean(load_raw())
    print(f"features ({len(feature_columns(frame))}): {feature_columns(frame)}")
    split(frame)
