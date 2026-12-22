"""Fixed settings for RiskLens Credit Default Screener."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

SEED = 42
COST_FN = 6.0
COST_FP = 1.0
COST_SENSITIVITY = (3.0, 6.0, 10.0)
TEST_SIZE = 0.20
VAL_SIZE = 0.10                                                                    
N_FOLDS = 5
TARGET = "default_next_month"
ID = "ID"
SEX = "SEX"
AGE_BAND = "age_band"
AGE_BINS = [0, 29, 39, 49, 200]
AGE_LABELS = ["under 30", "30-39", "40-49", "50+"]
EXCLUDED_FEATURES = ["SEX", "MARRIAGE"]                          
