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

# The model decision rule, written once and quoted from here by PLAN.md, the report and the code.
# The brief requires it to be fixed before the final comparison results are seen.
TIE_BREAK_RULE = (
    "Rank the tuned candidates by mean cross-validated PR-AUC. If the leader's lead over the next "
    "candidate is no larger than the standard deviation of the fold-by-fold PR-AUC differences "
    "between those two, they are tied on ranking and the decision goes to the second criterion: the "
    "lower expected cost on out-of-fold predictions at that model's own cost-minimising threshold, "
    "which is the decision the lender actually takes. If the two are within 1 unit of expected cost, "
    "the third criterion is the lower fit time, because a cheaper model that costs the same is the "
    "better operational choice. If all three agree, the tie goes to the tree model, because the brief "
    "asks for SHAP on a tree model and a tree needs no scaling assumption."
)
# The rule above replaced an earlier one that stopped at "a tie goes to the tree model". That rule
# could not separate two tree candidates, which the round-8 review named. The change is recorded here
# and quoted in the report, so the history is stated rather than hidden.
RULE_CHANGED_ON = "2026-12-29"
RULE_CHANGE_NOTE = (
    "The rule was changed on 29 December 2026, after the round-8 review pointed out that a rule "
    "ending in 'a tie goes to the tree model' cannot separate two tree candidates. The earlier rule "
    "had one criterion and one final tie-break; this one adds expected cost and then fit time before "
    "that final tie-break, and it was written down before the run that applies it. Nothing in the "
    "results was re-picked by hand: the run applies the rule as written and prints which criterion "
    "decided."
)
TREE_MODEL = "random_forest_tuned"
