"""Shared model definition for the Credit Risk Policy Simulator."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

NUMERIC = [
    "loan_amount", "installment", "term_months", "annual_inc", "dti", "all_util", "bc_util", "bc_open_to_buy",
    "avg_cur_bal", "tot_cur_bal", "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit", "revol_bal",
    "inq_last_12m", "acc_open_past_24mths", "mort_acc", "num_tl_90g_dpd_24m", "pct_tl_nvr_dlq",
    "percent_bc_gt_75", "mo_sin_old_rev_tl_op", "mo_sin_old_il_acct", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
    "num_rev_accts", "num_il_tl", "total_acc", "max_bal_bc", "total_cu_tl", "total_il_high_credit_limit",
]
CATEGORICAL = ["purpose", "emp_length"]
# LendingClub's own grade and interest rate are deliberately left out, so the model is an
# independent second opinion that can be compared against the grade.


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    for c in CATEGORICAL:
        X[c] = df[c].astype(str).astype("category")
    return X


def new_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=5,
                                          categorical_features="from_dtype", random_state=42)
