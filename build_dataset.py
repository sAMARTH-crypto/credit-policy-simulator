"""Build data/loans.csv from the LendingClub data in the `creditmodel` R package.

Source: https://github.com/cran/creditmodel/blob/master/data/lendingclub.rda
Needs:  pip install pyreadr scipy
Adds the loan APR (solved from amount, term and installment) and an out-of-fold
risk score for every loan, so the app opens instantly.
"""
import numpy as np
import pandas as pd
import pyreadr
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from model import features, new_model


def apr(principal: float, payment: float, months: int) -> float:
    f = lambda r: principal * r / (1 - (1 + r) ** -months) - payment
    return brentq(f, 1e-6, 0.1) * 12


if __name__ == "__main__":
    raw = list(pyreadr.read_r("lendingclub.rda").values())[0]
    d = raw.drop(columns=["id", "emp_title", "zip_code", "addr_state", "grade.1"], errors="ignore").copy()
    d["term_months"] = d["term"].str.extract(r"(\d+)").astype(int)
    d = d.rename(columns={"funded_amnt_inv": "loan_amount", "loan_status": "bad"})
    d["int_rate"] = [apr(p, a, n) for p, a, n in zip(d["loan_amount"], d["installment"], d["term_months"])]
    d["issue_month"] = pd.to_datetime(d["issue_d"].astype(str), errors="coerce").dt.strftime("%Y-%m")
    y = d["bad"].astype(int)
    d["risk"] = cross_val_predict(new_model(), features(d), y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    print("Model AUC:", round(roc_auc_score(y, d["risk"]), 3),
          "| LendingClub sub-grade AUC:", round(roc_auc_score(y, d["sub_grade"].astype(str).rank(method="dense")), 3))
    keep = ["issue_month", "grade", "sub_grade", "purpose", "term", "term_months", "emp_length", "loan_amount",
            "installment", "int_rate", "bad", "risk"] + [c for c in features(d).columns if c not in
            {"loan_amount", "installment", "term_months", "purpose", "emp_length"}]
    d[keep].to_csv("data/loans.csv", index=False)
    print(f"Saved {len(d):,} loans")
