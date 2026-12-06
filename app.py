"""Credit Risk Policy Simulator – choose a loan approval policy by seeing its trade-offs in dollars.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score

from model import features, new_model

st.set_page_config(page_title="Credit Risk Policy Simulator", page_icon="📈", layout="wide")
DATA = Path(__file__).parent / "data" / "loans.csv"
NAVY, BLUE, TEAL, AMBER, RED, GREY = "#1F3A5F", "#3C7DD9", "#2BA58F", "#E0A030", "#D9534F", "#9AA5B1"

st.markdown("""<style>.block-container{padding-top:2rem;max-width:1200px}
div[data-testid="stMetricValue"]{font-size:1.7rem}</style>""", unsafe_allow_html=True)


def money(x: float, short: bool = True) -> str:
    sign = "−" if x < 0 else ""
    x = abs(x)
    if short and x >= 1e6:
        return f"{sign}${x / 1e6:,.1f}M"
    if short and x >= 1e3:
        return f"{sign}${x / 1e3:,.0f}K"
    return f"{sign}${x:,.0f}"


@st.cache_data(show_spinner=False)
def load() -> pd.DataFrame:
    d = pd.read_csv(DATA)
    d["purpose"] = d["purpose"].str.replace("_", " ").str.capitalize()
    return d


@st.cache_resource(show_spinner="Training the scoring model…")
def scorer(_d: pd.DataFrame):
    return new_model().fit(features(_d), _d["bad"].astype(int))


d = load()
auc_model = roc_auc_score(d["bad"], d["risk"])
auc_grade = roc_auc_score(d["bad"], d["sub_grade"].rank(method="dense"))

with st.sidebar:
    st.markdown("### 📈 Credit Risk Policy Simulator")
    st.caption("Pick a loan approval policy by seeing its trade-offs in dollars, not just in risk scores.")
    st.markdown("**Loan economics**")
    lgd = st.slider("Loss on a bad loan (share of amount)", 20, 90, 60, 5, format="%d%%") / 100
    cof = st.slider("Cost of funds (annual)", 0.0, 8.0, 4.0, 0.5, format="%.1f%%") / 100
    st.divider()
    st.caption("Data: 31,766 LendingClub loans issued in 2018 (public, via the `creditmodel` R package). "
               "Risk scores are out-of-fold: each loan is scored by a model that never saw it. "
               "LendingClub's own grade and interest rate are not used by the model.")

# per-loan profit under the current assumptions
interest = d["installment"] * d["term_months"] - d["loan_amount"]
funding = d["loan_amount"] * cof * d["term_months"] / 12 / 2
d["pnl"] = np.where(d["bad"] == 1, -lgd * d["loan_amount"], interest - funding)

order = np.argsort(d["risk"].values)
cum_pnl = np.cumsum(d["pnl"].values[order])
cum_bad = np.cumsum(d["bad"].values[order])
n = len(d)
rates = np.arange(1, n + 1) / n
best_i = int(np.argmax(cum_pnl))
grade_ac = d["grade"].isin(["A", "B", "C"])


def at(rate: float):
    i = max(int(rate * n) - 1, 0)
    return {"approval": (i + 1) / n, "profit": cum_pnl[i], "bad_rate": cum_bad[i] / (i + 1), "loans": i + 1}


st.title("Credit Risk Policy Simulator")
st.markdown(f"**{n:,} real LendingClub loans** (2018), **{d['bad'].mean():.0%}** of which went bad. "
            "Choose how many applicants to approve and see the effect on defaults and profit.")

tab_over, tab_policy, tab_seg, tab_score = st.tabs(["📊 Overview", "🎚️ Policy simulator", "🧭 Who gets approved", "🧮 Score an applicant"])

# ---------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Loans", f"{n:,}")
    c2.metric("Funded", money(d["loan_amount"].sum()))
    c3.metric("Bad-loan rate", f"{d['bad'].mean():.1%}")
    c4.metric("Model AUC", f"{auc_model:.3f}", f"+{auc_model - auc_grade:.3f} vs LendingClub grade",
              help=f"Out-of-fold AUC. LendingClub's own sub-grade scores {auc_grade:.3f} on the same loans.")
    a, b = st.columns(2)
    with a:
        st.subheader("Bad-loan rate by model risk decile")
        dec = pd.qcut(d["risk"].rank(method="first"), 10, labels=[f"{i}" for i in range(1, 11)])
        g = d.groupby(dec, observed=True)["bad"].mean().reset_index()
        fig = px.bar(g, x="risk", y="bad", text_auto=".0%", color_discrete_sequence=[NAVY])
        fig.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0),
                          xaxis_title="Risk decile (1 = safest 10%)", yaxis=dict(title="Bad-loan rate", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("Bad-loan rate by LendingClub grade")
        g = d.groupby("grade")["bad"].agg(["mean", "size"]).reset_index()
        fig = px.bar(g, x="grade", y="mean", text_auto=".0%", hover_data={"size": True}, color_discrete_sequence=[GREY])
        fig.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="Grade",
                          yaxis=dict(title="Bad-loan rate", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    grade_a, safest = g["mean"].iloc[0], d.loc[dec == "1", "bad"].mean()
    st.info(f"The model's safest 10% of loans go bad only **{safest:.0%}** of the time, versus **{grade_a:.0%}** for LendingClub's "
            f"best grade (A), without using the grade or the interest rate. Better separation means fewer bad loans at the same approval rate.")

# ---------------------------------------------------------------- policy
with tab_policy:
    best = at(rates[best_i])
    approval = st.slider("Approve the safest … of applicants", 10, 100, int(round(best["approval"] * 100)), 1, format="%d%%") / 100
    cur, everyone = at(approval), at(1.0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Approved loans", f"{cur['loans']:,}", f"{cur['approval']:.0%} approval rate", delta_color="off", delta_arrow="off")
    c2.metric("Bad-loan rate", f"{cur['bad_rate']:.1%}", f"{cur['bad_rate'] - everyone['bad_rate']:+.1%} vs approve all", delta_color="inverse")
    c3.metric("Portfolio profit", money(cur["profit"]), f"{money(cur['profit'] - everyone['profit'])} vs approve all")
    c4.metric("Profit-maximizing approval", f"{best['approval']:.0%}", f"earns {money(best['profit'])}", delta_color="off", delta_arrow="off")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rates, y=cum_pnl, name="Profit (model policy)", line=dict(color=NAVY, width=3)))
    g_rate, g_profit = grade_ac.mean(), d.loc[grade_ac, "pnl"].sum()
    fig.add_trace(go.Scatter(x=[g_rate], y=[g_profit], mode="markers+text", name="Grades A–C only",
                             marker=dict(color=RED, size=12, symbol="diamond"), text=["Grades A–C"], textposition="bottom center"))
    fig.add_trace(go.Scatter(x=[approval], y=[cur["profit"]], mode="markers", name="Your policy",
                             marker=dict(color=AMBER, size=14, line=dict(color="white", width=2))))
    fig.add_vline(x=best["approval"], line=dict(color=TEAL, dash="dash"), annotation_text="Max profit")
    fig.add_hline(y=0, line=dict(color=GREY, width=1))
    fig.update_layout(height=420, margin=dict(l=0, r=10, t=30, b=0), legend=dict(orientation="h", y=-0.18),
                      xaxis=dict(title="Approval rate (safest applicants first)", tickformat=".0%"),
                      yaxis=dict(title="Portfolio profit", tickprefix="$"))
    st.plotly_chart(fig, width="stretch")

    same = at(g_rate)
    table = pd.DataFrame([
        ["Approve everyone", everyone["approval"], everyone["bad_rate"], everyone["profit"]],
        ["Grades A–C only (LendingClub)", g_rate, d.loc[grade_ac, "bad"].mean(), g_profit],
        ["Model, same approval rate as A–C", same["approval"], same["bad_rate"], same["profit"]],
        ["Model, profit-maximizing", best["approval"], best["bad_rate"], best["profit"]],
        ["Your policy", cur["approval"], cur["bad_rate"], cur["profit"]],
    ], columns=["Policy", "Approval rate", "Bad-loan rate", "Profit"])
    table["Profit"] = table["Profit"].map(money)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Approval rate": st.column_config.NumberColumn(format="percent"),
        "Bad-loan rate": st.column_config.NumberColumn(format="percent")})
    st.success(f"**Recommendation:** approve the safest **{best['approval']:.0%}** of applicants. At the same approval rate as an "
               f"A–C grade policy, the model cuts the bad-loan rate from **{d.loc[grade_ac, 'bad'].mean():.1%}** to **{same['bad_rate']:.1%}** "
               f"and turns **{money(g_profit)}** into **{money(same['profit'])}**.")

# ---------------------------------------------------------------- segments
with tab_seg:
    cutoff = np.sort(d["risk"].values)[cur["loans"] - 1]
    d["approved"] = d["risk"] <= cutoff
    st.caption(f"Under your current policy (approve the safest {approval:.0%}). Check that declines are driven by risk, not by one group of borrowers.")
    a, b = st.columns(2)
    with a:
        st.subheader("Approval rate by loan purpose")
        g = d.groupby("purpose").agg(approval=("approved", "mean"), loans=("approved", "size"), bad=("bad", "mean"))
        g = g[g["loans"] >= 150].sort_values("approval").reset_index()
        fig = px.bar(g, x="approval", y="purpose", orientation="h", text_auto=".0%", hover_data={"loans": True, "bad": ":.0%"},
                     color_discrete_sequence=[BLUE])
        fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis=dict(title="Approval rate", tickformat=".0%"), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("Approval rate by term and grade")
        g = d.groupby(["grade", "term"])["approved"].mean().reset_index()
        fig = px.bar(g, x="grade", y="approved", color="term", barmode="group", text_auto=".0%",
                     color_discrete_sequence=[NAVY, AMBER])
        fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="LendingClub grade",
                          yaxis=dict(title="Approval rate", tickformat=".0%"), legend_title=None)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- applicant
with tab_score:
    st.caption("Enter an application. The model scores it and applies your current policy.")
    model = scorer(d)
    base = d.median(numeric_only=True)
    with st.form("applicant"):
        a, b, c = st.columns(3)
        amount = a.number_input("Loan amount ($)", 1000, 40000, 15000, 500)
        term = a.selectbox("Term", ["36 months", "60 months"])
        purpose = a.selectbox("Purpose", sorted(d["purpose"].unique()), index=sorted(d["purpose"].unique()).index("Debt consolidation"))
        income = b.number_input("Annual income ($)", 10000, 500000, 65000, 5000)
        dti = b.slider("Debt-to-income ratio (%)", 0, 50, 18)
        emp = b.selectbox("Employment length", ["< 1 year", "1 year", "2 years", "3 years", "5 years", "10+ years"], index=5)
        util = c.slider("Credit card utilization (%)", 0, 100, 55)
        inq = c.slider("Credit inquiries, last 12 months", 0, 15, 2)
        late = c.slider("90+ day late payments, last 24 months", 0, 5, 0)
        go_btn = st.form_submit_button("Score application", type="primary")
    months = int(term.split()[0])
    rate = d.loc[d["term_months"] == months, "int_rate"].median() / 12
    payment = amount * rate / (1 - (1 + rate) ** -months)
    row = base.copy()
    row.update({"loan_amount": amount, "installment": payment, "term_months": months, "annual_inc": income, "dti": dti,
                "bc_util": util, "all_util": util, "inq_last_12m": inq, "num_tl_90g_dpd_24m": late})
    app_df = pd.DataFrame([row])
    app_df["purpose"] = purpose.lower().replace(" ", "_")
    app_df["emp_length"] = emp
    raw_purpose = pd.read_csv(DATA, usecols=["purpose"])["purpose"]
    X = features(pd.concat([app_df, d.assign(purpose=raw_purpose)[app_df.columns]], ignore_index=True)).iloc[[0]]
    risk = float(model.predict_proba(X)[0, 1])
    pct = (d["risk"] < risk).mean()
    decision = risk <= cutoff
    exp_profit = (1 - risk) * (payment * months - amount - amount * cof * months / 24) - risk * lgd * amount
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability the loan goes bad", f"{risk:.0%}")
    c2.metric("Riskier than", f"{pct:.0%} of past loans")
    c3.metric("Expected profit on this loan", money(exp_profit, short=False))
    if decision:
        st.success(f"**Approve.** This applicant is inside your policy (safest {approval:.0%}).")
    else:
        st.error(f"**Decline or refer to manual review.** This applicant is outside your policy (safest {approval:.0%}).")

st.divider()
st.caption("Built by Samarth Yadav · Python, scikit-learn, Streamlit · Data: LendingClub loans (2018) via the creditmodel R package")
