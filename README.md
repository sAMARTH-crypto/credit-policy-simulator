# Credit Risk Policy Simulator

**Choose a loan approval policy by seeing its trade-offs in dollars: approval rate vs. bad loans vs. profit.**

Every lending product team has to decide how many applicants to approve. Approve too few and you lose growth. Approve too many and defaults wipe out the profit. This simulator scores 31,766 real LendingClub loans with an independent risk model and lets you move the approval cutoff and watch the portfolio change.

![Policy simulator](docs/policy.png)

## Results

| | |
|---|---|
| Loans analyzed | **31,766** real LendingClub loans issued in 2018 (**$487M** funded), **25.4%** went bad |
| Model accuracy | **0.719 AUC**, beating LendingClub's own sub-grade (**0.676**) without using the grade or the interest rate |
| Same approval rate, better loans | At the 74% approval rate of a "grades A–C only" policy, the model cuts bad loans from **20.3% to 18.4%** and turns **−$9.4M into +$7.3M** |
| Best policy | Approve the safest **63%**: bad-loan rate **16.1%**, profit **+$7.9M**, versus **−$9.0M** for approving everyone |

Profit assumes 60% of a bad loan's amount is lost and a 4% annual cost of funds. Both can be changed in the sidebar.

## What it does

| Tab | Product question it answers |
|---|---|
| 📊 **Overview** | Can we tell good loans from bad better than the current grading? |
| 🎚️ **Policy simulator** | What approval rate maximizes profit? Live profit curve, comparison with "approve all" and "grades A–C" |
| 🧭 **Who gets approved** | Are declines driven by risk, or by loan purpose or term? |
| 🧮 **Score an applicant** | Enter an application and get the probability it goes bad, expected profit and the decision under your policy |

![Overview](docs/overview.png)

## How it works
* **Model:** gradient boosting (scikit-learn `HistGradientBoostingClassifier`) on 32 application and credit-bureau features
* **Honest evaluation:** every loan is scored out-of-fold (5-fold cross-validation), so the simulator never tests on training data
* **Independent second opinion:** LendingClub's grade and interest rate are excluded, so the model can be compared against them
* **Loan profit:** good loan = lifetime interest − cost of funds; bad loan = −(loss rate × amount)
* **APR:** solved from each loan's amount, term and monthly installment

No API keys, no paid services. Everything runs in the app.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
`build_dataset.py` rebuilds `data/loans.csv` from the source data (needs `pyreadr` and `scipy`).

## Data
LendingClub loans issued in 2018, from the public `lendingclub` dataset in the [`creditmodel`](https://github.com/cran/creditmodel) R package. Loan IDs, job titles, ZIP codes and states were removed.

## Author
**Samarth Yadav**, Product Manager · [LinkedIn](https://www.linkedin.com/in/yadavsamarth98/)
