import pandas as pd

print("Loading Dataset...")

df = pd.read_csv(
    "processed/clean_credit_risk.csv"
)

# Income-to-Loan Ratio
df["IncomeToLoanRatio"] = (
    df["person_income"] /
    (df["loan_amnt"] + 1)
)

# Employment Stability
df["EmploymentStability"] = (
    df["person_emp_length"] /
    (df["person_age"] + 1)
)

# Credit Experience Ratio
df["CreditExperienceRatio"] = (
    df["cb_person_cred_hist_length"] /
    (df["person_age"] + 1)
)

# Debt Burden Score
df["DebtBurdenScore"] = (
    df["loan_percent_income"] *
    100
)

# Previous Default Flag
df["PreviousDefaultFlag"] = (
    df["cb_person_default_on_file"]
    .map({
        "N": 0,
        "Y": 1
    })
)

# High Interest Loan Flag
df["HighInterestLoan"] = (
    df["loan_int_rate"] > 15
).astype(int)

print("\nSaved:")
print(
    "processed/engineered_credit_risk.csv"
)

df.to_csv(
    "processed/engineered_credit_risk.csv",
    index=False
)

print("\nShape:")
print(df.shape)
