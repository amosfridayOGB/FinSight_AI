import pandas as pd

print("Loading Dataset...")

df = pd.read_csv(
    "data/credit_risk_dataset.csv"
)

print("\nOriginal Shape:")
print(df.shape)

# Fill missing employment length
df["person_emp_length"] = (
    df["person_emp_length"]
    .fillna(
        df["person_emp_length"].median()
    )
)

# Fill missing interest rate
df["loan_int_rate"] = (
    df["loan_int_rate"]
    .fillna(
        df["loan_int_rate"].median()
    )
)

# Rename target
df = df.rename(
    columns={
        "loan_status": "target"
    }
)

print("\nClean Shape:")
print(df.shape)

print("\nTarget Distribution:")
print(
    df["target"]
    .value_counts()
)

df.to_csv(
    "processed/clean_credit_risk.csv",
    index=False
)

print("\nSaved:")
print(
    "processed/clean_credit_risk.csv"
)
