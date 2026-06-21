import pandas as pd

df = pd.read_csv(
    "processed/engineered_credit_risk.csv"
)

print(
    df.columns.tolist()
)