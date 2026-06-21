import pandas as pd

df = pd.read_csv("data/credit_risk_dataset.csv")

print("\nSHAPE")
print(df.shape)

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nHEAD")
print(df.head())

print("\nMISSING VALUES")
print(df.isnull().sum())
