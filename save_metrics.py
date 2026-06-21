import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from sklearn.model_selection import train_test_split

model = joblib.load(
    "models/finsight_xgb.pkl"
)

df = pd.read_csv(
    "processed/engineered_credit_risk.csv"
)

X = df.drop(
    columns=["target"]
)

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_prob)
}

joblib.dump(
    metrics,
    "models/model_metrics.pkl"
)

print(metrics)

feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    model.named_steps["model"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=False
    )
)

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nTop Features")
print(
    importance_df.head(20)
)

fpr, tpr, _ = roc_curve(
    y_test,
    y_prob
)

roc_df = pd.DataFrame({
    "fpr": fpr,
    "tpr": tpr
})

roc_df.to_csv(
    "models/roc_curve.csv",
    index=False
)
