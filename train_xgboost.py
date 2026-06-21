import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

print("Loading Dataset...")

df = pd.read_csv(
    "processed/engineered_credit_risk.csv"
)

print("\nDataset Shape:")
print(df.shape)

X = df.drop(
    columns=["target"]
)

y = df["target"]

categorical_features = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

numeric_transformer = Pipeline(
    steps=[
        ("imputer",
         SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer",
         SimpleImputer(strategy="most_frequent")),
        ("onehot",
         OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numerical_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scale_weight = (
    y_train.value_counts()[0]
    /
    y_train.value_counts()[1]
)

print("\nScale Weight:")
print(scale_weight)

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    random_state=42,
    eval_metric="logloss"
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

print("\nTraining XGBoost...")

pipeline.fit(
    X_train,
    y_train
)

y_pred = pipeline.predict(X_test)

y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\nMODEL PERFORMANCE")
print("-" * 50)

print(
    "Accuracy  :",
    round(
        accuracy_score(y_test, y_pred),
        4
    )
)

print(
    "Precision :",
    round(
        precision_score(y_test, y_pred),
        4
    )
)

print(
    "Recall    :",
    round(
        recall_score(y_test, y_pred),
        4
    )
)

print(
    "F1 Score  :",
    round(
        f1_score(y_test, y_pred),
        4
    )
)

print(
    "ROC AUC   :",
    round(
        roc_auc_score(y_test, y_prob),
        4
    )
)

print("\nCONFUSION MATRIX")
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred
    )
)

joblib.dump(
    pipeline,
    "models/finsight_xgb.pkl"
)

print("\nModel Saved:")
print("models/finsight_xgb.pkl")
