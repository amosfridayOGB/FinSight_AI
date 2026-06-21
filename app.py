import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="FinSight AI",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------------------------
# LOAD RESOURCES
# ---------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
        "models/finsight_xgb.pkl"
    )

@st.cache_data
def load_data():
    return pd.read_csv(
        "processed/engineered_credit_risk.csv"
    )

@st.cache_data
def load_metrics():
    return joblib.load(
        "models/model_metrics.pkl"
    )

@st.cache_data
def load_feature_importance():
    return pd.read_csv(
        "models/feature_importance.csv"
    )

@st.cache_data
def load_roc_curve():
    return pd.read_csv(
        "models/roc_curve.csv"
    )

model = load_model()

# ---------------------------------------------------
# DYNAMIC AI INSIGHTS
# ---------------------------------------------------

def generate_business_insights(feature_df):

    top_features = (
        feature_df
        .sort_values(
            "importance",
            ascending=False
        )
        .head(5)["feature"]
        .tolist()
    )

    insights = []

    for feature in top_features:

        if "HighInterestLoan" in feature:
            insights.append(
                "High-interest loans are the strongest indicator of potential borrower default."
            )

        elif "IncomeToLoanRatio" in feature:
            insights.append(
                "Income-to-loan ratio plays a major role in determining repayment capability."
            )

        elif "person_home_ownership_RENT" in feature:
            insights.append(
                "Borrowers who rent their homes exhibit elevated credit risk compared to homeowners."
            )

        elif "loan_grade" in feature:
            insights.append(
                "Loan grade significantly influences default probability and should be monitored closely."
            )

        elif "loan_intent" in feature:
            insights.append(
                "The purpose of the loan contributes meaningfully to overall risk exposure."
            )

        elif "loan_int_rate" in feature:
            insights.append(
                "Interest rate levels are strongly associated with borrower risk profiles."
            )

        elif "PreviousDefaultFlag" in feature:
            insights.append(
                "Historical default behavior remains a powerful predictor of future credit performance."
            )

    if len(insights) == 0:
        insights.append(
            "The model identifies multiple financial and behavioral factors contributing to credit risk."
        )

    return insights

model = load_model()
df = load_data()
metrics = load_metrics()
feature_importance = load_feature_importance()
business_insights = generate_business_insights(
    feature_importance
)
roc_curve_df = load_roc_curve()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.title("💳 FinSight AI")
st.markdown(
    """
    ### AI-Powered Credit Risk & Loan Default Prediction Platform
    Predict borrower default risk using machine learning and financial analytics.
    """
)

st.markdown("---")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.header("Dashboard Filters")

selected_grades = st.sidebar.multiselect(
    "Loan Grade",
    sorted(df["loan_grade"].unique()),
    default=sorted(df["loan_grade"].unique())
)

selected_intents = st.sidebar.multiselect(
    "Loan Intent",
    sorted(df["loan_intent"].unique()),
    default=sorted(df["loan_intent"].unique())
)

selected_home = st.sidebar.multiselect(
    "Home Ownership",
    sorted(df["person_home_ownership"].unique()),
    default=sorted(df["person_home_ownership"].unique())
)

filtered_df = df[
    (df["loan_grade"].isin(selected_grades))
    &
    (df["loan_intent"].isin(selected_intents))
    &
    (df["person_home_ownership"].isin(selected_home))
]

# ---------------------------------------------------
# KPI SECTION
# ---------------------------------------------------

total_borrowers = len(filtered_df)

default_rate = (
    filtered_df["target"].mean() * 100
)

avg_income = (
    filtered_df["person_income"].mean()
)

avg_loan = (
    filtered_df["loan_amnt"].mean()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Borrowers",
    f"{total_borrowers:,}"
)

col2.metric(
    "Default Rate",
    f"{default_rate:.2f}%"
)

col3.metric(
    "Average Income",
    f"${avg_income:,.0f}"
)

col4.metric(
    "Average Loan Amount",
    f"${avg_loan:,.0f}"
)

st.markdown("---")

# ---------------------------------------------------
# RISK ANALYTICS
# ---------------------------------------------------

st.subheader("Credit Risk Analytics")

col1, col2 = st.columns(2)

with col1:

    default_counts = (
        filtered_df["target"]
        .value_counts()
        .reset_index()
    )

    default_counts.columns = [
        "Status",
        "Count"
    ]

    default_counts["Status"] = (
        default_counts["Status"]
        .map({
            0: "No Default",
            1: "Default"
        })
    )

    fig = px.pie(
        default_counts,
        names="Status",
        values="Count",
        title="Default Distribution"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

with col2:

    grade_counts = (
        filtered_df["loan_grade"]
        .value_counts()
        .reset_index()
    )

    grade_counts.columns = [
        "Loan Grade",
        "Count"
    ]

    fig = px.bar(
        grade_counts,
        x="Loan Grade",
        y="Count",
        title="Loan Grade Distribution"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

st.markdown("---")

col3, col4 = st.columns(2)

with col3:

    intent_counts = (
        filtered_df["loan_intent"]
        .value_counts()
        .reset_index()
    )

    intent_counts.columns = [
        "Loan Intent",
        "Count"
    ]

    fig = px.bar(
        intent_counts,
        x="Loan Intent",
        y="Count",
        title="Loan Intent Analysis"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

with col4:

    fig = px.histogram(
        filtered_df,
        x="person_income",
        nbins=40,
        title="Income Distribution"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# ---------------------------------------------------
# MODEL INTELLIGENCE
# ---------------------------------------------------

st.markdown("---")

st.subheader("Model Intelligence")

col1, col2 = st.columns(2)

with col1:

    top_features = (
        feature_importance
        .head(15)
        .sort_values("importance")
    )

    fig = px.bar(
        top_features,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 15 Feature Importance"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

with col2:

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=roc_curve_df["fpr"],
            y=roc_curve_df["tpr"],
            mode="lines",
            name=f"AUC = {metrics['roc_auc']:.3f}"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Model"
        )
    )

    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

st.markdown("---")

st.subheader("Model Performance")

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric(
    "Accuracy",
    f"{metrics['accuracy']:.3f}"
)

m2.metric(
    "Precision",
    f"{metrics['precision']:.3f}"
)

m3.metric(
    "Recall",
    f"{metrics['recall']:.3f}"
)

m4.metric(
    "F1 Score",
    f"{metrics['f1']:.3f}"
)

m5.metric(
    "ROC-AUC",
    f"{metrics['roc_auc']:.3f}"
)

# ==========================================
# STRATEGIC INSIGHTS
# ==========================================

st.divider()

# ---------------------------------------------------
# AI-GENERATED STRATEGIC INSIGHTS
# ---------------------------------------------------

# =====================================================
# EXECUTIVE RISK INTELLIGENCE
# =====================================================

st.divider()

st.header("Executive Risk Intelligence")

st.caption(
    "Executive lending recommendations generated from machine learning risk analysis and portfolio intelligence."
)

top_feature = feature_importance.iloc[0]["feature"]

if "HighInterestLoan" in top_feature:
    primary_risk = """
    High-interest loans are the strongest predictor of borrower default.
    Enhanced underwriting controls are recommended.
    """
else:
    primary_risk = """
    The leading model feature indicates elevated portfolio risk.
    Additional monitoring is recommended.
    """

col1, col2 = st.columns(2)

with col1:
    st.error(
        f"🔴 PRIMARY RISK DRIVER\n\n{primary_risk}"
    )

with col2:
    st.warning(
        """
🟠 SECONDARY RISK DRIVER

Loan grade significantly impacts repayment behavior.
Lower-grade borrowers require closer monitoring.
"""
    )

col3, col4 = st.columns(2)

with col3:
    st.info(
        """
🟡 PORTFOLIO RISK ALERT

Renters exhibit higher default risk than homeowners.
Additional affordability checks may be beneficial.
"""
    )

with col4:
    st.success(
        """
🟢 LENDING RECOMMENDATION

Income-to-loan ratio is a key repayment indicator.
Prioritize applicants with stronger income coverage.
"""
    )

st.markdown("## Model Performance Summary")

st.caption(
    "Performance metrics evaluated on unseen test data to measure predictive reliability."
)

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.3f}"
    )

with m2:
    st.metric(
        "Accuracy",
        f"{metrics['accuracy']:.3f}"
    )

with m3:
    st.metric(
        "F1 Score",
        f"{metrics['f1']:.3f}"
    )

st.markdown("### Portfolio Recommendations")

st.caption(
    "Segments identified from portfolio risk patterns and model-driven borrower analysis."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "High Risk Segment",
        "Grade D-G"
    )

with col2:
    st.metric(
        "Watch Segment",
        "Renters"
    )

with col3:
    st.metric(
        "Preferred Segment",
        "High Income Ratio"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### FinSight AI")
    st.caption("AI-Powered Credit Risk & Loan Default Prediction Platform")

with col2:
    st.markdown("### Connect")
    st.markdown(
        """
        🔗 [GitHub Repository](https://github.com/amosfridayOGB/FinSight_AI)

        💼 [LinkedIn](https://www.linkedin.com/in/friday-ogbonna-amos-a62a5636b/?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_view_base_contact_details%3BDD0oroMmR%2Ba%2FT2nYcIbvKQ%3D%3D)
        """
    )

st.caption(
    "Built with XGBoost • Machine Learning • Financial Analytics • Streamlit"
)

st.caption("© 2026 FinSight AI | Version 1.0")
