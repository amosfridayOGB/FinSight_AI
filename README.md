# FinSight AI

🔍 **AI-Powered Credit Risk Intelligence & Loan Default Prediction Platform**

---

<p align="center">
  <img src="assets/finsight_thumbnail.png" width="100%">
</p>

---

## 🌐 Live Application

<p align="center">
  <a href="https://finsight-ai12.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit">
  </a>

  <a href="https://youtu.be/7DiOJaIIBLQ" target="_blank">
    <img src="https://img.shields.io/badge/Watch%20Trailer-YouTube-red?style=for-the-badge&logo=youtube">
  </a>

  <a href="https://www.linkedin.com/in/friday-ogbonna-amos-a62a5636b/?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_view_base_contact_details%3BjGkrDlFHQtCHG0EGQqOjOg%3D%3D" target="_blank">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-blue?style=for-the-badge&logo=linkedin">
  </a>
</p>

---

## 📊 Executive Overview

Traditional credit risk assessment often relies on static rules and manual underwriting processes that struggle to identify complex borrower risk patterns.

**FinSight AI** leverages Machine Learning and Predictive Analytics to assess borrower creditworthiness, identify default risk drivers, and generate executive-level lending recommendations.

The platform combines:

- Advanced Feature Engineering
- XGBoost Classification
- Explainable AI Analytics
- Portfolio Risk Intelligence
- Interactive Streamlit Dashboards

to support smarter lending decisions and proactive risk management.

---

## 🎯 Business Problem

Financial institutions face three major challenges:

- Increasing loan default rates
- Inconsistent borrower risk assessment
- Limited visibility into portfolio-level risk drivers

Traditional scorecards often fail to capture nonlinear relationships between borrower behavior and repayment outcomes.

---

## 💡 Solution

FinSight AI provides:

✅ Loan Default Prediction

✅ Borrower Risk Segmentation

✅ Executive Risk Intelligence

✅ Portfolio Risk Monitoring

✅ Explainable Machine Learning Insights

✅ Lending Strategy Recommendations

---

## 🏗️ Solution Architecture

```text
Credit Risk Dataset
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
XGBoost Classification
        │
        ▼
Model Evaluation
        │
        ▼
Feature Importance Analysis
        │
        ▼
Executive Risk Intelligence
        │
        ▼
Interactive Streamlit Dashboard
```

---

## ⚙️ Machine Learning Pipeline

### Data Preparation

- Missing Value Handling
- Data Validation
- Target Engineering
- Dataset Cleaning

### Feature Engineering

Custom business features include:

| Feature | Description |
|----------|-------------|
| IncomeToLoanRatio | Income relative to requested loan amount |
| EmploymentStability | Employment duration indicator |
| CreditExperienceRatio | Credit history maturity score |
| DebtBurdenScore | Borrower repayment burden metric |
| PreviousDefaultFlag | Historical default indicator |
| HighInterestLoan | High-risk interest rate classification |

---

## 🤖 Model Development

### Algorithm

**XGBoost Classifier**

### Class Imbalance Handling

```python
scale_pos_weight = 3.58
```

### Dataset Size

```text
32,581 Borrowers
18 Engineered Features
```

---

## 📈 Model Performance

| Metric | Score |
|----------|----------|
| Accuracy | 92.68% |
| Precision | 86.15% |
| Recall | 79.18% |
| F1 Score | 82.52% |
| ROC-AUC | 95.23% |

---

## 📷 Dashboard Preview

### Dashboard Overview

![Dashboard](assets/dashboard_overview.png)

---

### Credit Risk Analytics

![Risk Analytics](assets/risk_analytics.png)

---

### Model Intelligence

![Model Intelligence](assets/model_intelligence.png)

---

### Executive Risk Intelligence

![Executive Intelligence](assets/executive_risk_intelligence.png)

---

## 🧠 Key Risk Insights

### Primary Risk Driver

High-interest loans emerged as the strongest predictor of borrower default.

### Secondary Risk Driver

Loan grade significantly influences repayment behavior.

### Portfolio Risk Alert

Borrowers who rent their homes exhibit elevated default risk compared to homeowners.

### Lending Recommendation

Prioritize applicants with stronger income-to-loan ratios and stable repayment capacity.

---

## 🎬 Product Trailer

<p align="center">
  <a href="https://youtu.be/7DiOJaIIBLQ" target="_blank">
    <img src="assets/finsight_thumbnail.png" width="75%">
  </a>
</p>

---

## 🛠️ Technology Stack

### Data Science

- Python
- Pandas
- NumPy

### Machine Learning

- XGBoost
- Scikit-Learn
- Joblib

### Visualization

- Plotly
- Matplotlib

### Application Layer

- Streamlit

---

## 📂 Project Structure

```text
FinSight_AI/
│
├── assets/
│   ├── dashboard_overview.png
│   ├── executive_risk_intelligence.png
│   ├── finsight_thumbnail.png
│   ├── model_intelligence.png
│   └── risk_analytics.png
│
├── data/
│   └── credit_risk_dataset.csv
│
├── models/
│   ├── feature_importance.csv
│   ├── finsight_xgb.pkl
│   ├── model_metrics.pkl
│   └── roc_curve.csv
│
├── processed/
│   ├── clean_credit_risk.csv
│   └── engineered_credit_risk.csv
│
├── app.py
├── feature_engineering.py
├── inspect_columns.py
├── inspect_dataset.py
├── prepare_data.py
├── README.md
├── requirements.txt
├── save_metrics.py
├── test_prediction.py
└── train_xgboost.py
```

---

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/amosfridayOGB/FinSight_AI.git
cd FinSight_AI
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch Application

```bash
streamlit run app.py
```

---

## 📈 Business Impact

FinSight AI enables lenders to:

- Improve credit risk assessment
- Reduce default exposure
- Enhance underwriting decisions
- Identify portfolio vulnerabilities
- Increase transparency through explainable AI
- Support data-driven lending strategies

---

## 🔮 Future Enhancements

- Real-Time Loan Scoring API
- SHAP Explainability Integration
- Multi-Model Ensemble Learning
- Automated Credit Policy Simulation
- Cloud-Native Deployment
- Portfolio Stress Testing Engine

---

## 👨‍💻 Author

### Amos Friday Ogbonna

AI Engineer | Machine Learning Engineer | Data Scientist

<p align="center">
  <a href="https://www.linkedin.com/in/friday-ogbonna-amos-a62a5636b/?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_view_base_contact_details%3BjGkrDlFHQtCHG0EGQqOjOg%3D%3D" target="_blank">
    LinkedIn Profile
  </a>
</p>

---

## ⭐ Support

If you found this project valuable, consider giving it a star on GitHub.

It helps increase visibility and supports future open-source AI projects.