import joblib
import pandas as pd

model = joblib.load("models/finsight_xgb.pkl")

sample = pd.DataFrame([{
    "person_age": 30,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 12.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
    "IncomeToLoanRatio": 60000/(10000+1),
    "EmploymentStability": 5/(30+1),
    "CreditExperienceRatio": 6/(30+1),
    "DebtBurdenScore": 0.17*100,
    "PreviousDefaultFlag": 0,
    "HighInterestLoan": 0
}])

pred = model.predict(sample)
prob = model.predict_proba(sample)

print("Prediction:", pred)
print("Probability:", prob)
