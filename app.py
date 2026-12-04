import streamlit as st
import pandas as pd
import pickle

# Load your trained Decision Tree model
with open("loan_approval_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Loan Approval Predictor")
st.write("Enter applicant details below to predict loan approval likelihood.")

# User inputs
fico = st.slider("FICO Score", min_value=300, max_value=850, value=680)
income = st.number_input("Monthly Gross Income ($)", min_value=0, value=5000, step=250)
housing = st.number_input("Monthly Housing Payment ($)", min_value=0, value=1500, step=100)
loan_amt = st.number_input("Requested Loan Amount ($)", min_value=500, value=15000, step=500)

# Exact category strings from your dataset
reason = st.selectbox("Loan Reason", [
    "cover_an_unexpected_cost",
    "credit_card_refinancing",
    "debt_conslidation",
    "home_improvement",
    "major_purchase",
    "other"
])
emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
emp_sector = st.selectbox("Employment Sector", [
    "Unknown",
    "communication_services",
    "consumer_discretionary",
    "consumer_staples",
    "energy",
    "financials",
    "health_care",
    "industrials",
    "information_technology",
    "materials",
    "real_estate",
    "utilities"
])
bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

if st.button("Predict Approval"):
    raw_input = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": loan_amt,
        "FICO_score": fico,
        "Employment_Status": emp_status,
        "Employment_Sector": emp_sector,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": bankrupt
    }])

    # Align strictly to the model's exact training columns
    encoded = pd.get_dummies(raw_input)
    encoded = encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    pred = model.predict(encoded)[0]
    prob = model.predict_proba(encoded)[0][1]

    if pred == 1:
        st.success(f"Approved! (Approval Probability: {prob:.1%})")
    else:
        st.error(f"Denied (Approval Probability: {prob:.1%})")
