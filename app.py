import streamlit as st
import pandas as pd
import pickle

# Load your trained Decision Tree model
with open("loan_approval_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Loan Approval & Lender Routing Predictor")
st.write("Enter applicant details below to predict loan approval likelihood and optimal lender.")

# User inputs
fico = st.slider("FICO Score", min_value=300, max_value=850, value=680)
income = st.number_input("Monthly Gross Income ($)", min_value=0, value=5000, step=250)
housing = st.number_input("Monthly Housing Payment ($)", min_value=0, value=1500, step=100)
loan_amt = st.number_input("Requested Loan Amount ($)", min_value=500, value=15000, step=500)

reason = st.selectbox("Loan Reason", [
    "debt_consolidation", "home_improvement", "major_purchase", 
    "medical", "other", "credit_card_refinancing"
])
emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
emp_sector = st.selectbox("Employment Sector", [
    "Unknown", "financials", "information_technology", "health_care",
    "industrials", "consumer_discretionary", "materials", "utilities",
    "energy", "consumer_staples", "real_estate", "communication_services"
])
bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
lender = st.selectbox("Selected Lender", ["A", "B", "C"])

if st.button("Predict Approval"):
    raw_input = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": loan_amt,
        "FICO_score": fico,
        "Employment_Status": emp_status,
        "Employment_Sector": emp_sector,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": bankrupt,
        "Lender": lender
    }])

    # Match exact training columns
    encoded = pd.get_dummies(raw_input)
    encoded = encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    pred = model.predict(encoded)[0]
    prob = model.predict_proba(encoded)[0][1]

    if pred == 1:
        st.success(f"Approved! (Approval Probability: {prob:.1%})")
    else:
        st.error(f"Denied (Approval Probability: {prob:.1%})")

    # Show expected payout across all 3 lenders
    st.subheader("Expected Payout Comparison by Lender")
    payouts = {"A": 250, "B": 350, "C": 150}
    lender_rows = []
    for l_name, bounty in payouts.items():
        sim_df = raw_input.copy()
        sim_df["Lender"] = l_name
        sim_enc = pd.get_dummies(sim_df).reindex(columns=model.feature_names_in_, fill_value=0)
        l_prob = model.predict_proba(sim_enc)[0][1]
        lender_rows.append({
            "Lender": l_name,
            "Approval Probability": f"{l_prob:.1%}",
            "Bounty": f"${bounty}",
            "Expected Payout": round(l_prob * bounty, 2)
        })
    st.table(pd.DataFrame(lender_rows))
