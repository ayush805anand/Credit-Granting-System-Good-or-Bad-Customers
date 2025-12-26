import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Credit Risk Assessment",
    layout="centered"
)

st.image("credit.jpg", use_container_width=True)

st.title("Good and Bad Customers for Granting Credit")

st.markdown("""
An App by Ayush Anand, IIT Guwahati (based on Gradient Boosting Model)
""")

with open("gradient_boosting_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("standard_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model_features.pkl", "rb") as f:
    feature_names = pickle.load(f)

st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    LIMIT_BAL = st.number_input(
        "Credit Limit (NT Dollars)",
        min_value=0,
        max_value=1_000_000,
        value=50_000,
        step=1000
    )
    st.caption("Range: 0 – 1,000,000 NT Dollars")

    AGE = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35,
        step=1
    )
    st.caption("Valid age range: 18 – 100 years")

    SEX = st.selectbox(
        "Gender",
        options=[1, 2],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )

    EDUCATION = st.selectbox(
        "Education Level",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Graduate School",
            2: "University",
            3: "High School",
            4: "Others"
        }[x]
    )

with col2:
    MARRIAGE = st.selectbox(
        "Marital Status",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Married",
            2: "Single",
            3: "Others"
        }[x]
    )

    PAY_0 = st.selectbox(
        "Most Recent Repayment Status (PAY_0)",
        options=[-1, 0, 1, 2],
        format_func=lambda x: {
            -1: "Paid Duly",
            0: "Revolving Credit",
            1: "1 Month Delay",
            2: "2+ Months Delay"
        }[x]
    )

st.subheader("Recent Billing & Payment (Last Month)")

BILL_AMT1 = st.number_input(
    "Last Bill Amount (NT Dollars)",
    min_value=0,
    max_value=1_000_000,
    value=20_000,
    step=1000
)
st.caption("Observed billing range in training data")

PAY_AMT1 = st.number_input(
    "Last Payment Amount (NT Dollars)",
    min_value=0,
    max_value=1_000_000,
    value=15_000,
    step=1000
)
st.caption("Observed payment range in training data")

if st.button("Assess Credit Eligibility"):

    input_data = {
        "LIMIT_BAL": LIMIT_BAL,
        "SEX": SEX,
        "EDUCATION": EDUCATION,
        "MARRIAGE": MARRIAGE,
        "AGE": AGE,
        "PAY_0": PAY_0,
        "BILL_AMT1": BILL_AMT1,
        "PAY_AMT1": PAY_AMT1
    }

    for feature in feature_names:
        if feature not in input_data:
            input_data[feature] = 0

    input_df = pd.DataFrame([input_data])[feature_names]

    scaler_features = list(scaler.feature_names_in_)
    input_df[scaler_features] = scaler.transform(input_df[scaler_features])

    prob_default = model.predict_proba(input_df)[0][1]

    st.subheader("Model Output")
    st.write(f"Predicted Probability of Default: **{prob_default:.2f}**")

    if prob_default < 0.30:
        st.success("**GOOD CUSTOMER — CREDIT CAN BE ALLOWED**")

    elif prob_default >= 0.60:
        st.error("**BAD CUSTOMER — CREDIT SHOULD NOT BE ALLOWED**")

    else:
        recent_bill_paid = PAY_AMT1 >= BILL_AMT1

        if recent_bill_paid:
            threshold = 0.45
            policy_note = "Recent bill fully paid"
        else:
            threshold = 0.35
            policy_note = "Recent bill not fully paid"

        st.info(f"Medium Risk Customer: {policy_note}")

        if prob_default < threshold:
            st.success("**GOOD CUSTOMER — CREDIT CAN BE ALLOWED**")
        else:
            st.error("**BAD CUSTOMER — CREDIT SHOULD NOT BE ALLOWED**")
