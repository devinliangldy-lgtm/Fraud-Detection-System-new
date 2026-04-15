import streamlit as st
import pandas as pd
import pickle
import json

st.set_page_config(page_title="Fraud Detection System", layout="wide")

st.title("💳 Fraud Detection Dashboard")

model = pickle.load(open("fraud_model.pkl", "rb"))
features = json.load(open("features.json", "rb"))

col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Amount", min_value=0.0)
    corridor = st.selectbox("Corridor", ["Domestic", "EU", "US", "Asia"])

with col2:
    payment_instrument = st.selectbox(
        "Payment Instrument",
        ["Card", "Transfer", "Debit", "E-Money"]
    )
    txn_is_weekend = st.selectbox(
    "Day Type",
    ["Weekday", "Weekend"]
)

if st.button("Predict Risk"):

    input_df = pd.DataFrame([{
        "amount": amount,
        "corridor": corridor,
        "payment_instrument": payment_instrument,
        "txn_is_weekend": txn_is_weekend
    }])

    input_encoded = pd.get_dummies(input_df)

    input_encoded = input_encoded.reindex(columns=features, fill_value=0)

    risk = model.predict_proba(input_encoded)[0][1]



    st.metric("Fraud Probability", f"{risk:.2%}")

    st.progress(float(risk))

    if risk > 0.5:
        st.error("🔴 High Risk")
    elif risk > 0.25:
        st.warning("🟡 Medium Risk")
    else:
        st.success("🟢 Low Risk")



