import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
import sys

sys.path.append(os.path.abspath("src"))

from predict import predict_transaction

st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard",
    layout="wide"
)

st.title("Credit Card Fraud Detection Dashboard")
st.write("Industry-style dashboard for detecting suspicious card transactions.")

df = pd.read_csv("data/transactions.csv")

col1, col2, col3, col4 = st.columns(4)

total_tx = len(df)
fraud_tx = df["is_fraud"].sum()
safe_tx = total_tx - fraud_tx
fraud_rate = fraud_tx / total_tx * 100

col1.metric("Total Transactions", total_tx)
col2.metric("Fraud Transactions", fraud_tx)
col3.metric("Safe Transactions", safe_tx)
col4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Fraud vs Safe Distribution")
    fraud_counts = df["is_fraud"].value_counts().reset_index()
    fraud_counts.columns = ["Class", "Count"]
    fraud_counts["Class"] = fraud_counts["Class"].map({0: "Safe", 1: "Fraud"})
    fig = px.pie(fraud_counts, values="Count", names="Class", title="Transaction Distribution")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Transaction Amount Analysis")
    fig2 = px.histogram(df, x="amount", color="is_fraud", nbins=50, title="Amount Distribution")
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

st.subheader("Live Fraud Prediction")

colA, colB, colC = st.columns(3)

with colA:
    amount = st.number_input("Transaction Amount", min_value=1, value=15000)
    hour = st.slider("Transaction Hour", 0, 23, 2)
    day = st.slider("Day of Week", 0, 6, 6)

with colB:
    location_risk = st.selectbox("High Risk Location?", [0, 1])
    online_transaction = st.selectbox("Online Transaction?", [0, 1])
    international_transaction = st.selectbox("International Transaction?", [0, 1])

with colC:
    previous_failed_transactions = st.slider("Previous Failed Transactions", 0, 10, 4)

if st.button("Predict Fraud"):
    result, probability = predict_transaction(
        amount,
        hour,
        day,
        location_risk,
        online_transaction,
        international_transaction,
        previous_failed_transactions
    )

    if result == "FRAUD ALERT":
        st.error(f"{result} — Fraud Probability: {probability * 100:.2f}%")
    else:
        st.success(f"{result} — Fraud Probability: {probability * 100:.2f}%")

st.divider()

st.subheader("Dataset Preview")
st.dataframe(df.head(20))