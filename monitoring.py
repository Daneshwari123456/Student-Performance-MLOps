
import streamlit as st
import pandas as pd
import os

st.title("📊 Student Model Monitoring")

if os.path.exists("prediction_logs.csv"):

    data = pd.read_csv("prediction_logs.csv")

    st.subheader("Prediction History")

    st.dataframe(data)

    st.subheader("Monitoring Statistics")

    st.metric("Total Predictions", len(data))

    st.metric(
        "Average Predicted Score",
        round(data["predicted_G3"].mean(), 2)
    )

    st.line_chart(data["predicted_G3"])

else:
    st.warning("No prediction logs available yet.")
