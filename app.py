

import streamlit as st
import pandas as pd
import joblib
import os

# Load trained model
model = joblib.load("student_model.pkl")

# Website title
st.title("🎓 Student Performance Prediction")
st.write("Predict student final exam scores using Machine Learning.")

st.divider()

# Student inputs
st.subheader("Enter Student Details")

studytime = st.slider("Study Time", 1, 4, 2)
failures = st.slider("Past Failures", 0, 4, 0)
absences = st.slider("Absences", 0, 50, 5)
G1 = st.slider("First Exam Score", 0, 20, 10)
G2 = st.slider("Second Exam Score", 0, 20, 10)

# Prediction
if st.button("Predict Final Score"):

    input_data = pd.DataFrame([{
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "G1": G1,
        "G2": G2
    }])

    # Predict score
    prediction = model.predict(input_data)

    # Save prediction logs
    log_data = input_data.copy()
    log_data["predicted_G3"] = float(prediction[0])
    log_data["timestamp"] = pd.Timestamp.now()

    log_data.to_csv(
        "prediction_logs.csv",
        mode="a",
        header=not os.path.exists("prediction_logs.csv"),
        index=False
    )

    st.success(
        f"Predicted Final Score: {prediction[0]:.2f}/20"
    )

    st.info("Prediction recorded for model monitoring!")

st.caption("Powered by Machine Learning and MLOps")

