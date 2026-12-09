
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load(
    "Student_Performance_MLOps/student_model.pkl"
)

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

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Final Score: {prediction[0]:.2f}/20"
    )

st.caption("Powered by Machine Learning and MLOps")
