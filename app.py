
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #15152d, #21163b);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

h1, h2, h3 {
    color: #ffffff !important;
}

.hero {
    background: linear-gradient(120deg, #5427a8, #873ee5, #2764c5);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px rgba(100, 60, 220, 0.25);
}

.hero h1 {
    font-size: 38px;
    margin-bottom: 10px;
}

.hero p {
    font-size: 17px;
    color: #eeeeff;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.07);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid rgba(255,255,255,0.12);
}

div[data-testid="stMetricValue"] {
    color: #b69cff;
}

div[data-testid="stForm"] {
    background: rgba(255,255,255,0.05);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.12);
}

.stButton button, 
.stFormSubmitButton button {
    background: linear-gradient(90deg, #7040db, #a34be8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border: 1px solid white;
    color: white;
}

div[data-testid="stTabs"] button {
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("student_model.pkl")

model = load_model()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🎓 EduPredict")
    st.caption("Machine Learning Dashboard")
    st.divider()

    st.markdown("### 📊 Project Overview")
    st.write("Student Performance Prediction")

    st.markdown("### ⚙️ Technologies")
    st.write("🐍 Python")
    st.write("🤖 Machine Learning")
    st.write("📊 Streamlit")
    st.write("📈 MLflow")

    st.divider()
    st.success("Model loaded successfully")

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🎓 Student Performance Dashboard</h1>
    <p>AI-powered student final examination score prediction</p>
    <p>Analyze student information and predict academic performance using Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "🎯 Prediction",
    "📊 Analytics",
    "📋 Prediction History"
])

# ---------------- PREDICTION TAB ----------------
with tab1:

    st.subheader("📝 Enter Student Details")
    st.write("Adjust the values below to predict the student's final score.")

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:
            studytime = st.slider(
                "📚 Weekly Study Time",
                1, 4, 2
            )

            failures = st.slider(
                "⚠️ Past Failures",
                0, 4, 0
            )

            absences = st.slider(
                "📅 Absences",
                0, 50, 5
            )

        with col2:
            G1 = st.slider(
                "📝 First Exam Score",
                0, 20, 10
            )

            G2 = st.slider(
                "📝 Second Exam Score",
                0, 20, 10
            )

            st.info("Enter scores between 0 and 20.")

        submitted = st.form_submit_button(
            "🚀 Predict Final Score"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }])

        try:
            prediction = float(model.predict(input_data)[0])

            # Save prediction
            log_data = input_data.copy()
            log_data["predicted_G3"] = prediction
            log_data["timestamp"] = datetime.now()

            log_data.to_csv(
                "prediction_logs.csv",
                mode="a",
                header=not os.path.exists("prediction_logs.csv"),
                index=False
            )

            st.session_state["prediction"] = prediction
            st.session_state["student_input"] = input_data

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # Display prediction
    if "prediction" in st.session_state:

        score = st.session_state["prediction"]
        percentage = max(0, min(100, score / 20 * 100))

        st.divider()
        st.subheader("✨ Prediction Results")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Predicted Final Score",
                f"{score:.2f}/20"
            )

        with c2:
            st.metric(
                "Score Percentage",
                f"{percentage:.1f}%"
            )

        with c3:
            st.metric(
                "Study Time",
                f"{studytime}/4"
            )

        st.markdown("### 📈 Performance Overview")
        st.progress(int(percentage))

        if score >= 16:
            st.success("🌟 Excellent predicted performance!")
        elif score >= 12:
            st.success("👍 Good predicted performance!")
        elif score >= 10:
            st.info("📘 Moderate predicted performance.")
        else:
            st.warning("📚 Additional academic support may help.")

        st.info("Prediction successfully recorded for model monitoring.")

# ---------------- ANALYTICS TAB ----------------
with tab2:

    st.subheader("📊 Model Monitoring Dashboard")

    if os.path.exists("prediction_logs.csv"):

        history = pd.read_csv("prediction_logs.csv")

        total = len(history)
        average = history["predicted_G3"].mean()
        highest = history["predicted_G3"].max()

        a, b, c = st.columns(3)

        a.metric("Total Predictions", total)
        b.metric("Average Predicted Score", f"{average:.2f}")
        c.metric("Highest Predicted Score", f"{highest:.2f}")

        st.divider()
        st.markdown("### 📈 Prediction Score Distribution")

        st.bar_chart(
            history["predicted_G3"]
        )

    else:
        st.info("No prediction data available yet. Make your first prediction!")

# ---------------- HISTORY TAB ----------------
with tab3:

    st.subheader("📋 Student Prediction History")

    if os.path.exists("prediction_logs.csv"):

        history = pd.read_csv("prediction_logs.csv")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv,
            file_name="student_prediction_history.csv",
            mime="text/csv"
        )

    else:
        st.info("Prediction history will appear here after your first prediction.")

# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center>🎓 Student Performance Prediction | Powered by Machine Learning & MLOps</center>",
    unsafe_allow_html=True
)
