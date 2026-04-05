import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# PAGE CONFIG + DARK STYLE
# -------------------------------
st.set_page_config(page_title="Kidney Disease Predictor", layout="centered")

st.markdown(
    """
    <style>
    body {
        background-color: #0e1117;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------
# TITLE
# -------------------------------
st.title("🩺 AI-Powered Kidney Disease Prediction System")
st.write("An intelligent system to predict early stage kidney disease with risk analysis and simulation.")

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("kidney_disease.csv")

df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)

df['classification'] = df['classification'].map({'ckd':1, 'notckd':0})

df['rbc'] = df['rbc'].map({'normal':1, 'abnormal':0})
df['pc'] = df['pc'].map({'normal':1, 'abnormal':0})
df['pcc'] = df['pcc'].map({'present':1, 'notpresent':0})
df['ba'] = df['ba'].map({'present':1, 'notpresent':0})
df['htn'] = df['htn'].map({'yes':1, 'no':0})
df['dm'] = df['dm'].map({'yes':1, 'no':0})
df['cad'] = df['cad'].map({'yes':1, 'no':0})
df['appet'] = df['appet'].map({'good':1, 'poor':0})
df['pe'] = df['pe'].map({'yes':1, 'no':0})
df['ane'] = df['ane'].map({'yes':1, 'no':0})

df = df.apply(pd.to_numeric)

features = ['al', 'sc', 'hemo', 'sg', 'bu']

X = df[features]
y = df['classification']

# -------------------------------
# TRAIN MODEL
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict_kidney_risk(input_data):
    input_array = np.array(input_data).reshape(1, -1)
    
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]
    
    risk_score = probability * 100
    
    if risk_score < 30:
        risk_level = "Low"
    elif risk_score < 70:
        risk_level = "Medium"
    else:
        risk_level = "High"
    
    if prediction == 1:
        result = "Kidney Disease Detected"
    else:
        result = "No Kidney Disease"
    
    return result, risk_score, risk_level

# -------------------------------
# INPUT SECTION
# -------------------------------
st.header("🧪 Enter Patient Details")

al = st.slider("Albumin", 0, 5, 1)
sc = st.slider("Creatinine", 0.0, 10.0, 1.0)
hemo = st.slider("Hemoglobin", 0.0, 20.0, 12.0)
sg = st.slider("Specific Gravity", 1.0, 1.03, 1.02)
bu = st.slider("Blood Urea", 0, 100, 40)

# -------------------------------
# PREDICT BUTTON
# -------------------------------
if st.button("🚀 Predict"):

    input_data = [al, sc, hemo, sg, bu]
    result, risk_score, risk_level = predict_kidney_risk(input_data)

    st.subheader("🧠 Prediction Result")

    # COLOR OUTPUT
    if risk_level == "High":
        st.error(f"🚨 HIGH RISK\n\n{result}\nRisk Score: {round(risk_score,2)}%")
        st.write("👉 Please consult a doctor immediately.")
    elif risk_level == "Medium":
        st.warning(f"⚠️ MEDIUM RISK\n\n{result}\nRisk Score: {round(risk_score,2)}%")
        st.write("👉 Maintain a healthy lifestyle and monitor regularly.")
    else:
        st.success(f"✅ LOW RISK\n\n{result}\nRisk Score: {round(risk_score,2)}%")
        st.write("👉 You are healthy. Keep maintaining good habits.")

    # -------------------------------
    # AI INSIGHT
    # -------------------------------
    st.subheader("🧠 AI Insight")

    if risk_level == "High":
        st.write("Kidney indicators are significantly abnormal.")
    elif risk_level == "Medium":
        st.write("Some parameters are slightly abnormal. Monitor regularly.")
    else:
        st.write("All parameters are within normal range.")

    # -------------------------------
    # RISK METER
    # -------------------------------
    st.subheader("📈 Risk Meter")
    st.progress(int(risk_score))

    # -------------------------------
    # FEATURE IMPORTANCE GRAPH
    # -------------------------------
    st.subheader("📊 Feature Importance")

    importance = model.feature_importances_
    feature_names = ['Albumin', 'Creatinine', 'Hemoglobin', 'SG', 'Urea']

    fig, ax = plt.subplots()
    ax.bar(feature_names, importance)
    ax.set_title("Feature Importance")

    st.pyplot(fig)

    # -------------------------------
    # WHAT-IF SIMULATION
    # -------------------------------
    st.subheader("🔄 What-If Simulation")

    new_sc = st.slider("Adjust Creatinine to see risk change", 0.0, 10.0, float(sc))

    if st.button("Simulate Change"):
        new_input = [al, new_sc, hemo, sg, bu]
        new_result, new_score, new_level = predict_kidney_risk(new_input)

        st.write(f"New Risk Score: {round(new_score,2)}%")
        st.write(f"New Risk Level: {new_level}")

    # -------------------------------
    # DOWNLOAD REPORT
    # -------------------------------
    report = f"""
Kidney Disease Report

Result: {result}
Risk Score: {round(risk_score,2)}%
Risk Level: {risk_level}
"""

    st.download_button("📥 Download Report", report, file_name="kidney_report.txt")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.write("Developed using Machine Learning & Streamlit 🚀")
