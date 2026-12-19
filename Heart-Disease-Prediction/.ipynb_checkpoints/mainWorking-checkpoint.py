import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression

# --- Page Config ---
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered",
)

# --- App Title ---
st.title("❤️ Heart Disease Prediction App")
st.markdown("A sleek, ML-powered tool to check if a person is at risk of heart disease.")

# --- Sidebar for Info ---
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This app uses a **Logistic Regression Model** trained on the Heart Disease dataset.
    Just enter the details below and check the prediction instantly.
    """)

# --- Load Model (Here we directly retrain, but you can pickle & load) ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load your dataset
heart_data = pd.read_csv("heart.csv")

X = heart_data.drop(columns='target', axis=1)
Y = heart_data['target']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

model = LogisticRegression(max_iter=1030)
model.fit(X_train, Y_train)

# --- Input Form ---
st.subheader("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=54)
    sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1], index=1)
    cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=124)
    chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=266)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True; 0 = False)", [0, 1])

with col2:
    restecg = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=109)
    exang = st.selectbox("Exercise Induced Angina (1 = Yes; 0 = No)", [0, 1])
    oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, value=2.2, step=0.1)
    slope = st.selectbox("Slope (0–2)", [0, 1, 2])
    ca = st.selectbox("Major Vessels (0–4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal (0 = Normal; 1 = Fixed Defect; 2 = Reversible Defect; 3 = Other)", [0, 1, 2, 3])

# --- Prediction ---
if st.button("Check (Predict)"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    
    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("The person **does NOT** have Heart Disease.")
    else:
        st.error("The person **HAS** Heart Disease.")
