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
    sex = st.radio("Sex", ["Female", "Male"])   # instead of 0/1
    cp = st.selectbox(
        "Chest Pain Type",
        ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
    )
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=124)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=266)
    thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect", "Other"])
    

with col2:
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=109)
    exang = st.radio("Exercise Induced Angina?", ["No", "Yes"])
    restecg = st.selectbox(
        "Resting ECG Results",
        ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"]
    )
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0, value=2.2, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])
    ca = st.selectbox("Number of Major Vessels (0–3) Colored by Fluoroscopy", [0, 1, 2, 3])
    fbs = st.radio("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"])
    

# Convert inputs to numeric form
sex_val = 1 if sex == "Male" else 0

cp_mapping = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}
cp_val = cp_mapping[cp]

fbs_val = 1 if fbs == "Yes" else 0

restecg_mapping = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}
restecg_val = restecg_mapping[restecg]

exang_val = 1 if exang == "Yes" else 0

slope_mapping = {
    "Upsloping": 0,
    "Flat": 1,
    "Downsloping": 2
}
slope_val = slope_mapping[slope]

thal_mapping = {
    "Normal": 0,
    "Fixed Defect": 1,
    "Reversible Defect": 2,
    "Other": 3
}
thal_val = thal_mapping[thal]



# --- Prediction ---
if st.button("Check (Predict)"):
    input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val, restecg_val,
                        thalach, exang_val, oldpeak, slope_val, ca, thal_val]])

    
    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("The person **does NOT** have Heart Disease.")
    else:
        st.error("The person **HAS** Heart Disease.")
