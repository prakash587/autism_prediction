import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load pipeline and encoders
with open("best_autism_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

st.title("🧠 Autism Prediction App")
st.write("Predict whether a person is likely to have Autism Spectrum Disorder (ASD).")
st.write("0 = No ASD (Healthy), 1 = ASD")

# Example data
example_healthy = {
    'A1_Score': 0, 'A2_Score': 0, 'A3_Score': 0, 'A4_Score': 0, 'A5_Score': 0,
    'A6_Score': 0, 'A7_Score': 0, 'A8_Score': 0, 'A9_Score': 0, 'A10_Score': 0,
    'age': 25, 'gender': 'f', 'ethnicity': 'Others', 'jaundice': 'no', 'autism': 'no',
    'contry_of_res': 'India', 'used_app_before': 'no', 'result': 5.0, 'relation': 'Self'
}

example_asd = {
    'A1_Score': 1, 'A2_Score': 1, 'A3_Score': 1, 'A4_Score': 1, 'A5_Score': 1,
    'A6_Score': 1, 'A7_Score': 1, 'A8_Score': 1, 'A9_Score': 1, 'A10_Score': 1,
    'age': 7, 'gender': 'm', 'ethnicity': 'Others', 'jaundice': 'no', 'autism': 'yes',
    'contry_of_res': 'India', 'used_app_before': 'no', 'result': 14.0, 'relation': 'Self'
}

# Buttons for examples
col1, col2 = st.columns(2)
if col1.button("Load Healthy Example"):
    st.session_state["input_data"] = example_healthy.copy()

if col2.button("Load ASD Example"):
    st.session_state["input_data"] = example_asd.copy()

# Initialize session state if not exists
if "input_data" not in st.session_state:
    st.session_state["input_data"] = example_healthy.copy()

input_data = st.session_state["input_data"]

st.subheader("📊 Input Features")
# Input widgets
for feature, value in input_data.items():
    if feature in ['age', 'result']:
        input_data[feature] = st.number_input(
            feature,
            min_value=0.0,
            max_value=120.0,
            value=float(value),
            step=1.0
        )
    elif feature in ['A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score',
                     'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score']:
        input_data[feature] = st.selectbox(feature, options=[0, 1], index=int(value))
    else:  # categorical features
        options = encoders[feature].classes_.tolist()
        # if the current value is not in options, select first option
        val = value if value in options else options[0]
        input_data[feature] = st.selectbox(feature, options=options, index=options.index(val))

# Encode categorical inputs
for col, encoder in encoders.items():
    input_data[col] = encoder.transform([input_data[col]])[0]

# Convert to DataFrame with same column order as training data
input_df = pd.DataFrame([input_data], columns=pipeline.feature_names_in_)

# Predict
if st.button("Predict"):
    prediction = pipeline.predict(input_df)[0]
    prediction_prob = pipeline.predict_proba(input_df)[0]

    st.subheader("🔮 Prediction Result")
    if prediction == 0:
        st.success("The person is likely Healthy (No ASD)")
    else:
        st.error("The person is likely to have ASD")

    st.write(f"Prediction Probability: {prediction_prob}")
