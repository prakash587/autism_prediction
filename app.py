import streamlit as st
import numpy as np
import pickle

# -----------------------------
# Load model & encoders
# -----------------------------
with open("best_autism_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

st.set_page_config(page_title="Autism Prediction App", layout="wide")
st.title("🧠 Autism Spectrum Disorder (ASD) Prediction App")

st.write("""
This app predicts whether a person has **Autism Spectrum Disorder (ASD)**  
based on the AQ-10 screening tool and additional features.  

**0 = No Autism, 1 = Autism Positive**
""")

# -----------------------------
# Example Inputs
# -----------------------------
example_healthy = {
    "A1_Score": 1, "A2_Score": 0, "A3_Score": 1, "A4_Score": 0, "A5_Score": 1,
    "A6_Score": 0, "A7_Score": 1, "A8_Score": 0, "A9_Score": 1, "A10_Score": 1,
    "age": 38, "gender": "f", "ethnicity": "Others", "jaundice": "no",
    "autism": "no", "contry_of_res": "Austria", "used_app_before": "no",
    "result": 6.35, "relation": "Self"
}

example_autism = {
    "A1_Score": 1, "A2_Score": 1, "A3_Score": 1, "A4_Score": 1, "A5_Score": 1,
    "A6_Score": 1, "A7_Score": 1, "A8_Score": 1, "A9_Score": 1, "A10_Score": 1,
    "age": 7, "gender": "m", "ethnicity": "Others", "jaundice": "yes",
    "autism": "yes", "contry_of_res": "United States", "used_app_before": "yes",
    "result": 14.85, "relation": "Self"
}

# -----------------------------
# Input Form
# -----------------------------
st.sidebar.header("Choose Example or Enter Data")
choice = st.sidebar.radio("Select Input Type", ["Enter Manually", "Use Healthy Example", "Use Autism Example"])

if choice == "Use Healthy Example":
    input_data = example_healthy
elif choice == "Use Autism Example":
    input_data = example_autism
else:
    input_data = {}
    col1, col2 = st.columns(2)

    with col1:
        for i in range(1, 11):
            input_data[f"A{i}_Score"] = st.selectbox(f"A{i}_Score (0 or 1)", [0, 1], key=f"A{i}")
        input_data["age"] = st.number_input("Age", min_value=1, max_value=100, value=30)
        input_data["result"] = st.number_input("Screening Result (AQ score)", min_value=-10.0, max_value=20.0, value=5.0)

    with col2:
        input_data["gender"] = st.selectbox("Gender", encoders["gender"].classes_.tolist())
        input_data["ethnicity"] = st.selectbox("Ethnicity", encoders["ethnicity"].classes_.tolist())
        input_data["jaundice"] = st.selectbox("Jaundice (at birth)", encoders["jaundice"].classes_.tolist())
        input_data["autism"] = st.selectbox("Family history of Autism", encoders["austim"].classes_.tolist())
        input_data["contry_of_res"] = st.selectbox("Country of Residence", encoders["contry_of_res"].classes_.tolist())
        input_data["used_app_before"] = st.selectbox("Used App Before", encoders["used_app_before"].classes_.tolist())
        input_data["relation"] = st.selectbox("Relation", encoders["relation"].classes_.tolist())

# -----------------------------
# Encode categorical features
# -----------------------------
encoded_input = input_data.copy()
for col, encoder in encoders.items():
    encoded_input[col] = encoder.transform([input_data[col]])[0]

# -----------------------------
# Predict
# -----------------------------
if st.button("🔍 Predict"):
    input_array = np.array(list(encoded_input.values())).reshape(1, -1)
    prediction = pipeline.predict(input_array)
    probability = pipeline.predict_proba(input_array)

    st.write(f"**Prediction:** {prediction[0]} (0 = No Autism, 1 = Autism Positive)")

    if prediction[0] == 0:
        st.success("✅ The person is **Not Autistic**")
    else:
        st.error("⚠️ The person is **Autism Positive**")

    st.info(f"Prediction Probability: {probability[0]}")
