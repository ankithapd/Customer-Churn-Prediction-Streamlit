import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Load the trained Random Forest model
model_path = Path("02.Notebooks/customer_churn_model_verified.pkl")

if not model_path.exists():
    model_path = Path("customer_churn_model_verified.pkl")
if not model_path.exists():
    st.error("Model file not found. Please check its location.")
    st.stop()

model = joblib.load(model_path)

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the company.")

st.header("Customer Information")

# Basic information
senior = st.selectbox("Senior Citizen", ["No", "Yes"])
tenure = st.number_input("Tenure (months)", 0, 100, 12)
monthly = st.number_input("Monthly Charges", 0.0, value=70.0)
total = st.number_input("Total Charges", 0.0, value=840.0)

gender = st.selectbox("Gender", ["Female", "Male"])
partner = st.selectbox("Has Partner?", ["Yes", "No"])
dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

phone = st.selectbox("Phone Service", ["Yes", "No"])

if phone == "Yes":
    multiple = st.selectbox("Multiple Lines", ["Yes", "No"])
else:
    multiple = "No phone service"

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

def service_input(label):
    if internet == "No":
        return "No internet service"
    return st.selectbox(label, ["Yes", "No"], key=label)

security = service_input("Online Security")
backup = service_input("Online Backup")
protection = service_input("Device Protection")
support = service_input("Tech Support")
tv = service_input("Streaming TV")
movies = service_input("Streaming Movies")

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing", ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check"
    ]
)

if st.button("Predict Churn", type="primary"):

    customer = {
        "SeniorCitizen": int(senior == "Yes"),
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "gender_Male": int(gender == "Male"),
        "Partner_Yes": int(partner == "Yes"),
        "Dependents_Yes": int(dependents == "Yes"),
        "PhoneService_Yes": int(phone == "Yes"),
        "MultipleLines_No phone service": int(multiple == "No phone service"),
        "MultipleLines_Yes": int(multiple == "Yes"),
        "InternetService_Fiber optic": int(internet == "Fiber optic"),
        "InternetService_No": int(internet == "No"),
        "OnlineSecurity_No internet service": int(security == "No internet service"),
        "OnlineSecurity_Yes": int(security == "Yes"),
        "OnlineBackup_No internet service": int(backup == "No internet service"),
        "OnlineBackup_Yes": int(backup == "Yes"),
        "DeviceProtection_No internet service": int(protection == "No internet service"),
        "DeviceProtection_Yes": int(protection == "Yes"),
        "TechSupport_No internet service": int(support == "No internet service"),
        "TechSupport_Yes": int(support == "Yes"),
        "StreamingTV_No internet service": int(tv == "No internet service"),
        "StreamingTV_Yes": int(tv == "Yes"),
        "StreamingMovies_No internet service": int(movies == "No internet service"),
        "StreamingMovies_Yes": int(movies == "Yes"),
        "Contract_One year": int(contract == "One year"),
        "Contract_Two year": int(contract == "Two year"),
        "PaperlessBilling_Yes": int(paperless == "Yes"),
        "PaymentMethod_Credit card (automatic)": int(payment == "Credit card (automatic)"),
        "PaymentMethod_Electronic check": int(payment == "Electronic check"),
        "PaymentMethod_Mailed check": int(payment == "Mailed check")
    }

    # Arrange features in the exact training order
    customer_df = pd.DataFrame([customer])

    expected_features = list(model.feature_names_in_)
    customer_df = customer_df[expected_features]

    # Predict churn
    prediction = model.predict(customer_df)[0]
    probabilities = model.predict_proba(customer_df)[0]

    positive_class = next(
        i for i, label in enumerate(model.classes_)
        if label == True or label == 1
    )

    churn_probability = probabilities[positive_class] * 100

    st.subheader("Prediction Result")

    if prediction == True or prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")

    st.metric(
        "Churn Probability",
        f"{churn_probability:.2f}%"
    )
