import pandas as pd
import joblib


# --------------------------------------------------
# 1. LOAD SAVED MODEL
# --------------------------------------------------

MODEL_PATH = "model/churn_model.joblib"

model = joblib.load(MODEL_PATH)

print("Saved model loaded successfully!")


# --------------------------------------------------
# 2. CREATE ONE SAMPLE CUSTOMER
# --------------------------------------------------

customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 24,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 80.0,
    "TotalCharges": 1900.0
}])


# --------------------------------------------------
# 3. MAKE PREDICTION
# --------------------------------------------------

prediction = model.predict(customer)[0]

probability = model.predict_proba(customer)[0][1]


# --------------------------------------------------
# 4. DISPLAY RESULT
# --------------------------------------------------

print("\n" + "=" * 50)
print("CUSTOMER CHURN PREDICTION")
print("=" * 50)

if prediction == 1:
    print("Prediction      : CUSTOMER WILL CHURN")
else:
    print("Prediction      : CUSTOMER WILL NOT CHURN")

print(f"Churn Probability: {probability:.2%}")

print("=" * 50)