import pandas as pd
import joblib


# ============================================================
# BATCH INFERENCE
# ============================================================

print("=" * 60)
print("CUSTOMER CHURN - BATCH INFERENCE")
print("=" * 60)


# ------------------------------------------------------------
# 1. Load trained model
# ------------------------------------------------------------

print("\n[1/4] Loading trained model...")

model = joblib.load("model/churn_model.joblib")

print("Model loaded successfully.")


# ------------------------------------------------------------
# 2. Load customer data
# ------------------------------------------------------------

print("\n[2/4] Loading customer data...")

input_file = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(input_file)

print(f"Dataset loaded successfully.")
print(f"Total customers: {len(df)}")


# ------------------------------------------------------------
# 3. Select model features
# ------------------------------------------------------------

print("\n[3/4] Preparing data for prediction...")

features = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen"
]

X = df[features]


# ------------------------------------------------------------
# 4. Generate predictions
# ------------------------------------------------------------

print("\n[4/4] Generating predictions...")

predictions = model.predict(X)

probabilities = model.predict_proba(X)[:, 1]


# Add results to dataset

df["Predicted_Churn"] = predictions

df["Churn_Probability"] = probabilities

df["Risk_Level"] = df["Churn_Probability"].apply(
    lambda x: "High" if x >= 0.60
    else "Medium" if x >= 0.30
    else "Low"
)


# Convert prediction to readable text

df["Prediction_Result"] = df["Predicted_Churn"].map({
    0: "Customer Will Not Churn",
    1: "Customer Will Churn"
})


# ------------------------------------------------------------
# Save results
# ------------------------------------------------------------

output_file = "batch_predictions.csv"

df.to_csv(output_file, index=False)


print("\n" + "=" * 60)
print("BATCH INFERENCE COMPLETED")
print("=" * 60)

print(f"\nCustomers processed : {len(df)}")
print(f"Output file         : {output_file}")

print("\nPrediction summary:")

print(
    df["Prediction_Result"].value_counts()
)

print("\nOutput saved successfully.")
print("=" * 60)