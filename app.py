from flask import Flask, request, jsonify
import pandas as pd
import joblib


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# LOAD FINAL FROZEN MODEL
# ============================================================

MODEL_PATH = "model/churn_model.joblib"

model = joblib.load(MODEL_PATH)

print("Final churn model loaded successfully!")


# ============================================================
# HOME
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Customer Churn Prediction API",
        "status": "API is running",
        "model": "Logistic Regression",
        "features": 6
    })


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy"
    })


# ============================================================
# CUSTOMER CHURN PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get JSON data from request
        data = request.get_json()

        # Required features
        required_features = [
            "tenure",
            "MonthlyCharges",
            "Contract",
            "InternetService",
            "PaymentMethod",
            "SeniorCitizen"
        ]

        # Check if any required feature is missing
        missing_features = [
            feature
            for feature in required_features
            if feature not in data
        ]

        if missing_features:

            return jsonify({
                "error": "Missing required features",
                "missing_features": missing_features
            }), 400

        # Create DataFrame using ONLY the six model features
        customer = pd.DataFrame([{
            "tenure": data["tenure"],
            "MonthlyCharges": data["MonthlyCharges"],
            "Contract": data["Contract"],
            "InternetService": data["InternetService"],
            "PaymentMethod": data["PaymentMethod"],
            "SeniorCitizen": data["SeniorCitizen"]
        }])

        # Make prediction
        prediction = model.predict(customer)[0]

        # Get probability of churn
        probability = model.predict_proba(customer)[0][1]

        # Convert prediction to readable result
        if prediction == 1:

            result = "Customer Will Churn"
            risk_level = "High"

        else:

            result = "Customer Will Not Churn"
            risk_level = "Low"

        # Return response
        return jsonify({
            "prediction": int(prediction),
            "result": result,
            "churn_probability": round(
                float(probability),
                4
            ),
            "risk_level": risk_level
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400


# ============================================================
# RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)