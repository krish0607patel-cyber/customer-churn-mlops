# Customer Churn Prediction - MLOps Project

## 1. Project Overview

This project is a Machine Learning application that predicts whether a telecom customer is likely to churn.

The project demonstrates the basic Machine Learning Operations (MLOps) workflow from model development to deployment and user-facing prediction.

The application uses:

- Logistic Regression for prediction
- Scikit-learn for machine learning
- Joblib for model serialization
- Flask for REST API deployment
- Postman for API testing
- Streamlit for the user interface
- Python virtual environment for dependency isolation
- Requirements.txt for dependency management

---

## 2. Problem Statement

Customer churn is an important problem for telecommunication companies.

The objective of this project is to develop a machine learning system that predicts whether a customer is likely to leave the service based on selected customer information.

The system provides:

- Churn prediction
- Churn probability
- Risk level

---

## 3. Dataset

The project uses the IBM Telco Customer Churn dataset.

The dataset contains information about telecom customers and their churn status.

Dataset size:

- 7,043 customer records
- 21 columns

The original dataset contains several customer attributes. For this deployed application, six important features were selected to keep the user interface simple and easy to use.

---

## 4. Features Used

The final Logistic Regression model uses six features:

| Feature | Description |
|---|---|
| tenure | Number of months the customer has stayed with the company |
| MonthlyCharges | Monthly amount charged to the customer |
| Contract | Type of customer contract |
| InternetService | Type of internet service |
| PaymentMethod | Customer payment method |
| SeniorCitizen | Whether the customer is a senior citizen |

Target variable:

```text
Churn