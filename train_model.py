import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CUSTOMER CHURN - FINAL MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)
print("CUSTOMER CHURN - FINAL MODEL TRAINING")
print("=" * 60)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n[1/8] Loading dataset...")

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Rows    :", df.shape[0])
print("Columns :", df.shape[1])


# ============================================================
# 2. CLEAN DATA
# ============================================================

print("\n[2/8] Cleaning dataset...")

# Convert TotalCharges to numeric if present.
# It is not used as a feature, but this handles the dataset
# safely and avoids datatype problems.

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

print("Dataset cleaned successfully.")


# ============================================================
# 3. PREPARE TARGET
# ============================================================

print("\n[3/8] Preparing target variable...")

# Convert:
# No  -> 0
# Yes -> 1

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

y = df["Churn"]


# ============================================================
# 4. SELECT FINAL SIX FEATURES
# ============================================================

print("\n[4/8] Selecting final features...")

# These are the ONLY six features used by the final model.

features = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen"
]

X = df[features]

print("\nFinal features:")
for feature in features:
    print(" -", feature)

print("\nTotal features:", len(features))


# ============================================================
# 5. IDENTIFY FEATURE TYPES
# ============================================================

print("\n[5/8] Preparing preprocessing pipeline...")

numeric_features = [
    "tenure",
    "MonthlyCharges",
    "SeniorCitizen"
]

categorical_features = [
    "Contract",
    "InternetService",
    "PaymentMethod"
]

print("Numerical features   :", len(numeric_features))
print("Categorical features :", len(categorical_features))


# ============================================================
# NUMERICAL PIPELINE
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ============================================================
# CATEGORICAL PIPELINE
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


# ============================================================
# COMBINED PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 6. CREATE FINAL MODEL
# ============================================================

print("\n[6/8] Creating Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000
)

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            model
        )
    ]
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples :", len(X_train))
print("Testing samples  :", len(X_test))


# ============================================================
# 7. TRAIN AND EVALUATE
# ============================================================

print("\n[7/8] Training Logistic Regression...")

pipeline.fit(
    X_train,
    y_train
)

print("Training completed successfully.")


# ============================================================
# PREDICTIONS
# ============================================================

y_pred = pipeline.predict(X_test)


# ============================================================
# EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


print("\n" + "-" * 60)
print("MODEL PERFORMANCE")
print("-" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Churn",
            "Churn"
        ],
        zero_division=0
    )
)


# ============================================================
# 8. SAVE FINAL MODEL
# ============================================================

print("\n[8/8] Saving final model...")

MODEL_PATH = "model/churn_model.joblib"

joblib.dump(
    pipeline,
    MODEL_PATH
)

print("\n" + "=" * 60)
print("FINAL MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nModel saved to:")
print(MODEL_PATH)

print("\nFinal model features:")
for feature in features:
    print(" -", feature)

print("\nModel type: Logistic Regression")
print("Serialization: Joblib")
print("=" * 60)