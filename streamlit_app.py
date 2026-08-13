import streamlit as st
import requests


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #777;
    margin-bottom: 35px;
}

.section-title {
    font-size: 24px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">📊 Customer Churn Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict whether a telecom customer is likely to churn '
    'using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# FLASK API
# ============================================================

API_URL = "http://127.0.0.1:5000/predict"


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">👤 Customer Information</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)


# ------------------------------------------------------------
# LEFT COLUMN
# ------------------------------------------------------------

with col1:

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=24,
        step=1
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=500.0,
        value=80.0,
        step=0.5
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )


# ------------------------------------------------------------
# RIGHT COLUMN
# ------------------------------------------------------------

with col2:

    internet_service = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("")

predict_button = st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # Prepare customer data
    customer_data = {

        "tenure": tenure,

        "MonthlyCharges": monthly_charges,

        "Contract": contract,

        "InternetService": internet_service,

        "PaymentMethod": payment_method,

        "SeniorCitizen": senior_citizen
    }

    try:

        with st.spinner("Analyzing customer information..."):

            response = requests.post(
                API_URL,
                json=customer_data,
                timeout=10
            )


        # ====================================================
        # SUCCESSFUL RESPONSE
        # ====================================================

        if response.status_code == 200:

            result = response.json()

            prediction = result["prediction"]

            probability = result["churn_probability"]

            result_text = result["result"]

            risk_level = result["risk_level"]


            st.markdown("---")

            st.markdown(
                '<div class="section-title">'
                '📈 Prediction Result'
                '</div>',
                unsafe_allow_html=True
            )


            # ------------------------------------------------
            # RESULT MESSAGE
            # ------------------------------------------------

            if prediction == 1:

                st.error(
                    f"⚠️ {result_text}"
                )

            else:

                st.success(
                    f"✅ {result_text}"
                )


            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            col3, col4 = st.columns(2)


            with col3:

                st.metric(
                    "Churn Probability",
                    f"{probability:.2%}"
                )


            with col4:

                st.metric(
                    "Risk Level",
                    risk_level
                )


            # ------------------------------------------------
            # PROBABILITY BAR
            # ------------------------------------------------

            st.progress(
                probability,
                text=f"Churn Probability: {probability:.2%}"
            )


        # ====================================================
        # API ERROR
        # ====================================================

        else:

            st.error(
                f"API Error: {response.text}"
            )


    # ========================================================
    # FLASK NOT RUNNING
    # ========================================================

    except requests.exceptions.ConnectionError:

        st.error(
            "❌ Could not connect to the Flask API. "
            "Please make sure Flask is running."
        )


    # ========================================================
    # TIMEOUT
    # ========================================================

    except requests.exceptions.Timeout:

        st.error(
            "❌ The API request timed out. "
            "Please try again."
        )


    # ========================================================
    # OTHER ERROR
    # ========================================================

    except Exception as e:

        st.error(
            f"Unexpected error: {str(e)}"
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Customer Churn Prediction • "
    "Logistic Regression • "
    "Flask REST API • "
    "Streamlit"
)