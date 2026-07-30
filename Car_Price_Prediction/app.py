import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------
# Load the trained model
# -----------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "lin_reg_model.pkl")


@st.cache_resource
def load_model():
    """Load the trained model from the same folder as app.py."""
    try:
        if not os.path.exists(MODEL_PATH):
            return None
        
        return joblib.load(MODEL_PATH)

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


model = load_model()

# -----------------------------------------------------------------------
# Sidebar — branding, status, and disclaimer
# -----------------------------------------------------------------------
with st.sidebar:
    st.markdown("# 🚗 CarValue")
    st.caption("AI-powered used car price estimator")

    st.divider()

    st.markdown("### 🧠 Model Status")
    if model is not None:
        st.success("Model loaded and ready", icon="✅")
    else:
        st.error("Model not found", icon="🚫")

    st.divider()

    with st.expander("ℹ️ About this app", expanded=False):
        st.write(
            "This tool uses a **Linear Regression** model trained on used-car "
            "listing data to estimate a fair resale (selling) price. Fill in "
            "the car's details and click **Predict**."
        )

    with st.expander("📋 Features used by the model"):
        st.write(
            "- Year of purchase\n"
            "- Present (ex-showroom) price\n"
            "- Kilometers driven\n"
            "- Fuel type\n"
            "- Seller type\n"
            "- Transmission\n"
            "- Number of previous owners"
        )

    st.divider()
    st.caption(
        "⚠️ Estimates are for guidance only and may not reflect real "
        "market conditions."
    )

# -----------------------------------------------------------------------
# Main header
# -----------------------------------------------------------------------
title_col, spacer_col = st.columns([5, 1])
with title_col:
    st.title("🚗 Car Price Prediction")
    st.write(
        "Enter the car's details below to estimate its resale value, "
        "along with a depreciation breakdown."
    )

# Friendly error if the model file is missing
if model is None:
    st.error(
        "⚠️ Model file 'lin_reg_model.pkl' was not found. "
        "Please make sure 'lin_reg_model.pkl' (the file saved with "
        "`pickle.dump(lin_reg_model, file)` in the notebook) is placed in "
        "the same folder as this app."
    )
    st.stop()

st.write("")  # small vertical spacing

# -----------------------------------------------------------------------
# Input fields, grouped into clean bordered cards
# These match exactly the 7 features the model was trained on.
# -----------------------------------------------------------------------
input_tab, about_tab = st.tabs(["📝 Car Details", "📊 Model Info"])

with input_tab:

    # --- Card 1: Car Basics ---
    with st.container(border=True):
        st.markdown("#### 🚙 Car Basics")
        col1, col2 = st.columns(2)
        with col1:
            year = st.number_input(
                "Year of Purchase", min_value=1990, max_value=2026, value=2015, step=1
            )
        with col2:
            present_price = st.number_input(
                "Present (Ex-Showroom) Price — in Lakhs",
                min_value=0.0, max_value=100.0, value=6.5, step=0.1, format="%.2f"
            )

    # --- Card 2: Usage & Condition ---
    with st.container(border=True):
        st.markdown("#### 🛣️ Usage & Condition")
        col1, col2 = st.columns(2)
        with col1:
            kms_driven = st.number_input(
                "Kilometers Driven", min_value=0, max_value=1_000_000, value=35000, step=500
            )
        with col2:
            owner = st.selectbox(
                "Number of Previous Owners", options=[0, 1, 2, 3]
            )

    # --- Card 3: Sale Details ---
    with st.container(border=True):
        st.markdown("#### 🤝 Sale Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            fuel_type = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "CNG"])
        with col2:
            seller_type = st.selectbox("Seller Type", options=["Dealer", "Individual"])
        with col3:
            transmission = st.selectbox("Transmission", options=["Manual", "Automatic"])

    st.write("")
    predict_clicked = st.button(
        "🔍 Predict Selling Price", use_container_width=True, type="primary"
    )

    # -----------------------------------------------------------------------
    # Prediction logic
    # -----------------------------------------------------------------------
    if predict_clicked:

        # ---------------------------------------------------------------
        # Input validation
        # ---------------------------------------------------------------
        errors = []
        if present_price <= 0:
            errors.append("Present Price must be greater than 0.")
        if kms_driven < 0:
            errors.append("Kilometers Driven cannot be negative.")
        if year <= 0:
            errors.append("Year must be a valid year.")

        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
        else:
            try:
                # -----------------------------------------------------------
                # Encode categorical inputs EXACTLY as done in the notebook
                # -----------------------------------------------------------
                fuel_map = {"Petrol": 0, "Diesel": 1, "CNG": 2}
                seller_map = {"Dealer": 0, "Individual": 1}
                transmission_map = {"Manual": 0, "Automatic": 1}

                # -----------------------------------------------------------
                # Build the input DataFrame in the EXACT column order
                # used during training
                # -----------------------------------------------------------
                input_data = pd.DataFrame([{
                    "Year": year,
                    "Present_Price": present_price,
                    "Kms_Driven": kms_driven,
                    "Fuel_Type": fuel_map[fuel_type],
                    "Seller_Type": seller_map[seller_type],
                    "Transmission": transmission_map[transmission],
                    "Owner": owner
                }])

                # -----------------------------------------------------------
                # Run prediction
                # -----------------------------------------------------------
                prediction = float(model.predict(input_data)[0])
                prediction = max(prediction, 0)

                depreciation_pct = (
                    (present_price - prediction) / present_price * 100
                    if present_price > 0 else 0
                )

                st.write("")
                st.markdown("### 🎯 Prediction Result")

                # --- Result card ---
                with st.container(border=True):
                    result_col, metric_col = st.columns([2, 1])

                    with result_col:
                        st.success("💰 **Estimated Selling Price**")
                        st.write(
                            f"Based on the details provided, this car is "
                            f"estimated to sell for approximately "
                            f"**₹{prediction:.2f} Lakh**."
                        )

                    with metric_col:
                        st.metric(label="Predicted Price", value=f"₹{prediction:.2f} L")

                    st.progress(min(int(100 - depreciation_pct), 100) if depreciation_pct >= 0 else 100)

                    with st.expander("📈 See price breakdown"):
                        prob_col1, prob_col2, prob_col3 = st.columns(3)
                        with prob_col1:
                            st.metric("Present Price", f"₹{present_price:.2f} L")
                        with prob_col2:
                            st.metric("Predicted Price", f"₹{prediction:.2f} L")
                        with prob_col3:
                            st.metric("Depreciation", f"{depreciation_pct:.1f}%")

            except Exception as e:
                st.error(
                    "⚠️ Something went wrong while making the prediction. "
                    f"Details: {e}"
                )

with about_tab:
    st.markdown("#### 🧠 About the Model")
    st.write(
        "This app uses a **Linear Regression** model trained on the "
        "Vehicle Dataset (used car listings)."
    )

    st.markdown("##### Features used (in order):")
    feature_table = pd.DataFrame({
        "Feature": [
            "Year", "Present_Price", "Kms_Driven", "Fuel_Type",
            "Seller_Type", "Transmission", "Owner"
        ],
        "Description": [
            "Year the car was purchased",
            "Current ex-showroom price (in Lakhs)",
            "Total kilometers driven",
            "Petrol / Diesel / CNG",
            "Dealer / Individual",
            "Manual / Automatic",
            "Number of previous owners (0-3)"
        ]
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.info(
        "⚠️ Predictions are estimates based on historical data and may not "
        "reflect current market conditions.",
        icon="⚠️"
    )