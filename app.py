"""Streamlit web UI for live gym member churn risk prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.features import add_engineered_features

MODEL_PATH = Path("artifacts/best_churn_model.joblib")

st.set_page_config(page_title="Gym Churn Risk Predictor", layout="centered")
st.title("Gym Member Churn Risk Predictor")
st.caption("Predicts cancellation probability using behavioral and contract features.")

if not MODEL_PATH.exists():
    st.warning(
        "Model artifact not found at `artifacts/best_churn_model.joblib`. "
        "Run `python -m src.train --data path/to/gym_churn_us.csv` first."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("member_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 65, 29)
        lifetime = st.slider("Membership Lifetime (months)", 0, 36, 3)
        contract_period = st.selectbox("Contract Period (months)", [1, 6, 12], index=0)
        months_remaining = st.slider("Months to End Contract", 1, contract_period, 1)
        freq_total = st.slider("Historical Avg Classes / Week", 0.0, 6.0, 1.8, 0.1)
        freq_curr = st.slider("Current Month Avg Classes / Week", 0.0, 6.0, 1.1, 0.1)
    with col2:
        charges = st.number_input("Avg Additional Charges ($)", min_value=0.0, max_value=600.0, value=95.0)
        gender = st.selectbox("Gender (0=F, 1=M)", [0, 1])
        near_location = st.checkbox("Lives/Works Near Gym", value=True)
        partner = st.checkbox("Corporate Partner Discount", value=False)
        promo_friends = st.checkbox("Signed Up via Friend Promo", value=False)
        phone = st.checkbox("Phone Number on File", value=True)
        group_visits = st.checkbox("Attends Group Classes", value=False)

    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:
    raw = pd.DataFrame(
        [
            {
                "gender": gender,
                "Near_Location": int(near_location),
                "Partner": int(partner),
                "Promo_friends": int(promo_friends),
                "Phone": int(phone),
                "Contract_period": contract_period,
                "Group_visits": int(group_visits),
                "Age": age,
                "Avg_additional_charges_total": charges,
                "Month_to_end_contract": months_remaining,
                "Lifetime": lifetime,
                "Avg_class_frequency_total": freq_total,
                "Avg_class_frequency_current_month": freq_curr,
            }
        ]
    )
    enriched = add_engineered_features(raw)
    prob = float(model.predict_proba(enriched)[0, 1])

    st.metric("Predicted Churn Probability", f"{prob:.1%}")
    if prob >= 0.65:
        st.error("High Risk — Trigger proactive retention outreach or class-pack offer.")
    elif prob >= 0.35:
        st.warning("Moderate Risk — Monitor attendance drop-off next month.")
    else:
        st.success("Low Risk — Member shows stable retention indicators.")
