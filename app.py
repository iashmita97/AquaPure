"""
AquaPure - AI-Powered Water Quality Prediction App
------------------------------------------------------
A Streamlit web app that lets anyone enter water test readings and get
an instant ML-based prediction of whether the water is safe to drink,
along with a confidence score and a plain-language explanation of the
main factors driving the result.
"""

import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="AquaPure - Water Quality Checker", page_icon="💧", layout="centered")

# --- Load model (cached so it only loads once) ---
@st.cache_resource
def load_model():
    model = joblib.load("aquapure_model.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, feature_names

model, feature_names = load_model()

st.title("💧 AquaPure")
st.caption("AI-powered water quality prediction — enter your test readings below.")

st.markdown("---")

# --- Input form ---
col1, col2 = st.columns(2)

with col1:
    ph = st.slider("pH level", 0.0, 14.0, 7.0, 0.1, help="Safe range: 6.5 - 8.5")
    hardness = st.slider("Hardness (mg/L)", 30.0, 400.0, 200.0, 1.0)
    solids = st.slider("Total Dissolved Solids (ppm)", 500.0, 55000.0, 20000.0, 100.0)
    chloramines = st.slider("Chloramines (ppm)", 0.0, 13.0, 7.0, 0.1, help="Safe range: below 10")
    sulfate = st.slider("Sulfate (mg/L)", 100.0, 500.0, 330.0, 1.0)

with col2:
    conductivity = st.slider("Conductivity (µS/cm)", 150.0, 800.0, 420.0, 1.0)
    organic_carbon = st.slider("Organic Carbon (ppm)", 2.0, 28.0, 14.0, 0.1)
    trihalomethanes = st.slider("Trihalomethanes (µg/L)", 0.0, 130.0, 66.0, 1.0, help="Safe range: below 100")
    turbidity = st.slider("Turbidity (NTU)", 0.5, 10.0, 4.0, 0.1, help="Safe range: below 6")

st.markdown("---")

if st.button("🔍 Check Water Potability", use_container_width=True):
    input_df = pd.DataFrame([[ph, hardness, solids, chloramines, sulfate,
                               conductivity, organic_carbon, trihalomethanes, turbidity]],
                             columns=feature_names)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    confidence = probability[prediction] * 100

    if prediction == 1:
        st.success(f"✅ **Safe to Drink** — Confidence: {confidence:.1f}%")
    else:
        st.error(f"⚠️ **Not Safe to Drink** — Confidence: {confidence:.1f}%")

    # --- Explanation using feature importances ---
    st.subheader("Why this result?")
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top_factors = feat_imp.head(3)

    st.write("The model weighs these factors most heavily when making predictions:")
    for feat, imp in top_factors.items():
        st.write(f"- **{feat.replace('_', ' ').title()}**: {imp*100:.1f}% influence on the model's decision")

    # Simple rule-based flags for user-friendly context
    flags = []
    if not (6.5 <= ph <= 8.5):
        flags.append(f"pH ({ph}) is outside the safe range of 6.5–8.5")
    if chloramines > 10:
        flags.append(f"Chloramines ({chloramines} ppm) exceed the safe limit of 10 ppm")
    if turbidity > 6:
        flags.append(f"Turbidity ({turbidity} NTU) exceeds the safe limit of 6 NTU")
    if trihalomethanes > 100:
        flags.append(f"Trihalomethanes ({trihalomethanes} µg/L) exceed the safe limit of 100 µg/L")

    if flags:
        st.warning("**Readings outside safe standards:**\n" + "\n".join(f"- {f}" for f in flags))
    else:
        st.info("All readings fall within standard safe ranges.")

st.markdown("---")
st.caption("Built with scikit-learn (Random Forest) + Streamlit. Educational project — not a substitute for certified lab testing.")
