# 💧 AquaPure — AI-Powered Water Quality Prediction

> A machine learning-powered Streamlit application for preliminary water potability assessment.

AquaPure analyzes **9 water-quality parameters** and uses a **Random Forest Classifier** to predict whether a water sample is **Potable** or **Not Potable**.

The application also provides a prediction confidence score, highlights influential factors, and identifies readings that may exceed defined safety thresholds.

## 🚀 Live Demo

🌐 **[Launch AquaPure](https://aquapure-iashmita.streamlit.app/)**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aquapure-iashmita.streamlit.app/)

---

## ✨ Features

- 💧 **Water Potability Prediction** — Classifies water as Potable or Not Potable
- 🤖 **Random Forest Model** — Machine learning classification using Scikit-learn
- 🎛️ **Interactive Inputs** — Adjust water-quality parameters using Streamlit controls
- 🎯 **Confidence Score** — Displays the model's prediction confidence
- 🔍 **Prediction Explanation** — Shows influential features using feature importance
- ⚠️ **Safety Checks** — Highlights readings that may exceed defined safety limits
- 🌐 **Live Deployment** — Publicly available through Streamlit Community Cloud

---

## 🧪 Water Quality Parameters

AquaPure uses 9 standard water-quality measurements:

| Parameter | Unit |
|---|---|
| pH | pH scale |
| Hardness | mg/L |
| Total Dissolved Solids | ppm |
| Chloramines | ppm |
| Sulfate | mg/L |
| Conductivity | μS/cm |
| Organic Carbon | ppm |
| Trihalomethanes | μg/L |
| Turbidity | NTU |

---

## 🧠 How It Works

```text
Water Quality Inputs
        ↓
Feature Processing
        ↓
Random Forest Classifier
        ↓
Potable / Not Potable
        ↓
Confidence Score
        ↓
Feature Importance + Safety Analysis
