# 💧 AquaPure — AI-Powered Water Quality Prediction

AquaPure is a machine learning web app that predicts whether water is safe
to drink based on 9 standard water-quality test readings (pH, hardness,
turbidity, chloramines, etc.). It gives an instant prediction with a
confidence score and explains which factors influenced the result.

## Why this project?
Lab-based water potability testing is slow and not always accessible.
AquaPure demonstrates how a trained ML model can give an instant first-pass
screening based on values a user could get from basic test strips/sensors —
useful as a lightweight decision-support tool for households, students, or
field workers doing preliminary checks.

## How it works
1. **Data**: A domain-informed dataset was generated using WHO/EPA safe
   drinking-water thresholds (e.g., pH 6.5–8.5, turbidity < 6 NTU) with
   realistic noise added, so labels reflect real safety standards while the
   dataset remains non-trivial for a model to learn from.
2. **Model**: A `RandomForestClassifier` (scikit-learn) is trained on the
   9 features to classify water as Potable / Not Potable. Random Forest was
   chosen for its robustness to noisy inputs and because it provides
   feature importances — letting the app explain *why* it made a decision.
3. **App**: A Streamlit interface lets users adjust sliders for each
   reading and get an instant prediction, confidence %, top influencing
   factors, and any readings that breach standard safety limits.

## Tech Stack
- Python
- scikit-learn (Random Forest)
- Pandas / NumPy
- Streamlit (UI + deployment)

## Model Performance
- ~80% test accuracy
- Top predictive features: pH, Chloramines, Turbidity

## Run locally
```bash
pip install -r requirements.txt
python generate_data.py   # generates dataset
python train_model.py     # trains and saves model
streamlit run app.py      # launches the app
```

## Deployment
Deployed for free on **Streamlit Community Cloud** — connect this GitHub
repo and Streamlit auto-builds and hosts the app with a public URL.

## Future Improvements
- Swap synthetic data for a real, licensed water-quality dataset
- Add a map-based feature for regional water quality trends
- Integrate an LLM to generate natural-language safety reports
