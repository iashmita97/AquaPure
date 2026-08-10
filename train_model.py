"""
AquaPure - Model Training
---------------------------
Trains a Random Forest classifier to predict water potability from
9 water-quality features. Random Forest was chosen because:
  1. It handles non-linear relationships between features well.
  2. It's robust to outliers/noise (important since real sensor data is noisy).
  3. It gives feature importances, so we can explain WHICH factors mattered
     most in a prediction (great for interviews and for the app's UI).
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("water_quality.csv")

X = df.drop("potability", axis=1)
y = df["potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",   # compensates for the 75/25 class imbalance
    random_state=42,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print(f"Test Accuracy: {acc:.3f}\n")
print("Classification Report:")
print(classification_report(y_test, preds, target_names=["Not Potable", "Potable"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, preds))

print("\nFeature Importances:")
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances)

joblib.dump(model, "aquapure_model.pkl")
joblib.dump(list(X.columns), "feature_names.pkl")
print("\nModel saved as aquapure_model.pkl")
