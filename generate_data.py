"""
AquaPure - Synthetic Water Quality Dataset Generator
------------------------------------------------------
Generates a realistic dataset of water quality readings and labels each
sample as Potable (1) or Not Potable (0) based on WHO / EPA safe drinking
water standards. Random noise + edge cases are added so the dataset isn't
trivially separable — this forces the ML model to actually learn patterns,
not just apply hardcoded thresholds.

Why synthetic data? It avoids licensing issues with scraped datasets, lets
us control class balance, and lets us clearly justify every label using
published water-safety standards (good for interview explanations).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 3000  # number of samples

# Feature ranges are drawn to reflect real-world variability
ph = np.random.normal(7.0, 1.5, N).clip(0, 14)
hardness = np.random.normal(200, 60, N).clip(30, 400)          # mg/L
solids = np.random.normal(20000, 8000, N).clip(500, 55000)     # ppm (TDS)
chloramines = np.random.normal(7, 2.5, N).clip(0, 13)          # ppm
sulfate = np.random.normal(330, 80, N).clip(100, 500)          # mg/L
conductivity = np.random.normal(420, 100, N).clip(150, 800)    # uS/cm
organic_carbon = np.random.normal(14, 4, N).clip(2, 28)        # ppm
trihalomethanes = np.random.normal(66, 20, N).clip(0, 130)     # ug/L
turbidity = np.random.normal(4, 1.8, N).clip(0.5, 10)          # NTU

df = pd.DataFrame({
    "ph": ph,
    "hardness": hardness,
    "solids": solids,
    "chloramines": chloramines,
    "sulfate": sulfate,
    "conductivity": conductivity,
    "organic_carbon": organic_carbon,
    "trihalomethanes": trihalomethanes,
    "turbidity": turbidity,
})

# --- Labeling logic based on WHO/EPA-style safe ranges ---
# Each condition contributes a "violation score"; too many violations -> unsafe.
violations = (
    ((df.ph < 6.5) | (df.ph > 8.5)).astype(int) +
    (df.solids > 40000).astype(int) +
    (df.chloramines > 10).astype(int) +
    (df.sulfate > 450).astype(int) +
    (df.trihalomethanes > 100).astype(int) +
    (df.turbidity > 6).astype(int) +
    (df.hardness > 350).astype(int)
)

# Add randomness so it's not a perfect rule (mimics real-world lab variance)
noise = np.random.normal(0, 0.6, N)
score = violations + noise
df["potability"] = (score < 1.5).astype(int)  # 1 = safe, 0 = unsafe

df.to_csv("water_quality.csv", index=False)
print("Dataset generated:", df.shape)
print(df["potability"].value_counts(normalize=True))
