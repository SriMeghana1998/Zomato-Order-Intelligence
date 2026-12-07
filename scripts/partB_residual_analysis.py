
import sys
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# File paths
MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
TEST_PATH = ROOT / "data" / "test.csv"
OUTPUT_PATH = ROOT / "experiments" / "eta_test_residuals.csv"
REPORT_PATH = ROOT / "reports" / "partB_residual_analysis.md"

# Load the already-trained model and test data
pipeline = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_PATH)

X_test = test_df.drop(columns=["delivery_time_min"])
actual = test_df["delivery_time_min"].to_numpy()

# Generate predictions for diagnostic analysis only
predicted = pipeline.predict(X_test)

# Residual = actual - predicted
results = test_df[["city", "distance_km"]].copy()
results["actual"] = actual
results["predicted"] = predicted
results["residual"] = actual - predicted
results["absolute_error"] = np.abs(results["residual"])

# Save row-level diagnostic results
results.to_csv(OUTPUT_PATH, index=False)

# Overall residual statistics
residual_mean = results["residual"].mean()
residual_std = results["residual"].std()
mae = results["absolute_error"].mean()

# Helper function for segment metrics
def calculate_metrics(data, segment_name):
    return {
        "Segment": segment_name,
        "Orders": len(data),
        "RMSE": np.sqrt(
            mean_squared_error(data["actual"], data["predicted"])
        ),
        "Residual Mean": data["residual"].mean(),
        "Residual Std": data["residual"].std()
    }

# City-level analysis
city_rows = []

for city, group in results.groupby("city"):
    city_rows.append(calculate_metrics(group, city))

city_table = pd.DataFrame(city_rows)

# Distance bands: short <= 3 km,
# medium > 3 and <= 7 km,
# long > 7 km
results["distance_band"] = pd.cut(
    results["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["Short (<=3 km)", "Medium (>3-7 km)", "Long (>7 km)"]
)

distance_rows = []

for band in [
    "Short (<=3 km)",
    "Medium (>3-7 km)",
    "Long (>7 km)"
]:
    group = results[results["distance_band"] == band]
    distance_rows.append(calculate_metrics(group, band))

# Missing distance is excluded from the three bands
missing_group = results[results["distance_km"].isna()]

distance_rows.append(
    calculate_metrics(missing_group, "Distance missing")
)

distance_table = pd.DataFrame(distance_rows)

# Model file SHA-256
model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()

# Display results
print("\n========== OVERALL RESIDUAL ANALYSIS ==========")
print(f"Test orders: {len(results)}")
print(f"Residual mean: {residual_mean:.4f} minutes")
print(f"Residual standard deviation: {residual_std:.4f} minutes")
print(f"Mean absolute error: {mae:.4f} minutes")

print("\n========== RMSE BY CITY ==========")
print(city_table.round(3).to_string(index=False))

print("\n========== RMSE BY DISTANCE BAND ==========")
print(distance_table.round(3).to_string(index=False))

print("\n========== MODEL ARTEFACT ==========")
print(f"Model SHA-256: {model_hash}")
print(f"Model size: {MODEL_PATH.stat().st_size / (1024 * 1024):.4f} MB")

# Create Markdown report
report = f"""# Part B — ETA Residual and Segment Analysis

## Overall residual analysis

Residual is defined as actual delivery time minus predicted delivery time.

| Metric | Result |
|---|---:|
| Test orders | {len(results)} |
| Residual mean | {residual_mean:.4f} minutes |
| Residual standard deviation | {residual_std:.4f} minutes |
| Mean absolute error | {mae:.4f} minutes |

A typical prediction is approximately {mae:.2f} minutes away from the actual delivery time on average, measured by MAE.

## RMSE by city

{city_table.round(3).to_markdown(index=False)}

## RMSE by distance band

Distance bands use these cut points:
- Short: distance <= 3 km
- Medium: distance > 3 km and <= 7 km
- Long: distance > 7 km

Orders with missing distance are excluded from these three bands and reported separately.

{distance_table.round(3).to_markdown(index=False)}

## Interpretation

Compare residual standard deviation across the short, medium and long distance bands to determine whether error spread widens with distance. The segment with the highest RMSE is the least reliable by prediction error magnitude.

The model provides a useful average ETA, but individual delivery times can vary due to operational conditions and information not available at prediction time. Estimates for the least reliable segment should be presented with additional uncertainty rather than as exact arrival times.

## Model artefact

- Model: Lasso Regression
- File: models/eta_pipeline.joblib
- SHA-256: `{model_hash}`
- Size: {MODEL_PATH.stat().st_size / (1024 * 1024):.4f} MB

Only load model artefacts from trusted sources.
"""

REPORT_PATH.write_text(report, encoding="utf-8")

print("\nResidual analysis completed.")
print(f"Diagnostic CSV: {OUTPUT_PATH}")
print(f"Markdown report: {REPORT_PATH}")
