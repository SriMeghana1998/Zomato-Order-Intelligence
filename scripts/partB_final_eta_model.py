import sys
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features import create_eta_pipeline


# Project paths
ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"

MODEL_DIR.mkdir(exist_ok=True)

# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

target = "delivery_time_min"

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# Calculate restaurant frequencies using training data only
freq_counts = X_train["restaurant_id"].value_counts()

# Selected Lasso model
lasso = Lasso(
    alpha=0.0215443469,
    max_iter=50000
)

pipeline = create_eta_pipeline(lasso, freq_counts)

print("Training final Lasso pipeline...")
pipeline.fit(X_train, y_train)

print("Training completed.")

# Evaluate the untouched test set exactly once
print("\nEvaluating final model on test data...")

predictions = pipeline.predict(X_test)

test_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
test_mae = float(mean_absolute_error(y_test, predictions))
test_r2 = float(r2_score(y_test, predictions))

# Save trained pipeline
joblib.dump(pipeline, MODEL_PATH, compress=3)

model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

# Calculate training data version
data_version = hashlib.sha256(
    TRAIN_PATH.read_bytes()
).hexdigest()

# Update the reserved FINAL experiment-log row
log_df = pd.read_csv(LOG_PATH)

final_rows = log_df.index[log_df["run_id"] == "FINAL"].tolist()

if len(final_rows) != 1:
    raise ValueError(
        f"Expected exactly one FINAL row, found {len(final_rows)}"
    )

idx = final_rows[0]

log_df.loc[idx, "model"] = "Lasso"
log_df.loc[idx, "data_version"] = data_version
log_df.loc[idx, "params_json"] = json.dumps({
    "alpha": 0.0215443469,
    "max_iter": 50000
})
log_df.loc[idx, "cv_rmse_mean"] = 5.9901
log_df.loc[idx, "cv_rmse_std"] = 0.1522
log_df.loc[idx, "val_rmse"] = 6.01
log_df.loc[idx, "test_rmse"] = test_rmse
log_df.loc[idx, "test_mae"] = test_mae
log_df.loc[idx, "test_r2"] = test_r2
log_df.loc[idx, "notes"] = (
    "Final Lasso refitted on all training data; "
    "test evaluated once; selected using validation results"
)

log_df.to_csv(LOG_PATH, index=False)

# Display results
print("\n========== FINAL MODEL RESULTS ==========")
print(f"Model: Lasso Regression")
print(f"Training rows: {len(X_train)}")
print(f"Test rows: {len(X_test)}")
print(f"Test RMSE: {test_rmse:.4f} minutes")
print(f"Test MAE: {test_mae:.4f} minutes")
print(f"Test R2: {test_r2:.4f}")
print(f"Model size: {model_size_mb:.2f} MB")
print(f"Saved model: {MODEL_PATH}")
print(f"Updated experiment log: {LOG_PATH}")

if model_size_mb >= 25:
    print("WARNING: Model exceeds the 25 MB size requirement.")
else:
    print("Model size requirement: PASSED")

# Display five predictions
print("\n========== FIVE TEST PREDICTIONS ==========")

preview = pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Predicted": predictions[:5]
})

preview["Error"] = preview["Actual"] - preview["Predicted"]

print(preview.round(2).to_string(index=False))

print("\nFinal model training and logging completed.")
