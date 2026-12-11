
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

orders = pd.read_csv("data/orders_cleaned.csv")
truth = pd.read_csv("data/anomaly_truth.csv")

# Ground truth: 1 means actual anomaly
orders["actual_anomaly"] = orders["order_id"].isin(
    truth["order_id"]
).astype(int)

print("Total orders:", len(orders))
print("Actual anomalies:", orders["actual_anomaly"].sum())

# --------------------------------------------------
# 2. Evaluation function
# --------------------------------------------------

def evaluate_method(name, predictions):

    actual = orders["actual_anomaly"]

    tp = int(((predictions == 1) & (actual == 1)).sum())
    flagged = int(predictions.sum())

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    print(f"\n{name}")
    print("-" * 40)
    print("Flagged orders:", flagged)
    print("True Positives:", tp)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# --------------------------------------------------
# 3. Method 1: Z-score
# --------------------------------------------------

values = orders["order_value_inr"]

z_scores = (
    values - values.mean()
) / values.std(ddof=0)

z_predictions = (z_scores.abs() > 3).astype(int)

evaluate_method("Z-SCORE METHOD", z_predictions)


# --------------------------------------------------
# 4. Method 2: IQR
# --------------------------------------------------

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)

iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

iqr_predictions = (
    (values < lower_limit) |
    (values > upper_limit)
).astype(int)

evaluate_method("IQR METHOD", iqr_predictions)

print("\nIQR lower limit:", round(lower_limit, 2))
print("IQR upper limit:", round(upper_limit, 2))


# --------------------------------------------------
# 5. Method 3: Isolation Forest
# --------------------------------------------------

features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

X = orders[features]

# Median imputation
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# Isolation Forest
model = IsolationForest(
    contamination=0.01,
    random_state=42
)

model.fit(X_imputed)

# -1 means anomaly; 1 means normal
if_predictions = (
    model.predict(X_imputed) == -1
).astype(int)

evaluate_method(
    "ISOLATION FOREST (1%)",
    if_predictions
)

print("\nTask 3 anomaly detection completed.")


# --------------------------------------------------
# 6. Contamination sensitivity analysis
# --------------------------------------------------

print("\nISOLATION FOREST SENSITIVITY ANALYSIS")

sensitivity_results = []

for contamination in [0.005, 0.01, 0.02]:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    model.fit(X_imputed)

    predictions = (
        model.predict(X_imputed) == -1
    ).astype(int)

    actual = orders["actual_anomaly"]

    tp = int(((predictions == 1) & (actual == 1)).sum())

    sensitivity_results.append({
        "Contamination": contamination,
        "Flagged": int(predictions.sum()),
        "True_Positives": tp,
        "Precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "Recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            actual, predictions, zero_division=0
        )
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print(
    sensitivity_df.to_string(
        index=False,
        formatters={
            "Contamination": "{:.3f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)

print("\nTask 4 sensitivity analysis completed.")
