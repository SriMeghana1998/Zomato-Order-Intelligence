import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

from src.features import (
    build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES
)

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

# Fit restaurant-frequency counts on training data only.
freq_counts = train["restaurant_id"].value_counts().to_dict()

train_fe = build_features(train, freq_counts)
test_fe = build_features(test, freq_counts)

# Cancellation-specific features. Do not use post-outcome fields.
numeric_features = NUMERIC_FEATURES + [
    "prep_time_min",
    "rider_load"
]
categorical_features = CATEGORICAL_FEATURES
feature_columns = numeric_features + categorical_features

X_train = train_fe[feature_columns]
X_test = test_fe[feature_columns]
y_train = train["cancelled"]
y_test = test["cancelled"]

assert "refund_issued" not in feature_columns
assert "delivery_time_min" not in feature_columns
assert "cancelled" not in feature_columns

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

class_counts = y_train.value_counts()
n = len(y_train)

inverse_frequency_weights = {
    0: n / (2 * class_counts[0]),
    1: n / (2 * class_counts[1])
}

models = {
    "Default Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),
    "Class-Weighted Logistic Regression": LogisticRegression(
        class_weight=inverse_frequency_weights,
        max_iter=2000,
        random_state=RANDOM_STATE
    )
}

results = []
prediction_output = pd.DataFrame({
    "order_id": test["order_id"],
    "actual_cancelled": y_test
})

for name, classifier in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    # Metrics calculated directly from the confusion matrix.
    manual_precision = tp / (tp + fp) if tp + fp else 0.0
    manual_recall = tp / (tp + fn) if tp + fn else 0.0
    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if manual_precision + manual_recall else 0.0
    )

    sklearn_precision = precision_score(
        y_test, predictions, zero_division=0
    )
    sklearn_recall = recall_score(
        y_test, predictions, zero_division=0
    )
    sklearn_f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    assert np.isclose(manual_precision, sklearn_precision)
    assert np.isclose(manual_recall, sklearn_recall)
    assert np.isclose(manual_f1, sklearn_f1)

    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print([[int(tn), int(fp)], [int(fn), int(tp)]])
    print(f"Precision: {manual_precision:.4f}")
    print(f"Recall:    {manual_recall:.4f}")
    print(f"F1:        {manual_f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print("Manual metric assertions: PASSED")

    results.append({
        "model": name,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": manual_precision,
        "recall": manual_recall,
        "f1": manual_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    })

    prediction_output[name + "_probability"] = probabilities
    prediction_output[name + "_prediction"] = predictions

    if name == "Default Logistic Regression":
        default_probabilities = probabilities
        default_predictions = predictions
    else:
        weighted_probabilities = probabilities
        weighted_predictions = predictions

print("\nINVERSE-FREQUENCY CLASS WEIGHTS")
print(inverse_frequency_weights)

print("\nFIVE TEST ORDERS — DEFAULT LOGISTIC REGRESSION")
five = pd.DataFrame({
    "order_id": test["order_id"].head(5),
    "actual_cancelled": y_test.head(5).values,
    "predicted_class": default_predictions[:5],
    "cancellation_probability": default_probabilities[:5]
})
print(five.to_string(index=False))

print("\nFIVE TEST ORDERS — CLASS-WEIGHTED LOGISTIC REGRESSION")
five_weighted = pd.DataFrame({
    "order_id": test["order_id"].head(5),
    "actual_cancelled": y_test.head(5).values,
    "predicted_class": weighted_predictions[:5],
    "cancellation_probability": weighted_probabilities[:5]
})
print(five_weighted.to_string(index=False))

experiments_dir = ROOT / "experiments"
experiments_dir.mkdir(exist_ok=True)

pd.DataFrame(results).to_csv(
    experiments_dir / "cancel_logistic_results.csv",
    index=False
)
prediction_output.to_csv(
    experiments_dir / "cancel_logistic_predictions.csv",
    index=False
)

print("\nSaved:")
print("experiments/cancel_logistic_results.csv")
print("experiments/cancel_logistic_predictions.csv")
