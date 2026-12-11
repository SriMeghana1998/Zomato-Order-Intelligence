
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET = "cancelled"

# Cancellation-specific feature set used in Stage 2.
NUMERIC_COLUMNS = NUMERIC_FEATURES + [
    "prep_time_min",
    "rider_load",
]

CATEGORICAL_COLUMNS = CATEGORICAL_FEATURES

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

EXCLUDED_COLUMNS = [
    TARGET,
    "refund_issued",
    "delivery_time_min",
]


def make_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
    ])


def to_dense_float32(matrix):

    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    return np.asarray(matrix, dtype=np.float32)


def main():

    print("Loading datasets...")

    train_df = pd.read_csv(ROOT / "data" / "train.csv")
    test_df = pd.read_csv(ROOT / "data" / "test.csv")

    y = train_df[TARGET].astype(int)

    # Split training data into fit and validation portions.
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
        train_df,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Test data is kept separate for final evaluation.
    X_test_raw = test_df
    y_test = test_df[TARGET].astype(int)

    # Restaurant frequencies are calculated ONLY from fit data.
    freq_counts = (
        X_fit_raw["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    print("Building features...")

    fit_fe = build_features(X_fit_raw, freq_counts)
    val_fe = build_features(X_val_raw, freq_counts)
    test_fe = build_features(X_test_raw, freq_counts)

    # Select exactly the same cancellation features as Stage 2.
    X_fit = fit_fe[FEATURE_COLUMNS]
    X_val = val_fe[FEATURE_COLUMNS]
    X_test = test_fe[FEATURE_COLUMNS]

    # Leakage checks.
    assert "refund_issued" not in FEATURE_COLUMNS
    assert "delivery_time_min" not in FEATURE_COLUMNS
    assert TARGET not in FEATURE_COLUMNS

    # Fit preprocessing ONLY on the fit portion.
    preprocessor = make_preprocessor()

    X_fit_processed = to_dense_float32(
        preprocessor.fit_transform(X_fit)
    )

    X_val_processed = to_dense_float32(
        preprocessor.transform(X_val)
    )

    X_test_processed = to_dense_float32(
        preprocessor.transform(X_test)
    )

    y_fit = y_fit.to_numpy(dtype=np.float32)
    y_val = y_val.to_numpy(dtype=np.float32)
    y_test = y_test.to_numpy(dtype=np.float32)

    # Validate dimensions and numerical values.
    input_dim = X_fit_processed.shape[1]

    assert X_fit_processed.shape[0] == len(y_fit)
    assert X_val_processed.shape[0] == len(y_val)
    assert X_test_processed.shape[0] == len(y_test)

    assert X_fit_processed.shape[1] == input_dim
    assert X_val_processed.shape[1] == input_dim
    assert X_test_processed.shape[1] == input_dim

    assert np.isfinite(X_fit_processed).all()
    assert np.isfinite(X_val_processed).all()
    assert np.isfinite(X_test_processed).all()

    # Positive-class weighting for Task 19.
    negative_count = int((y_fit == 0).sum())
    positive_count = int((y_fit == 1).sum())

    pos_weight = negative_count / positive_count

    # Save processed datasets.
    experiments_dir = ROOT / "experiments"
    experiments_dir.mkdir(exist_ok=True)

    np.savez_compressed(
        experiments_dir / "cancel_neural_data.npz",
        X_fit=X_fit_processed,
        X_val=X_val_processed,
        X_test=X_test_processed,
        y_fit=y_fit,
        y_val=y_val,
        y_test=y_test,
    )

    # Save preprocessing object for reproducibility.
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "freq_counts": freq_counts,
            "feature_columns": FEATURE_COLUMNS,
        },
        models_dir / "cancel_neural_preprocessor.joblib",
    )

    summary = {
        "random_state": RANDOM_STATE,
        "validation_fraction": 0.20,
        "input_features_before_encoding": len(FEATURE_COLUMNS),
        "input_features_after_encoding": int(input_dim),
        "fit_rows": len(y_fit),
        "validation_rows": len(y_val),
        "test_rows": len(y_test),
        "fit_cancelled": positive_count,
        "fit_not_cancelled": negative_count,
        "validation_cancelled": int(y_val.sum()),
        "test_cancelled": int(y_test.sum()),
        "positive_class_weight": float(pos_weight),
        "leakage_columns_excluded": EXCLUDED_COLUMNS,
        "preprocessing_fitted_on": "fit portion only",
        "restaurant_frequency_fitted_on": "fit portion only",
    }

    with open(
        experiments_dir / "cancel_neural_data_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTASK 17 — DATA PREPARATION COMPLETE")
    print("-----------------------------------")
    print("Fit shape:", X_fit_processed.shape)
    print("Validation shape:", X_val_processed.shape)
    print("Test shape:", X_test_processed.shape)
    print("Fit cancellation count:", positive_count)
    print("Fit non-cancellation count:", negative_count)
    print(f"Positive class weight: {pos_weight:.4f}")
    print("Leakage exclusions:", EXCLUDED_COLUMNS)

    print("\nPREPROCESSING VALIDATION: PASSED")
    print("Feature dimensions consistent: PASSED")
    print("No missing/infinite transformed values: PASSED")
    print("Fit-only preprocessing: PASSED")
    print("Fit-only restaurant frequency counts: PASSED")

    print("\nSaved:")
    print("experiments/cancel_neural_data.npz")
    print("experiments/cancel_neural_data_summary.json")
    print("models/cancel_neural_preprocessor.joblib")


if __name__ == "__main__":
    main()
