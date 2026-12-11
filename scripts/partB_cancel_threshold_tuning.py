
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
)

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def create_preprocessor():
    numeric_features = NUMERIC_FEATURES + [
        "prep_time_min",
        "rider_load",
    ]

    categorical_features = CATEGORICAL_FEATURES

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                drop="first",
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def calculate_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (total_cost / len(y_true)) * 1000

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "total_cost_inr": int(total_cost),
        "cost_inr_per_1000": float(cost_per_1000),
    }


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    target = "cancelled"
    excluded = [
        target,
        "refund_issued",
        "delivery_time_min",
    ]

    y_train = train[target].astype(int).to_numpy()
    y_test = test[target].astype(int).to_numpy()

    X_train_raw = train.drop(columns=excluded)
    X_test_raw = test.drop(columns=excluded)

    # Generate out-of-fold probabilities.
    # Every order receives a prediction from a model that did not
    # train on that order.
    oof_probabilities = np.zeros(len(train), dtype=float)

    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    for fold, (fit_idx, valid_idx) in enumerate(
        splitter.split(X_train_raw, y_train),
        start=1,
    ):
        X_fold_train_raw = X_train_raw.iloc[fit_idx]
        X_fold_valid_raw = X_train_raw.iloc[valid_idx]

        y_fold_train = y_train[fit_idx]

        # Frequency counts are learned from this fold's training data only.
        freq_counts = (
            X_fold_train_raw["restaurant_id"]
            .value_counts()
        )

        X_fold_train = build_features(
            X_fold_train_raw,
            freq_counts,
        )

        X_fold_valid = build_features(
            X_fold_valid_raw,
            freq_counts,
        )

        preprocessor = create_preprocessor()

        X_fold_train_transformed = preprocessor.fit_transform(
            X_fold_train
        )

        X_fold_valid_transformed = preprocessor.transform(
            X_fold_valid
        )

        model = LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

        model.fit(
            X_fold_train_transformed,
            y_fold_train,
        )

        oof_probabilities[valid_idx] = model.predict_proba(
            X_fold_valid_transformed
        )[:, 1]

        print(
            f"Fold {fold}: "
            f"training rows={len(fit_idx)}, "
            f"validation rows={len(valid_idx)}"
        )

    assert np.all(oof_probabilities > 0)
    assert np.all(oof_probabilities < 1)

    print("\nOUT-OF-FOLD VALIDATION")
    print("----------------------")
    print(f"OOF rows: {len(oof_probabilities)}")
    print(
        "OOF PR-AUC:",
        f"{average_precision_score(y_train, oof_probabilities):.4f}",
    )
    print(
        "OOF ROC-AUC:",
        f"{roc_auc_score(y_train, oof_probabilities):.4f}",
    )

    # Sweep all required thresholds using training OOF predictions only.
    sweep_results = []

    for threshold in THRESHOLDS:
        result = calculate_cost(
            y_train,
            oof_probabilities,
            threshold,
        )
        sweep_results.append(result)

    sweep_df = pd.DataFrame(sweep_results)

    # In case of equal costs, choose the first (lowest) threshold.
    best_row = sweep_df.loc[
        sweep_df["cost_inr_per_1000"].idxmin()
    ]

    best_threshold = float(best_row["threshold"])

    print("\nBEST TRAINING OOF THRESHOLD")
    print("---------------------------")
    print(f"Selected threshold: {best_threshold:.2f}")
    print(
        "OOF cost per 1,000 orders: "
        f"INR {best_row['cost_inr_per_1000']:.2f}"
    )

    # Save the full sweep.
    experiments_dir = ROOT / "experiments"
    experiments_dir.mkdir(exist_ok=True)

    sweep_path = experiments_dir / "cancel_threshold_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)

    # Fit the selected logistic model on all training rows.
    # The test set is transformed and scored only after threshold selection.
    freq_counts = train["restaurant_id"].value_counts()

    X_train_features = build_features(
        X_train_raw,
        freq_counts,
    )

    X_test_features = build_features(
        X_test_raw,
        freq_counts,
    )

    final_preprocessor = create_preprocessor()

    X_train_transformed = final_preprocessor.fit_transform(
        X_train_features
    )

    X_test_transformed = final_preprocessor.transform(
        X_test_features
    )

    final_model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    final_model.fit(
        X_train_transformed,
        y_train,
    )

    test_probabilities = final_model.predict_proba(
        X_test_transformed
    )[:, 1]

    # Evaluate the fixed OOF-selected threshold and the default 0.50.
    selected_test_result = calculate_cost(
        y_test,
        test_probabilities,
        best_threshold,
    )

    default_test_result = calculate_cost(
        y_test,
        test_probabilities,
        0.50,
    )

    print("\nTEST SET COMPARISON")
    print("-------------------")

    for name, result in [
        ("Selected OOF threshold", selected_test_result),
        ("Default threshold 0.50", default_test_result),
    ]:
        print(f"\n{name}")
        print(f"Threshold: {result['threshold']:.2f}")
        print(
            "Confusion matrix: "
            f"[[{result['tn']}, {result['fp']}], "
            f"[{result['fn']}, {result['tp']}]]"
        )
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(
            "Cost per 1,000 orders: "
            f"INR {result['cost_inr_per_1000']:.2f}"
        )

    # Save selected threshold and supporting information.
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    threshold_artifact = {
        "model": "LogisticRegression",
        "positive_class": 1,
        "threshold": best_threshold,
        "threshold_selection": (
            "Minimum business cost on stratified 5-fold "
            "out-of-fold training probabilities"
        ),
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "threshold_min": 0.05,
        "threshold_max": 0.95,
        "threshold_step": 0.01,
        "random_state": RANDOM_STATE,
        "cv_splits": 5,
        "oof_cost_inr_per_1000": float(
            best_row["cost_inr_per_1000"]
        ),
    }

    threshold_path = models_dir / "cancel_threshold.json"

    threshold_path.write_text(
        json.dumps(threshold_artifact, indent=4),
        encoding="utf-8",
    )

    test_results_df = pd.DataFrame(
        [
            {
                "evaluation": "OOF-selected threshold",
                **selected_test_result,
            },
            {
                "evaluation": "Default 0.50 threshold",
                **default_test_result,
            },
        ]
    )

    test_results_df.to_csv(
        experiments_dir / "cancel_threshold_test_results.csv",
        index=False,
    )

    print("\nSAVED ARTIFACTS")
    print("---------------")
    print("experiments/cancel_threshold_sweep.csv")
    print("experiments/cancel_threshold_test_results.csv")
    print("models/cancel_threshold.json")


if __name__ == "__main__":
    main()
