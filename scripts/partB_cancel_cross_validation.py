from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES

RANDOM_STATE = 42
TARGET = "cancelled"

def make_preprocessor():
    numeric_features = NUMERIC_FEATURES + ["prep_time_min", "rider_load"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

def make_pipeline(model, freq_counts, use_smote=False):
    feature_step = (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    )

    preprocessing_step = ("preprocessing", make_preprocessor())

    if use_smote:
        return ImbPipeline([
            feature_step,
            preprocessing_step,
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", model),
        ])

    return Pipeline([
        feature_step,
        preprocessing_step,
        ("model", model),
    ])

def get_models(y_train):
    counts = y_train.value_counts()
    total = len(y_train)

    class_weights = {
        0: total / (2 * counts[0]),
        1: total / (2 * counts[1]),
    }

    positive_weight = counts[0] / counts[1]

    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            False,
        ),
        "Weighted Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight=class_weights,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "SMOTE Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            True,
        ),
        "Balanced Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=5,
                max_features=0.8,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=2,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=positive_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=2,
                tree_method="hist",
            ),
            False,
        ),
    }

def main():
    train_path = PROJECT_ROOT / "data" / "train.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")

    df = pd.read_csv(train_path)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    y = df[TARGET].astype(int)

    # Explicitly remove target and post-outcome leakage columns.
    excluded = [
        TARGET,
        "refund_issued",
        "delivery_time_min",
    ]
    X = df.drop(columns=excluded, errors="ignore")

    print("=" * 70)
    print("TASK 12: FIVE-MODEL STRATIFIED CROSS-VALIDATION")
    print("=" * 70)
    print(f"Training rows: {len(df)}")
    print(f"Non-cancellations: {(y == 0).sum()}")
    print(f"Cancellations: {(y == 1).sum()}")
    print(f"Cancellation rate: {y.mean():.4f}")

    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Generate folds once and reuse the exact same folds for every model.
    folds = list(splitter.split(X, y))

    fold_rows = []

    for model_name in [
        "Logistic Regression",
        "Weighted Logistic Regression",
        "SMOTE Logistic Regression",
        "Balanced Random Forest",
        "XGBoost",
    ]:
        print(f"\nRunning: {model_name}")

        for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
            X_fold_train = X.iloc[train_idx].copy()
            X_fold_valid = X.iloc[valid_idx].copy()
            y_fold_train = y.iloc[train_idx].copy()
            y_fold_valid = y.iloc[valid_idx].copy()

            # Compute restaurant frequencies using this fold's training data only.
            freq_counts = X_fold_train["restaurant_id"].value_counts()

            model, use_smote = get_models(y_fold_train)[model_name]

            pipeline = make_pipeline(
                clone(model),
                freq_counts,
                use_smote=use_smote,
            )

            pipeline.fit(X_fold_train, y_fold_train)

            probabilities = pipeline.predict_proba(X_fold_valid)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            fold_result = {
                "model": model_name,
                "fold": fold_number,
                "precision": precision_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "pr_auc": average_precision_score(
                    y_fold_valid, probabilities
                ),
                "roc_auc": roc_auc_score(
                    y_fold_valid, probabilities
                ),
            }

            fold_rows.append(fold_result)

            print(
                f"  Fold {fold_number}/5 | "
                f"PR-AUC: {fold_result['pr_auc']:.4f} | "
                f"Precision: {fold_result['precision']:.4f} | "
                f"Recall: {fold_result['recall']:.4f}"
            )

    fold_df = pd.DataFrame(fold_rows)

    metric_columns = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
    ]

    summary_rows = []

    for model_name, group in fold_df.groupby("model", sort=False):
        row = {"model": model_name}

        for metric in metric_columns:
            row[f"mean_{metric}"] = group[metric].mean()

        row["std_pr_auc"] = group["pr_auc"].std(ddof=1)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(
        "mean_pr_auc",
        ascending=False
    ).reset_index(drop=True)

    output_dir = PROJECT_ROOT / "experiments"
    output_dir.mkdir(exist_ok=True)

    fold_path = output_dir / "cancel_cv_fold_metrics.csv"
    summary_path = output_dir / "cancel_cv_results.csv"

    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    display_columns = [
        "model",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "mean_pr_auc",
        "std_pr_auc",
        "mean_roc_auc",
    ]

    print(summary_df[display_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    ))

    best = summary_df.iloc[0]
    best_name = best["model"]
    best_pr_auc = best["mean_pr_auc"]
    best_std = best["std_pr_auc"]

    print("\n" + "=" * 70)
    print("MODEL SELECTION")
    print("=" * 70)
    print(f"Best model by mean PR-AUC: {best_name}")
    print(f"Mean PR-AUC: {best_pr_auc:.4f}")
    print(f"PR-AUC fold standard deviation: {best_std:.4f}")

    if len(summary_df) > 1:
        second_pr_auc = summary_df.iloc[1]["mean_pr_auc"]
        difference = best_pr_auc - second_pr_auc

        print(f"Difference from second-best model: {difference:.4f}")

        if difference < best_std:
            print(
                "NEAR-TIE: The difference between the top two mean "
                "PR-AUC scores is smaller than the best model's "
                "fold-level PR-AUC standard deviation."
            )
        else:
            print(
                "The best model's PR-AUC lead exceeds its "
                "fold-level PR-AUC standard deviation."
            )

    print(f"\nSaved fold metrics: {fold_path}")
    print(f"Saved summary: {summary_path}")
    print("\nTask 12 cross-validation completed.")

if __name__ == "__main__":
    main()
