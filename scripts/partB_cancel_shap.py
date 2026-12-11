
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import shap
from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

RANDOM_STATE = 42
TARGET = "cancelled"


def make_preprocessor():
    numeric_features = NUMERIC_FEATURES + [
        "prep_time_min",
        "rider_load",
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def to_dense(values):
    if sparse.issparse(values):
        return values.toarray()
    return np.asarray(values)


def main():

    train_path = PROJECT_ROOT / "data" / "train.csv"
    test_path = PROJECT_ROOT / "data" / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    y_train = train_df[TARGET].astype(int)

    excluded = [
        TARGET,
        "refund_issued",
        "delivery_time_min",
    ]

    X_train = train_df.drop(columns=excluded, errors="ignore")
    X_test = test_df.drop(columns=excluded, errors="ignore")

    # Calculate restaurant frequencies using training data only.
    freq_counts = X_train["restaurant_id"].value_counts()

    # Apply the same feature engineering used in Task 12.
    X_train_features = build_features(X_train, freq_counts)
    X_test_features = build_features(X_test, freq_counts)

    # Fit preprocessing on training data only.
    preprocessor = make_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train_features)
    X_test_processed = preprocessor.transform(X_test_features)

    X_train_processed = to_dense(X_train_processed)
    X_test_processed = to_dense(X_test_processed)

    feature_names = preprocessor.get_feature_names_out()

    # Same XGBoost configuration as Task 12.
    counts = y_train.value_counts()
    positive_weight = counts[0] / counts[1]

    model = XGBClassifier(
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
    )

    print("Fitting XGBoost explanation model...")
    model.fit(X_train_processed, y_train)

    # Predicted cancellation probabilities for test orders.
    probabilities = model.predict_proba(X_test_processed)[:, 1]

    # SHAP TreeExplainer explains raw log-odds margins.
    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(
        model,
        model_output="raw",
    )

    explanation = explainer(X_test_processed)

    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values).reshape(-1)

    raw_margins = model.predict(
        X_test_processed,
        output_margin=True,
    ).reshape(-1)

    # Verify SHAP additivity for the selected orders below.
    # Global importance across all test orders.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    top_five = importance_df.head(5)

    # Select highest-risk, median-risk and lowest-risk test orders.
    highest_idx = int(np.argmax(probabilities))
    lowest_idx = int(np.argmin(probabilities))

    median_probability = float(np.median(probabilities))
    median_idx = int(
        np.argmin(np.abs(probabilities - median_probability))
    )

    selected_orders = [
        ("Highest risk", highest_idx),
        ("Near median risk", median_idx),
        ("Lowest risk", lowest_idx),
    ]

    explanation_rows = []
    report_lines = []

    report_lines.extend([
        "# Task 15 — SHAP Explainability",
        "",
        "## Model and methodology",
        "",
        "- Explanation model: XGBoost classifier.",
        "- Configuration: same hyperparameters as Task 12.",
        "- Preprocessing: fitted on training data only.",
        "- Restaurant frequency: calculated from training data only.",
        "- Excluded leakage columns: `refund_issued`, `delivery_time_min`.",
        "- SHAP output: raw log-odds margin.",
        "- Random state: 42.",
        "",
        "XGBoost is used here as the tree-based explanation candidate. "
        "It does not replace the Logistic Regression model selected "
        "by Task 12 cross-validation.",
        "",
        "## Global feature importance — top five",
        "",
        "| Rank | Feature | Mean absolute SHAP |",
        "|---:|---|---:|",
    ])

    for rank, row in enumerate(
        top_five.itertuples(index=False),
        start=1,
    ):
        report_lines.append(
            f"| {rank} | {row.feature} | {row.mean_abs_shap:.6f} |"
        )

    report_lines.extend([
        "",
        "## Individual order explanations",
        "",
        "Positive SHAP values increase the model's cancellation "
        "log-odds; negative values decrease them.",
        "",
    ])

    for role, idx in selected_orders:

        order_id = (
            test_df.iloc[idx]["order_id"]
            if "order_id" in test_df.columns
            else idx
        )

        base_value = float(base_values[idx])
        margin = float(raw_margins[idx])

        reconstructed_margin = float(
            base_value + shap_values[idx].sum()
        )

        absolute_error = abs(
            reconstructed_margin - margin
        )

        # Required numerical additivity assertion.
        assert absolute_error < 1e-4, (
            f"SHAP additivity failed for {role}: "
            f"error={absolute_error}"
        )

        # Three strongest feature contributions for this order.
        top_three_indices = np.argsort(
            np.abs(shap_values[idx])
        )[::-1][:3]

        contributions = []

        for feature_idx in top_three_indices:
            feature = str(feature_names[feature_idx])
            contribution = float(shap_values[idx][feature_idx])

            contributions.append((feature, contribution))

            explanation_rows.append({
                "order_role": role,
                "test_row_index": idx,
                "order_id": order_id,
                "cancellation_probability": probabilities[idx],
                "base_value": base_value,
                "feature": feature,
                "shap_contribution": contribution,
                "raw_margin": margin,
                "reconstructed_margin": reconstructed_margin,
                "absolute_additivity_error": absolute_error,
            })

        report_lines.extend([
            f"### {role}",
            "",
            f"- Test row index: {idx}",
            f"- Order ID: {order_id}",
            f"- Predicted cancellation probability: "
            f"{probabilities[idx]:.6f}",
            f"- Base value: {base_value:.6f}",
            f"- Raw model margin: {margin:.6f}",
            f"- Reconstructed margin: {reconstructed_margin:.6f}",
            f"- Additivity absolute error: {absolute_error:.10f}",
            "",
            "| Feature | SHAP contribution |",
            "|---|---:|",
        ])

        for feature, contribution in contributions:
            report_lines.append(
                f"| {feature} | {contribution:+.6f} |"
            )

        upward = [
            feature for feature, value in contributions if value > 0
        ]
        downward = [
            feature for feature, value in contributions if value < 0
        ]

        sentence = (
            f"Operations interpretation: This order has a predicted "
            f"cancellation risk of {probabilities[idx]:.1%}; "
        )

        if upward:
            sentence += (
                "the strongest upward signals include "
                + ", ".join(upward)
                + ". "
            )

        if downward:
            sentence += (
                "The strongest downward signals include "
                + ", ".join(downward)
                + "."
            )

        report_lines.extend([
            "",
            sentence,
            "",
        ])

        print(
            f"{role}: probability={probabilities[idx]:.4f}, "
            f"additivity error={absolute_error:.10f}"
        )

    # Save artifacts.
    experiments_dir = PROJECT_ROOT / "experiments"
    reports_dir = PROJECT_ROOT / "reports"

    experiments_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    importance_path = (
        experiments_dir / "cancel_shap_global_importance.csv"
    )

    explanations_path = (
        experiments_dir / "cancel_shap_order_explanations.csv"
    )

    report_path = reports_dir / "partB_cancel_shap.md"

    importance_df.to_csv(importance_path, index=False)

    pd.DataFrame(explanation_rows).to_csv(
        explanations_path,
        index=False,
    )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nGLOBAL TOP FIVE FEATURES")
    print(top_five.to_string(index=False))

    print("\nALL THREE SHAP ADDITIVITY ASSERTIONS PASSED.")

    print("\nSAVED ARTIFACTS")
    print(importance_path)
    print(explanations_path)
    print(report_path)


if __name__ == "__main__":
    main()
