import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

TRAIN_FILE = PROJECT_ROOT / "data" / "train.csv"
COEFFICIENT_FILE = PROJECT_ROOT / "experiments" / "linear_regression_coefficients.csv"
REPORT_FILE = PROJECT_ROOT / "reports" / "partB_linear_diagnostics.md"


def main():

    print("Loading training data...")

    train_df = pd.read_csv(TRAIN_FILE)

    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    diagnostic_numeric = [
        feature for feature in NUMERIC_FEATURES
        if feature != "is_rainy"
    ]

    diagnostic_preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                diagnostic_numeric,
            ),
            (
                "categorical",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(
                        drop="first",
                        handle_unknown="ignore",
                    )),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(steps=[
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocessing", diagnostic_preprocessor),
        ("model", LinearRegression()),
    ])

    X_train = train_df.drop(columns=["delivery_time_min"])
    y_train = train_df["delivery_time_min"]

    print("Fitting Linear Regression on the training data...")
    pipeline.fit(X_train, y_train)

    feature_engineering = pipeline.named_steps["feature_engineering"]
    preprocessor = pipeline.named_steps["preprocessing"]

    engineered_train = feature_engineering.transform(X_train)
    transformed_train = preprocessor.transform(engineered_train)

    if hasattr(transformed_train, "toarray"):
        transformed_train = transformed_train.toarray()

    feature_names = preprocessor.get_feature_names_out()

    design_matrix = np.column_stack([
        np.ones(transformed_train.shape[0]),
        transformed_train,
    ])

    matrix_rank = np.linalg.matrix_rank(design_matrix)
    design_columns = design_matrix.shape[1]
    is_full_rank = matrix_rank == design_columns

    linear_model = pipeline.named_steps["model"]

    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": linear_model.coef_,
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    COEFFICIENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    coefficients.to_csv(COEFFICIENT_FILE, index=False)

    positive = (
        coefficients[coefficients["coefficient"] > 0]
        .sort_values("coefficient", ascending=False)
        .head(10)
    )

    negative = (
        coefficients[coefficients["coefficient"] < 0]
        .sort_values("coefficient")
        .head(10)
    )

    def markdown_table(data):
        if data.empty:
            return "No coefficients in this group."

        return data[["feature", "coefficient"]].to_markdown(
            index=False,
            floatfmt=".4f",
        )

    rank_status = (
        "PASS - design matrix is full rank."
        if is_full_rank
        else "CHECK REQUIRED - design matrix is not full rank."
    )

    report = f"""# Linear Regression Diagnostics

## 1. Design Matrix Rank Verification

| Metric | Result |
|---|---:|
| Training rows | {len(train_df)} |
| Original numerical features | {len(NUMERIC_FEATURES)} |
| Original categorical features | {len(CATEGORICAL_FEATURES)} |
| Numerical features used in diagnostics | {len(diagnostic_numeric)} |
| Transformed feature columns | {transformed_train.shape[1]} |
| Columns including intercept | {design_columns} |
| Matrix rank | {matrix_rank} |
| Full rank verification | {rank_status} |

The design matrix includes an intercept column. Full rank requires
the matrix rank to equal the total number of columns.

The is_rainy feature was excluded from this diagnostic model because
it is exactly derivable from the weather dummy variables. It remains
available in feature engineering for the distance-rain interaction.

## 2. Coefficient Interpretation

Numerical features were standardized. Their coefficients represent
the estimated change in delivery time, in minutes, for a one-standard-
deviation increase in the feature, holding other transformed features
constant.

Categorical coefficients represent differences from their reference
categories. Positive coefficients indicate longer predicted delivery
times; negative coefficients indicate shorter predicted delivery times.
These associations do not establish causation.

### Ten strongest positive coefficients

{markdown_table(positive)}

### Ten strongest negative coefficients

{markdown_table(negative)}

## 3. Output Files

- experiments/linear_regression_coefficients.csv
- reports/partB_linear_diagnostics.md

## 4. Conclusion

{rank_status}
"""

    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\nDESIGN MATRIX CHECK")
    print("-------------------")
    print(f"Rows: {design_matrix.shape[0]}")
    print(f"Columns including intercept: {design_columns}")
    print(f"Matrix rank: {matrix_rank}")
    print(f"Full rank: {is_full_rank}")

    print("\nTOP POSITIVE COEFFICIENTS")
    print(positive[["feature", "coefficient"]].to_string(index=False))

    print("\nTOP NEGATIVE COEFFICIENTS")
    print(negative[["feature", "coefficient"]].to_string(index=False))

    print("\nSaved coefficient table:", COEFFICIENT_FILE)
    print("Saved diagnostic report:", REPORT_FILE)


if __name__ == "__main__":
    main()