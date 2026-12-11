
from pathlib import Path
import sys
import warnings

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def main():

    train_path = PROJECT_ROOT / "data" / "train.csv"

    df = pd.read_csv(train_path)

    y = df[TARGET].astype(int)

    excluded = [
        TARGET,
        "refund_issued",
        "delivery_time_min",
    ]

    X = df.drop(columns=excluded, errors="ignore")

    # Training-only restaurant frequency counts.
    freq_counts = X["restaurant_id"].value_counts()

    # Same baseline model selected by Task 12 mean PR-AUC.
    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocessing", make_preprocessor()),
        ("model", model),
    ])

    print("Training final cancellation pipeline...")
    pipeline.fit(X, y)

    # Save final pipeline.
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    output_path = models_dir / "cancel_pipeline.joblib"

    joblib.dump(pipeline, output_path)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    print("\nPIPELINE DETAILS")
    print("First step:", pipeline.steps[0][0])
    print("Second step:", pipeline.steps[1][0])
    print("Final step:", pipeline.steps[2][0])
    print("Training rows:", len(X))
    print(f"File size: {file_size_mb:.2f} MB")

    assert pipeline.steps[0][0] == "feature_engineering"
    assert file_size_mb < 25

    # Reload and verify the saved artifact.
    loaded_pipeline = joblib.load(output_path)

    sample_predictions = loaded_pipeline.predict_proba(
        X.head(5)
    )[:, 1]

    assert len(sample_predictions) == 5
    assert ((sample_predictions >= 0) &
            (sample_predictions <= 1)).all()

    print("\nRELOAD TEST PASSED")
    print("Sample cancellation probabilities:")
    print(sample_predictions)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
