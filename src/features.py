import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "rating",
    "avg_prep_min",
    "restaurant_frequency",
    "hour",
    "hour_sin",
    "hour_cos",
    "is_peak_hour",
    "is_rainy",
    "distance_rain_interaction"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
    "distance_band"
]


def build_features(df, freq_counts):
    df = df.copy()
    # Load restaurant information
    project_root = Path(__file__).resolve().parents[1]
    restaurants = pd.read_csv(
        project_root / "data" / "restaurants.csv"
    )

    # Join restaurant information with orders
    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )
    # Treat price tier as a category, not a numerical value
    df["price_tier"] = df["price_tier"].astype("category")
    # Extract order hour
    df["hour"] = pd.to_datetime(df["order_ts"]).dt.hour

    # Identify peak hours (7 PM to 9 PM)
    df["is_peak_hour"] = df["hour"].between(19, 21).astype(int)

    # Convert hour into cyclical features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Encode restaurant frequency using training data counts
    df["restaurant_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # Identify rainy weather
    df["is_rainy"] = df["weather"].map({
    "clear": 0,
    "rain": 1,
    "heavy_rain": 1
    })

    # Interaction between distance and rainy weather
    df["distance_rain_interaction"] = (
        df["distance_km"] * df["is_rainy"]
    )

    # Categorise delivery distance
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    )

    return df
def create_preprocessor():
    # Numerical preprocessing
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor

def create_eta_pipeline(model, freq_counts):
    eta_pipeline = Pipeline(steps=[
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False
            )
        ),
        ("preprocessing", create_preprocessor()),
        ("model", model)
    ])

    return eta_pipeline
def create_eta_validation_split(train_df):
    fit_df, validation_df = train_test_split(
        train_df,
        test_size=0.20,
        random_state=42
    )

    return fit_df, validation_df