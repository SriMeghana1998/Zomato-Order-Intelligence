
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scipy.stats import randint, uniform, loguniform
from xgboost import XGBRegressor

from sklearn.model_selection import (
    RandomizedSearchCV,
    KFold
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import (
    create_eta_pipeline,
    create_eta_validation_split
)


def main():

    # Load training data only.
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")

    target = "delivery_time_min"

    # Use the established fixed validation split.
    fit_df, val_df = create_eta_validation_split(train)

    X_fit = fit_df.drop(columns=[target])
    y_fit = fit_df[target]

    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]

    # Calculate restaurant frequencies from fitting data only.
    freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

    # XGBoost estimator.
    xgb_model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=1,
        verbosity=0
    )

    pipeline = create_eta_pipeline(
        xgb_model,
        freq_counts
    )

    # Parameter distributions for randomized search.
    param_distributions = {
        "model__n_estimators": [200, 400, 600, 800],
        "model__max_depth": randint(3, 7),
        "model__learning_rate": uniform(0.02, 0.13),
        "model__min_child_weight": randint(1, 8),
        "model__subsample": uniform(0.7, 0.3),
        "model__colsample_bytree": uniform(0.7, 0.3),
        "model__reg_lambda": loguniform(0.1, 10),
        "model__reg_alpha": loguniform(0.001, 1)
    }

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=24,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    print("Starting XGBoost Randomized Search...")
    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Random configurations:", 24)
    print("Cross-validation folds:", 5)
    print("Total CV fits:", 120)

    # No early stopping inside cross-validation.
    search.fit(X_fit, y_fit)

    # Evaluate the selected model on the fixed validation split.
    best_model = search.best_estimator_

    predictions = best_model.predict(X_val)

    rmse = mean_squared_error(
        y_val,
        predictions
    ) ** 0.5

    mae = mean_absolute_error(
        y_val,
        predictions
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    print("\nXGBOOST RANDOMIZED SEARCH RESULTS")
    print("--------------------------------")

    print("Best parameters:")
    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print("\nBest CV RMSE:", round(-search.best_score_, 4))
    print("Validation RMSE:", round(rmse, 4))
    print("Validation MAE:", round(mae, 4))
    print("Validation R2:", round(r2, 4))

    # Save all configurations and their CV results.
    results = pd.DataFrame(search.cv_results_)
    results = results.sort_values("rank_test_score")

    experiments_dir = PROJECT_ROOT / "experiments"
    experiments_dir.mkdir(exist_ok=True)

    output_file = (
        experiments_dir / "xgboost_random_search.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nSaved results to:", output_file)


if __name__ == "__main__":
    main()
