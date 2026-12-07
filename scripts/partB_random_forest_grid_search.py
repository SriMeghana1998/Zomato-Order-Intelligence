
from pathlib import Path

import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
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
    project_root = Path(__file__).resolve().parents[1]

    # Load training data only. Test data is not used for tuning.
    train = pd.read_csv(project_root / "data" / "train.csv")

    target = "delivery_time_min"

    # Use the fixed validation split established for Part B.
    fit_df, val_df = create_eta_validation_split(train)

    X_fit = fit_df.drop(columns=[target])
    y_fit = fit_df[target]

    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]

    # Frequency counts are calculated from the fitting partition only.
    freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

    rf = RandomForestRegressor(
        random_state=42,
        bootstrap=True,
        n_jobs=1
    )

    pipeline = create_eta_pipeline(rf, freq_counts)

    # Exhaustive grid: 16 parameter combinations.
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [12, 16],
        "model__min_samples_leaf": [3, 5],
        "model__max_features": [0.8, 1.0]
    }

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True
    )

    print("Starting Random Forest Grid Search...")
    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Parameter combinations:", 16)
    print("Cross-validation folds:", 5)
    print("Total CV fits:", 80)

    search.fit(X_fit, y_fit)

    # Evaluate the best model on the untouched validation split.
    best_model = search.best_estimator_
    val_predictions = best_model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
    mae = mean_absolute_error(y_val, val_predictions)
    r2 = r2_score(y_val, val_predictions)

    print("\nGRID SEARCH RESULTS")
    print("-------------------")
    print("Best parameters:", search.best_params_)
    print("Best CV RMSE:", round(-search.best_score_, 4))
    print("Validation RMSE:", round(rmse, 4))
    print("Validation MAE:", round(mae, 4))
    print("Validation R2:", round(r2, 4))

    # Save all grid-search results for experiment tracking.
    results = pd.DataFrame(search.cv_results_)
    results = results.sort_values("rank_test_score")

    experiments_dir = project_root / "experiments"
    experiments_dir.mkdir(exist_ok=True)

    output_file = experiments_dir / "random_forest_grid_search.csv"
    results.to_csv(output_file, index=False)

    print("\nSaved search results to:", output_file)


if __name__ == "__main__":
    main()
