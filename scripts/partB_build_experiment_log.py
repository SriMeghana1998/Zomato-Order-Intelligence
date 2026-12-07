import re

from pathlib import Path
import ast
import hashlib
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]


def get_data_version():
    train_file = ROOT / "data" / "train.csv"

    digest = hashlib.sha256()

    with open(train_file, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def historical_runs(version):
    return [
        {
            "run_id": "BASE_001",
            "model": "LinearRegression",
            "params_json": "{}",
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
            "val_rmse": 6.03,
            "notes": "Initial validation experiment"
        },
        {
            "run_id": "BASE_002",
            "model": "KNN",
            "params_json": json.dumps({"n_neighbors": 13}),
            "cv_rmse_mean": 7.389,
            "cv_rmse_std": 0.166,
            "val_rmse": 7.35,
            "notes": "Best odd K from 3 to 31"
        },
        {
            "run_id": "BASE_003",
            "model": "Ridge",
            "params_json": json.dumps({"alpha": 10}),
            "cv_rmse_mean": 5.9973,
            "cv_rmse_std": 0.1562,
            "val_rmse": 6.03,
            "notes": "Best alpha from 10-value grid"
        },
        {
            "run_id": "BASE_004",
            "model": "Lasso",
            "params_json": json.dumps(
                {"alpha": 0.0215443469}
            ),
            "cv_rmse_mean": 5.9901,
            "cv_rmse_std": 0.1522,
            "val_rmse": 6.01,
            "notes": "Best alpha; 14 coefficients became zero"
        },
        {
            "run_id": "BASE_005",
            "model": "ElasticNet",
            "params_json": json.dumps({
                "alpha": 0.013894954943731374,
                "l1_ratio": 0.8
            }),
            "cv_rmse_mean": 5.9929,
            "cv_rmse_std": 0.1524,
            "val_rmse": 6.02,
            "notes": "Best configuration from 24 combinations"
        },
        {
            "run_id": "BASE_006",
            "model": "RandomForest",
            "params_json": json.dumps({
                "n_estimators": 300,
                "max_depth": 16,
                "min_samples_leaf": 5,
                "max_features": 0.8
            }),
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
            "val_rmse": 6.23,
            "notes": "Initial model; OOB R2 0.8146"
        },
        {
            "run_id": "BASE_007",
            "model": "XGBoost",
            "params_json": json.dumps({
                "n_estimators": 1000,
                "learning_rate": 0.03,
                "max_depth": 5,
                "min_child_weight": 3,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 1,
                "early_stopping_rounds": 30
            }),
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
            "val_rmse": 6.1077,
            "notes": "Initial model; early stopping best iteration 174"
        }
    ]


def add_search_results(rows, filename, prefix, model_name,
                       best_validation_rmse):

    file_path = EXPERIMENTS / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    results = pd.read_csv(file_path)

    required = {
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )

    results = results.sort_values("rank_test_score")

    for index, (_, result) in enumerate(results.iterrows(), start=1):

        params_text = re.sub(
            r"np\.float64\(([-+0-9.eE]+)\)",
            r"\1",
            str(result["params"])
        )
        params = ast.literal_eval(params_text)

        is_best = result["rank_test_score"] == 1

        rows.append({
            "run_id": f"{prefix}_{index:03d}",
            "model": model_name,
            "params_json": json.dumps(
                params,
                sort_keys=True
            ),
            "cv_rmse_mean": -float(result["mean_test_score"]),
            "cv_rmse_std": float(result["std_test_score"]),
            "val_rmse": (
                best_validation_rmse if is_best else None
            ),
            "notes": (
                "Best configuration; evaluated on fixed validation split"
                if is_best
                else "Five-fold cross-validation; validation metric not separately evaluated"
            )
        })


def main():

    version = get_data_version()

    rows = historical_runs(version)

    add_search_results(
        rows,
        "random_forest_grid_search.csv",
        "RF_GRID",
        "RandomForestRegressor",
        6.2031
    )

    add_search_results(
        rows,
        "xgboost_random_search.csv",
        "XGB_RANDOM",
        "XGBRegressor",
        6.059
    )

    # Reserve the final row. Test metrics will be filled
    # only after final model selection and one test evaluation.
    rows.append({
        "run_id": "FINAL",
        "model": "Pending final selection",
        "params_json": "{}",
        "cv_rmse_mean": None,
        "cv_rmse_std": None,
        "val_rmse": None,
        "notes": "Reserved for the single final test evaluation"
    })

    for row in rows:
        row["data_version"] = version

    log = pd.DataFrame(rows, columns=COLUMNS)

    output = EXPERIMENTS / "experiment_log.csv"
    log.to_csv(output, index=False)

    print("Experiment log created successfully.")
    print("Total rows:", len(log))
    print("Historical model runs: 7")
    print("Random Forest grid configurations: 16")
    print("XGBoost randomized configurations: 24")
    print("Final reserved row: 1")
    print("Data version SHA256:", version)
    print("Output:", output)

    print("\nModel counts:")
    print(log["model"].value_counts().to_string())

    print("\nFinal log columns:")
    print(log.columns.tolist())


if __name__ == "__main__":
    main()
