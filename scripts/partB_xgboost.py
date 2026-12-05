
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import (
    create_eta_pipeline,
    create_eta_validation_split,
    build_features,
    create_preprocessor
)


# 1. Load training data
train = pd.read_csv("data/train.csv")

# 2. Reuse the fixed validation split
fit_df, val_df = create_eta_validation_split(train)

freq_counts = train["restaurant_id"].value_counts().to_dict()

X_fit = fit_df.drop(columns=["delivery_time_min"])
y_fit = fit_df["delivery_time_min"]

X_val = val_df.drop(columns=["delivery_time_min"])
y_val = val_df["delivery_time_min"]


# 3. Prepare XGBoost-compatible matrices
feature_transformer = create_eta_pipeline(
    xgb.XGBRegressor(
        n_estimators=1,
        random_state=42
    ),
    freq_counts
).named_steps["feature_engineering"]

preprocessor = create_preprocessor()

X_fit_features = feature_transformer.transform(X_fit)
X_val_features = feature_transformer.transform(X_val)

X_fit_processed = preprocessor.fit_transform(X_fit_features)
X_val_processed = preprocessor.transform(X_val_features)


# 4. Configure XGBoost
model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    early_stopping_rounds=30,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)


# 5. Train with early stopping
print("Training XGBoost...")

model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)


# 6. Evaluate validation results
predictions = model.predict(
    X_val_processed,
    iteration_range=(0, model.best_iteration + 1)
)

rmse = np.sqrt(mean_squared_error(y_val, predictions))
mae = mean_absolute_error(y_val, predictions)
r2 = r2_score(y_val, predictions)

print("\nXGBOOST RESULTS")
print("----------------")
print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Best iteration:", model.best_iteration)
print("Best validation RMSE:", round(model.best_score, 4))
print("Validation RMSE:", round(rmse, 2), "minutes")
print("Validation MAE:", round(mae, 2), "minutes")
print("Validation R2:", round(r2, 4))

print("\nXGBOOST EXPERIMENT COMPLETED")
