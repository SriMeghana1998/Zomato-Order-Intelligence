
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.inspection import permutation_importance

from src.features import (
    create_eta_pipeline,
    create_eta_validation_split
)


# 1. Load training data
train = pd.read_csv("data/train.csv")

# 2. Create the existing fixed validation split
fit_df, val_df = create_eta_validation_split(train)

# 3. Calculate restaurant frequencies from training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

X_fit = fit_df.drop(columns=["delivery_time_min"])
y_fit = fit_df["delivery_time_min"]

X_val = val_df.drop(columns=["delivery_time_min"])
y_val = val_df["delivery_time_min"]


# 4. Configure Random Forest
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=5,
    max_features=0.8,
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)


# 5. Create the complete ETA pipeline
pipeline = create_eta_pipeline(rf, freq_counts)


# 6. Train the model
print("Training Random Forest...")
pipeline.fit(X_fit, y_fit)

# 7. Validation predictions
predictions = pipeline.predict(X_val)

rmse = np.sqrt(mean_squared_error(y_val, predictions))
mae = mean_absolute_error(y_val, predictions)
r2 = r2_score(y_val, predictions)

fitted_rf = pipeline.named_steps["model"]

print("\nRANDOM FOREST RESULTS")
print("---------------------")
print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Number of trees:", fitted_rf.n_estimators)
print("OOB R2:", round(fitted_rf.oob_score_, 4))
print("Validation RMSE:", round(rmse, 2), "minutes")
print("Validation MAE:", round(mae, 2), "minutes")
print("Validation R2:", round(r2, 4))


# 8. Impurity-based feature importance
feature_names = (
    pipeline.named_steps["preprocessing"]
    .get_feature_names_out()
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": fitted_rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTOP 5 IMPURITY-BASED FEATURES")
print(importance_df.head(5).to_string(index=False))


# 9. Permutation feature importance
print("\nCalculating permutation importance...")

permutation = permutation_importance(
    pipeline,
    X_val,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=10,
    random_state=42,
    n_jobs=1
)

permutation_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance": permutation.importances_mean
}).sort_values("importance", ascending=False)

print("\nTOP 5 PERMUTATION FEATURES")
print(permutation_df.head(5).to_string(index=False))

print("\nRANDOM FOREST EXPERIMENT COMPLETED")
