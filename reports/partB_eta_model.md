# Part B – Delivery-Time ETA Prediction

**Project:** Zomato Order Intelligence Platform  
**Stage:** ETA Regression  
**Status:** Completed

## 1. Problem Definition

The objective is to predict food delivery time using historical order and restaurant information.

- **Problem type:** Supervised machine learning – Regression
- **Target variable:** `delivery_time_min`
- **Evaluation metric:** Root Mean Squared Error (RMSE), measured in minutes
- **Additional metrics:** MAE and R²

The target was to achieve at least a 30% reduction in test RMSE compared with the baseline model.

## 2. Dataset and Baseline Model

The cleaned dataset was divided into training and testing datasets.

| Dataset | Rows |
|---|---:|
| Training dataset | 9,568 |
| Test dataset | 2,392 |
| Total cleaned orders | 11,960 |

The baseline predicts the average delivery time calculated from the training dataset for every order.

| Metric | Result |
|---|---:|
| Training average delivery time | 53.92 minutes |
| Baseline test RMSE | 14.75 minutes |
| Target RMSE for 30% improvement | 10.33 minutes |

The baseline provides a reference point for evaluating more advanced models.

## 3. Feature Engineering

Feature engineering was implemented in `src/features.py` using the `build_features()` function.

The following features were created:

| Feature | Description |
|---|---|
| `hour` | Hour extracted from order timestamp |
| `is_peak_hour` | Indicates orders placed between 7 PM and 9 PM |
| `hour_sin` | Sine transformation of hour |
| `hour_cos` | Cosine transformation of hour |
| `restaurant_frequency` | Training-data frequency of restaurant orders |
| `is_rainy` | Internal indicator used to calculate the distance-rain interaction; not passed separately to the model |
| `distance_rain_interaction` | Interaction between delivery distance and rain |
| `distance_band` | Distance grouped into short, medium and long |

Restaurant information was joined using `restaurant_id`.

Distance bands:

- Short: up to 3 km
- Medium: above 3 km and up to 7 km
- Long: above 7 km

Unseen restaurant IDs receive a frequency value of zero.

The `avg_prep_min` feature represents historical restaurant preparation performance. `prep_time_min` and `rider_load` were excluded because they are not guaranteed to be available at ETA prediction time.


## 4. Preprocessing Pipeline

A reusable Scikit-learn pipeline was implemented.

The pipeline consists of:

1. Feature engineering using `FunctionTransformer`.
2. Numerical preprocessing using median imputation and standard scaling.
3. Categorical preprocessing using most-frequent imputation and one-hot encoding.
4. Model fitting.

For linear models, `OneHotEncoder` uses `drop="first"` and `handle_unknown="ignore"`.

### Corrected preprocessing verification

| Check | Result |
|---|---:|
| Training rows | 9,568 |
| Transformed feature matrix | 9,568 x 30 |
| Numerical features | 12 |
| Categorical features | 6 |
| Missing values after preprocessing | None |

The preprocessing pipeline is fitted on training data only.

### Design-matrix rank diagnostic

The original feature list included `is_rainy` as a numerical predictor while also encoding `weather` categorically. Since the rainy indicator is completely determined by the weather categories, including both created perfect linear dependence.

The correction removed `is_rainy` from the numerical predictor list. The indicator remains available internally to calculate `distance_rain_interaction`.

The corrected shared pipeline was checked using a Linear Regression design matrix:

| Metric | Result |
|---|---:|
| Training rows | 9,568 |
| Numerical features | 12 |
| Categorical features | 6 |
| Transformed feature columns | 30 |
| Columns including intercept | 31 |
| Matrix rank | 31 |
| Full-rank verification | PASS |

The corrected shared feature pipeline is full rank, including the intercept. The redundant rainy-weather predictor is no longer included separately.

## 5. Validation Strategy

A fixed validation split was created using:

- Training portion: 80%
- Validation portion: 20%
- Random state: 42

| Dataset | Rows |
|---|---:|
| Model fitting portion | 7,654 |
| Validation portion | 1,914 |
| Total training rows | 9,568 |

The validation split was reused to compare models.

The separate test dataset was reserved for final evaluation.

## 6. Initial Model Experiments

### 6.1 Linear Regression

| Metric | Result |
|---|---:|
| Validation RMSE | 6.03 minutes |
| Validation MAE | 4.60 minutes |
| Validation R² | 0.8226 |

### 6.2 K-Nearest Neighbors Regression

K was evaluated using five-fold cross-validation. Odd values from 3 to 31 were tested.

| Metric | Result |
|---|---:|
| Best K | 13 |
| Best CV RMSE | 7.389 minutes |
| Validation RMSE | 7.35 minutes |
| Validation MAE | 5.72 minutes |
| Validation R² | 0.7364 |

### 6.3 Ridge Regression

Ten alpha values were evaluated using five-fold cross-validation.

| Metric | Result |
|---|---:|
| Best alpha | 10 |
| Best CV RMSE | 5.9973 minutes |
| Validation RMSE | 6.03 minutes |
| Validation MAE | 4.60 minutes |
| Validation R² | 0.8226 |

Ridge uses L2 regularisation, shrinking coefficients toward zero without generally making them exactly zero.

### 6.4 Lasso Regression

Ten alpha values were evaluated using five-fold cross-validation.

| Metric | Result |
|---|---:|
| Best alpha | 0.021544 |
| Best CV RMSE | 5.9901 minutes |
| Validation RMSE | 6.01 minutes |
| Validation MAE | 4.59 minutes |
| Validation R² | 0.8234 |
| Total coefficients | 31 |
| Coefficients with exact zero values | 14 |

Lasso uses L1 regularisation and can shrink coefficients to exactly zero, effectively removing some encoded features from the model.

### 6.5 ElasticNet Regression

Twenty-four configurations were evaluated using five-fold cross-validation.

| Metric | Result |
|---|---:|
| Best alpha | 0.013895 |
| Best L1 ratio | 0.8 |
| Best CV RMSE | 5.9929 minutes |
| CV standard deviation | 0.1524 minutes |
| Validation RMSE | 6.02 minutes |
| Validation MAE | 4.60 minutes |
| Validation R² | 0.8231 |

ElasticNet combines L1 (Lasso) and L2 (Ridge) regularisation.

## 7. Linear Regression Coefficient Interpretation

A diagnostic Linear Regression model was fitted using the corrected shared feature pipeline. The redundant `is_rainy` numerical predictor is excluded, while the indicator is retained internally to calculate the distance-rain interaction.

Numerical features were standardized. Their coefficients represent the estimated change in delivery time, in minutes, for a one-standard-deviation increase in the feature, holding the other transformed features constant.

Categorical coefficients represent differences from their respective reference categories.

### Ten strongest positive coefficients

| Feature | Coefficient |
|---|---:|
| weather_heavy_rain | 14.0081 |
| distance_km | 11.0974 |
| weather_rain | 5.9078 |
| avg_prep_min | 4.7965 |
| is_peak_hour | 2.5721 |
| cuisine_Desserts | 0.3268 |
| cuisine_South Indian | 0.2639 |
| price_tier_3 | 0.1652 |
| cuisine_North Indian | 0.1649 |
| order_value_inr | 0.1394 |

### Ten strongest negative coefficients

| Feature | Coefficient |
|---|---:|
| distance_band_short | -0.8660 |
| distance_band_medium | -0.3900 |
| payment_mode_upi | -0.2341 |
| payment_mode_wallet | -0.1711 |
| cuisine_Chinese | -0.1561 |
| city_Delhi | -0.1510 |
| hour | -0.1449 |
| promo_used | -0.1262 |
| payment_mode_cod | -0.1217 |
| city_Pune | -0.1130 |

Positive coefficients indicate longer predicted delivery times, while negative coefficients indicate shorter predicted delivery times relative to the applicable reference category or standardized numerical feature.

These are model associations and do not establish causation.

Detailed results are available in:

- `experiments/linear_regression_coefficients.csv`
- `reports/partB_linear_diagnostics.md`

## 8. Initial Validation Model Comparison

| Model | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|
| Linear Regression | 6.03 | 4.60 | 0.8226 |
| KNN (K=13) | 7.35 | 5.72 | 0.7364 |
| Ridge | 6.03 | 4.60 | 0.8226 |
| Lasso | **6.01** | **4.59** | **0.8234** |
| ElasticNet | 6.02 | 4.60 | 0.8231 |

Lasso had the lowest validation RMSE and MAE among these initial models.

## 9. Advanced Regression Models

### 9.1 Random Forest Regression

An initial Random Forest Regressor was implemented using 300 decision trees.

Configuration:

- Number of trees: 300
- Maximum depth: 16
- Minimum samples per leaf: 5
- Maximum features: 0.8
- Bootstrap sampling: Enabled
- Out-of-bag scoring: Enabled
- Random state: 42

Results:

| Metric | Result |
|---|---:|
| Training rows | 7,654 |
| Validation rows | 1,914 |
| OOB R² | 0.8146 |
| Validation RMSE | 6.23 minutes |
| Validation MAE | 4.83 minutes |
| Validation R² | 0.8101 |

**Top five impurity-based feature importances:**

| Feature | Importance |
|---|---:|
| numeric__distance_km | 0.572111 |
| numeric__avg_prep_min | 0.133109 |
| categorical__distance_band_short | 0.071647 |
| numeric__distance_rain_interaction | 0.066816 |
| categorical__distance_band_medium | 0.025345 |

**Top five permutation importances:**

| Feature | Importance |
|---|---:|
| distance_km | 10.343734 |
| restaurant_id | 2.745404 |
| weather | 2.309394 |
| order_ts | 0.865473 |
| city | 0.006228 |

Permutation importance measures the increase in validation RMSE when a feature is shuffled.

### 9.2 Random Forest Grid Search

A grid search evaluated 16 configurations.

Best configuration:

| Parameter | Value |
|---|---:|
| Number of trees | 200 |
| Maximum depth | 12 |
| Maximum features | 0.8 |
| Minimum samples per leaf | 5 |

Results:

| Metric | Result |
|---|---:|
| Configurations evaluated | 16 |
| Best CV RMSE | 6.3202 minutes |
| Validation RMSE | 6.2031 minutes |
| Validation MAE | 4.7935 minutes |
| Validation R² | 0.8120 |

### 9.3 XGBoost Regression

XGBoost was implemented with early stopping using the same fixed validation split.

Initial configuration:

- Objective: `reg:squarederror`
- Maximum boosting rounds: 1,000
- Learning rate: 0.03
- Maximum tree depth: 5
- Minimum child weight: 3
- Subsample: 0.8
- Column sample by tree: 0.8
- Early stopping rounds: 30
- Evaluation metric: RMSE
- Random state: 42

Initial results:

| Metric | Result |
|---|---:|
| Best iteration | 174 |
| Best validation RMSE | 6.1077 minutes |
| Validation RMSE | 6.11 minutes |
| Validation MAE | 4.68 minutes |
| Validation R² | 0.8178 |

### 9.4 XGBoost Randomized Search

A randomized search evaluated 24 configurations.

Best configuration:

| Parameter | Value |
|---|---:|
| `colsample_bytree` | 0.894307 |
| `learning_rate` | 0.020068 |
| `max_depth` | 3 |
| `min_child_weight` | 1 |
| `n_estimators` | 600 |
| `reg_alpha` | 0.001049 |
| `reg_lambda` | 1.050739 |
| `subsample` | 0.825223 |

Results:

| Metric | Result |
|---|---:|
| Configurations evaluated | 24 |
| Best CV RMSE | 6.0914 minutes |
| Validation RMSE | 6.0590 minutes |
| Validation MAE | 4.6495 minutes |
| Validation R² | 0.8207 |

## 10. Updated Validation Model Comparison

| Model | Validation RMSE (minutes) |
|---|---:|
| Linear Regression | 6.03 |
| KNN (K=13) | 7.35 |
| Ridge | 6.03 |
| Lasso | **6.01** |
| ElasticNet | 6.02 |
| Random Forest initial | 6.23 |
| Random Forest tuned | 6.2031 |
| XGBoost initial | 6.11 |
| XGBoost tuned | 6.0590 |

Lasso remained the best model on the validation RMSE criterion.

The tuned XGBoost model was close to Lasso, but did not outperform it on the validation split.

## 11. Experiment Tracking

Experiment tracking was implemented in:

`experiments/experiment_log.csv`

The experiment log contains 48 records and the following columns:

`run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`

Experiment summary:

| Model / Experiment | Runs |
|---|---:|
| XGBoost randomized search | 24 |
| Random Forest grid search | 16 |
| Linear Regression | 1 |
| KNN | 1 |
| Ridge | 1 |
| Lasso | 1 |
| ElasticNet | 1 |
| Initial Random Forest | 1 |
| Initial XGBoost | 1 |
| Final model | 1 |
| **Total** | **48** |

The training dataset SHA256 data version is:

`36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`

Test metrics are recorded only in the final experiment row. Tuning runs use validation and cross-validation results for model selection.


## 12. Final Model Selection and Test Evaluation

Lasso Regression was selected based on its validation performance.

Final configuration:

- Model: Lasso Regression
- Alpha: 0.0215443469
- Maximum iterations: 50,000
- Training strategy: Refit using the complete training dataset
- Restaurant frequency counts: Calculated from training data only

The final pipeline was saved at:

`models/eta_pipeline.joblib`

Final test results:

| Metric | Result |
|---|---:|
| Test orders | 2,392 |
| Test RMSE | 6.1081 minutes |
| Test MAE | 4.6504 minutes |
| Test R? | 0.8285 |
| Baseline test RMSE | 14.75 minutes |
| RMSE improvement | 58.59% |
| Required improvement | 30% |
| Target achieved | Yes |

The final test RMSE of 6.1081 minutes is below the required threshold of 10.33 minutes.

The improvement is calculated as:

`((14.75 - 6.1081) / 14.75) x 100 = 58.59%`

The test dataset was reserved for final evaluation and was not used for hyperparameter selection.

### Sample test predictions

| Actual delivery time | Predicted delivery time | Prediction error |
|---:|---:|---:|
| 44.00 | 51.71 | -7.71 |
| 60.50 | 49.57 | 10.93 |
| 57.00 | 59.46 | -2.46 |
| 38.60 | 41.11 | -2.51 |
| 58.00 | 49.27 | 8.73 |

Prediction error is calculated as actual minus predicted delivery time.

## 13. Model Artifact Verification

The final pipeline was saved using joblib compression.

| Verification | Result |
|---|---|
| Model path | `models/eta_pipeline.joblib` |
| File size | Approximately 0.0039 MB |
| Required maximum size | 25 MB |
| Size requirement | PASS |

Final model SHA256:

`7d35f4c2fa78e006d6549c04aef4d3027c8412bd525e3d09040c48b207bab76b`


## 14. Test Residual and Segment Analysis

Residual analysis was performed using the corrected final saved pipeline and the test dataset.

Overall test results:

| Metric | Result |
|---|---:|
| Test orders | 2,392 |
| Residual mean | 0.0032 minutes |
| Residual standard deviation | 6.1093 minutes |
| MAE | 4.6504 minutes |

The residual mean is close to zero, indicating little overall systematic overprediction or underprediction.

### 14.1 City-wise performance

| City | Orders | RMSE (minutes) | Residual mean | Residual std |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 5.864 | 0.073 | 5.869 |
| Delhi | 450 | 5.961 | 0.140 | 5.966 |
| Hyderabad | 426 | 5.888 | 0.183 | 5.892 |
| Mumbai | 525 | 6.100 | 0.060 | 6.105 |
| Pune | 473 | 6.685 | -0.428 | 6.678 |

Pune has the highest city-wise RMSE.

### 14.2 Distance-wise performance

| Distance segment | Orders | RMSE (minutes) | Residual mean | Residual std |
|---|---:|---:|---:|---:|
| Short (up to 3 km) | 950 | 5.073 | 0.109 | 5.075 |
| Medium (above 3 to 7 km) | 1,021 | 5.499 | -0.339 | 5.491 |
| Long (above 7 km) | 330 | 6.836 | 0.391 | 6.836 |
| Missing distance | 91 | 14.257 | 1.327 | 14.273 |

Prediction error spread increases from short-distance to medium-distance and long-distance orders.

Orders with missing distance have the highest RMSE and are the least reliable segment.

### 14.3 Business interpretation and limitations

The final model has an overall MAE of approximately 4.65 minutes, meaning its average absolute prediction error is about 4.65 minutes.

Missing-distance orders are the least reliable segment, with an RMSE of 14.257 minutes, so predictions for these orders should be treated cautiously. Long-distance orders have higher prediction errors than short-distance orders, and unexpected operational disruptions may further affect actual delivery times.

Detailed residual results are available in:

`reports/partB_residual_analysis.md`

Test residual records are available in:

`experiments/eta_test_residuals.csv`

## 15. Final Conclusion

Part B successfully developed and evaluated a food delivery ETA regression pipeline using the corrected full-rank feature set.

The final Lasso model achieved:

- Test RMSE of 6.1081 minutes.
- Test MAE of 4.6504 minutes.
- Test R-squared (R²) of 0.8285.
- 58.59% improvement over the baseline RMSE.
- Model artifact size below the 25 MB requirement.
- Full-rank design matrix with 31 columns including the intercept.

The final model was saved, its SHA256 hash was recorded, and test residuals were evaluated across cities and delivery-distance segments.

**Overall outcome:** The ETA prediction model achieved the required 30% test RMSE improvement target. The corrected shared feature pipeline also passed the full-rank diagnostic.

