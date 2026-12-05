# Part B – Delivery-Time ETA Prediction

**Project:** Zomato Order Intelligence Platform  
**Stage:** ETA Regression  
**Status:** In Progress

## 1. Problem Definition

The objective is to predict food delivery time using historical order and restaurant information.

- **Problem type:** Supervised machine learning – Regression
- **Target variable:** `delivery_time_min`
- **Evaluation metric:** Root Mean Squared Error (RMSE), measured in minutes
- **Additional metrics:** MAE and R²

The target is to achieve at least a 30% reduction in test RMSE compared with the baseline model.

## 2. Baseline Model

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
| `is_rainy` | Indicates rainy or heavily rainy weather |
| `distance_rain_interaction` | Interaction between delivery distance and rain |
| `distance_band` | Distance grouped into short, medium and long |

Restaurant information was joined using `restaurant_id`.

Distance bands:
- Short: up to 3 km
- Medium: above 3 km and up to 7 km
- Long: above 7 km

Unseen restaurant IDs receive a frequency value of zero.

## 4. Preprocessing Pipeline

A reusable Scikit-learn pipeline was implemented.

The pipeline consists of:

1. Feature engineering using `FunctionTransformer`.
2. Numerical preprocessing using median imputation and standard scaling.
3. Categorical preprocessing using most-frequent imputation and one-hot encoding.
4. Model fitting.

For linear models, `OneHotEncoder` uses `drop="first"` and `handle_unknown="ignore"`.

Preprocessing verification:

| Check | Result |
|---|---:|
| Training rows | 9,568 |
| Transformed feature matrix | 9,568 × 31 |
| Numerical features | 13 |
| Categorical features | 6 |
| Missing values after preprocessing | None |

The preprocessing pipeline is fitted on training data only.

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

The validation split is reused to compare models.

The separate test dataset is reserved for final evaluation.

## 6. Model Experiments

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

Lasso regularisation can shrink coefficients to exactly zero, effectively removing some encoded features from the model.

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

## 7. Validation Model Comparison

| Model | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|
| Linear Regression | 6.03 | 4.60 | 0.8226 |
| KNN (K=13) | 7.35 | 5.72 | 0.7364 |
| Ridge | 6.03 | 4.60 | 0.8226 |
| Lasso | **6.01** | **4.59** | **0.8234** |
| ElasticNet | 6.02 | 4.60 | 0.8231 |

Lasso currently has the lowest validation RMSE and MAE among the five evaluated models.

However, the differences between Lasso, Ridge, ElasticNet and Linear Regression are small. Final model selection will be made after completing the remaining experiments.

## 8. Remaining Work

The following tasks are pending:

1. Linear coefficient interpretation and design-matrix rank verification.
2. Random Forest regression with out-of-bag evaluation.
3. XGBoost regression with early stopping.
4. Exhaustive grid search and randomized hyperparameter search.
5. Experiment logging with at least 12 runs.
6. Final model selection and one-time test evaluation.
7. Test residual analysis and city/distance segment evaluation.
8. Save and verify the final pipeline at `models/eta_pipeline.joblib`.
9. Complete final documentation and model verification.

**Current status:** Feature engineering, preprocessing, validation setup and five initial regression model experiments completed. Part B remains in progress.

## 9. Advanced Regression Models

### 9.1 Random Forest Regression

A Random Forest Regressor was implemented using 300 decision trees.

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

Permutation importance measures the increase in validation RMSE when a feature is shuffled. A larger value indicates greater predictive contribution under this evaluation.

### 9.2 XGBoost Regression

XGBoost was implemented with early stopping using the same fixed validation split.

Configuration:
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

Results:

| Metric | Result |
|---|---:|
| Training rows | 7,654 |
| Validation rows | 1,914 |
| Best iteration | 174 |
| Best validation RMSE | 6.1077 minutes |
| Validation RMSE | 6.11 minutes |
| Validation MAE | 4.68 minutes |
| Validation R² | 0.8178 |

Early stopping selected iteration 174 instead of using all 1,000 possible boosting rounds.

## 10. Updated Validation Model Comparison

| Model | Validation RMSE (minutes) |
|---|---:|
| Linear Regression | 6.03 |
| KNN (K=13) | 7.35 |
| Ridge | 6.03 |
| Lasso | 6.01 |
| ElasticNet | 6.02 |
| Random Forest | 6.23 |
| XGBoost | 6.11 |

Lasso currently has the lowest validation RMSE among the evaluated models. Final model selection will be performed only after completing the remaining experiments.

**Note:** No final test-set evaluation has been performed for these models yet.