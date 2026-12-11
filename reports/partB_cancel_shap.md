# Task 15 — SHAP Explainability

## Model and methodology

- Explanation model: XGBoost classifier.
- Configuration: same hyperparameters as Task 12.
- Preprocessing: fitted on training data only.
- Restaurant frequency: calculated from training data only.
- Excluded leakage columns: `refund_issued`, `delivery_time_min`.
- SHAP output: raw log-odds margin.
- Random state: 42.

XGBoost is used here as the tree-based explanation candidate. It does not replace the Logistic Regression model selected by Task 12 cross-validation.

## Global feature importance — top five

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | numeric__rider_load | 0.513423 |
| 2 | numeric__distance_km | 0.504365 |
| 3 | numeric__order_value_inr | 0.480639 |
| 4 | categorical__payment_mode_cod | 0.429575 |
| 5 | numeric__promo_used | 0.265970 |

## Individual order explanations

Positive SHAP values increase the model's cancellation log-odds; negative values decrease them.

### Highest risk

- Test row index: 1279
- Order ID: 110762
- Predicted cancellation probability: 0.950774
- Base value: 0.092879
- Raw model margin: 2.960863
- Reconstructed margin: 2.960862
- Additivity absolute error: 0.0000011921

| Feature | SHAP contribution |
|---|---:|
| numeric__order_value_inr | +0.900867 |
| categorical__payment_mode_cod | +0.727196 |
| numeric__rider_load | +0.544891 |

Operations interpretation: This order has a predicted cancellation risk of 95.1%; the strongest upward signals include numeric__order_value_inr, categorical__payment_mode_cod, numeric__rider_load. 

### Near median risk

- Test row index: 1136
- Order ID: 103792
- Predicted cancellation probability: 0.213561
- Base value: 0.092879
- Raw model margin: -1.303595
- Reconstructed margin: -1.303596
- Additivity absolute error: 0.0000014305

| Feature | SHAP contribution |
|---|---:|
| categorical__payment_mode_cod | +0.834368 |
| numeric__order_value_inr | -0.635930 |
| numeric__promo_used | -0.494799 |

Operations interpretation: This order has a predicted cancellation risk of 21.4%; the strongest upward signals include categorical__payment_mode_cod. The strongest downward signals include numeric__order_value_inr, numeric__promo_used.

### Lowest risk

- Test row index: 412
- Order ID: 100533
- Predicted cancellation probability: 0.002792
- Base value: 0.092879
- Raw model margin: -5.878121
- Reconstructed margin: -5.878119
- Additivity absolute error: 0.0000019073

| Feature | SHAP contribution |
|---|---:|
| numeric__order_value_inr | -2.148738 |
| numeric__rider_load | -1.020197 |
| numeric__rating | -1.011056 |

Operations interpretation: This order has a predicted cancellation risk of 0.3%; The strongest downward signals include numeric__order_value_inr, numeric__rider_load, numeric__rating.
