# Linear Regression Diagnostics

## 1. Design Matrix Rank Verification

| Metric | Result |
|---|---:|
| Training rows | 9568 |
| Original numerical features | 12 |
| Original categorical features | 6 |
| Numerical features used in diagnostics | 12 |
| Transformed feature columns | 30 |
| Columns including intercept | 31 |
| Matrix rank | 31 |
| Full rank verification | PASS - design matrix is full rank. |

The design matrix includes an intercept column. Full rank requires
the matrix rank to equal the total number of columns.

The is_rainy feature was excluded from this diagnostic model because
it is exactly derivable from the weather dummy variables. It remains
available in feature engineering for the distance-rain interaction.

## 2. Coefficient Interpretation

Numerical features were standardized. Their coefficients represent
the estimated change in delivery time, in minutes, for a one-standard-
deviation increase in the feature, holding other transformed features
constant.

Categorical coefficients represent differences from their reference
categories. Positive coefficients indicate longer predicted delivery
times; negative coefficients indicate shorter predicted delivery times.
These associations do not establish causation.

### Ten strongest positive coefficients

| feature                           |   coefficient |
|:----------------------------------|--------------:|
| categorical__weather_heavy_rain   |       14.0081 |
| numeric__distance_km              |       11.0974 |
| categorical__weather_rain         |        5.9078 |
| numeric__avg_prep_min             |        4.7965 |
| numeric__is_peak_hour             |        2.5721 |
| categorical__cuisine_Desserts     |        0.3268 |
| categorical__cuisine_South Indian |        0.2639 |
| categorical__price_tier_3         |        0.1652 |
| categorical__cuisine_North Indian |        0.1649 |
| numeric__order_value_inr          |        0.1394 |

### Ten strongest negative coefficients

| feature                           |   coefficient |
|:----------------------------------|--------------:|
| categorical__distance_band_short  |       -0.8660 |
| categorical__distance_band_medium |       -0.3900 |
| categorical__payment_mode_upi     |       -0.2341 |
| categorical__payment_mode_wallet  |       -0.1711 |
| categorical__cuisine_Chinese      |       -0.1561 |
| categorical__city_Delhi           |       -0.1510 |
| numeric__hour                     |       -0.1449 |
| numeric__promo_used               |       -0.1262 |
| categorical__payment_mode_cod     |       -0.1217 |
| categorical__city_Pune            |       -0.1130 |

## 3. Output Files

- experiments/linear_regression_coefficients.csv
- reports/partB_linear_diagnostics.md

## 4. Conclusion

PASS - design matrix is full rank.
