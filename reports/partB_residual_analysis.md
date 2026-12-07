# Part B — ETA Residual and Segment Analysis

## Overall residual analysis

Residual is defined as actual delivery time minus predicted delivery time.

| Metric | Result |
|---|---:|
| Test orders | 2392 |
| Residual mean | 0.0032 minutes |
| Residual standard deviation | 6.1093 minutes |
| Mean absolute error | 4.6504 minutes |

A typical prediction is approximately 4.65 minutes away from the actual delivery time on average, measured by MAE.

## RMSE by city

| Segment   |   Orders |   RMSE |   Residual Mean |   Residual Std |
|:----------|---------:|-------:|----------------:|---------------:|
| Bengaluru |      518 |  5.864 |           0.073 |          5.869 |
| Delhi     |      450 |  5.961 |           0.14  |          5.966 |
| Hyderabad |      426 |  5.888 |           0.183 |          5.892 |
| Mumbai    |      525 |  6.1   |           0.06  |          6.105 |
| Pune      |      473 |  6.685 |          -0.428 |          6.678 |

## RMSE by distance band

Distance bands use these cut points:
- Short: distance <= 3 km
- Medium: distance > 3 km and <= 7 km
- Long: distance > 7 km

Orders with missing distance are excluded from these three bands and reported separately.

| Segment          |   Orders |   RMSE |   Residual Mean |   Residual Std |
|:-----------------|---------:|-------:|----------------:|---------------:|
| Short (<=3 km)   |      950 |  5.073 |           0.109 |          5.075 |
| Medium (>3-7 km) |     1021 |  5.499 |          -0.339 |          5.491 |
| Long (>7 km)     |      330 |  6.836 |           0.391 |          6.836 |
| Distance missing |       91 | 14.257 |           1.327 |         14.273 |

## Interpretation

Compare residual standard deviation across the short, medium and long distance bands to determine whether error spread widens with distance. The segment with the highest RMSE is the least reliable by prediction error magnitude.

The model provides a useful average ETA, but individual delivery times can vary due to operational conditions and information not available at prediction time. Estimates for the least reliable segment should be presented with additional uncertainty rather than as exact arrival times.

## Model artefact

- Model: Lasso Regression
- File: models/eta_pipeline.joblib
- SHA-256: `7d35f4c2fa78e006d6549c04aef4d3027c8412bd525e3d09040c48b207bab76b`
- Size: 0.0039 MB

Only load model artefacts from trusted sources.
