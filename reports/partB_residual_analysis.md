# Part B — ETA Residual and Segment Analysis

## Overall residual analysis

Residual is defined as actual delivery time minus predicted delivery time.

| Metric | Result |
|---|---:|
| Test orders | 2392 |
| Residual mean | 0.0038 minutes |
| Residual standard deviation | 6.1110 minutes |
| Mean absolute error | 4.6502 minutes |

A typical prediction is approximately 4.65 minutes away from the actual delivery time on average, measured by MAE.

## RMSE by city

| Segment   |   Orders |   RMSE |   Residual Mean |   Residual Std |
|:----------|---------:|-------:|----------------:|---------------:|
| Bengaluru |      518 |  5.859 |           0.067 |          5.865 |
| Delhi     |      450 |  5.957 |           0.138 |          5.962 |
| Hyderabad |      426 |  5.898 |           0.193 |          5.902 |
| Mumbai    |      525 |  6.1   |           0.062 |          6.106 |
| Pune      |      473 |  6.692 |          -0.429 |          6.685 |

## RMSE by distance band

Distance bands use these cut points:
- Short: distance <= 3 km
- Medium: distance > 3 km and <= 7 km
- Long: distance > 7 km

Orders with missing distance are excluded from these three bands and reported separately.

| Segment          |   Orders |   RMSE |   Residual Mean |   Residual Std |
|:-----------------|---------:|-------:|----------------:|---------------:|
| Short (<=3 km)   |      950 |  5.069 |           0.116 |          5.071 |
| Medium (>3-7 km) |     1021 |  5.501 |          -0.334 |          5.493 |
| Long (>7 km)     |      330 |  6.836 |           0.387 |          6.836 |
| Distance missing |       91 | 14.282 |           1.24  |         14.307 |

## Interpretation

The residual standard deviation increases from 5.071 minutes for short-distance orders to 5.493 minutes for medium-distance orders and 6.836 minutes for long-distance orders. This indicates that prediction errors generally become more spread out as delivery distance increases. Orders with missing distance information have the highest RMSE (14.282 minutes) and residual standard deviation (14.307 minutes), making them the least reliable segment. Among cities, Pune has the highest RMSE at 6.692 minutes.

The overall MAE of 4.6502 minutes indicates that predictions are approximately 4.65 minutes away from actual delivery times on average.

**Limitations:**

1. Orders with missing distance information are the least reliable segment, with an RMSE of 14.282 minutes, so their ETA predictions should be treated with additional caution.
2. Even when distance is available, long-distance deliveries have higher prediction errors, and unobserved operational disruptions may cause actual delivery times to differ from predicted values.