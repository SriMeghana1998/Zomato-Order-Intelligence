# Part B — Cancellation Risk Modelling

## 1. Objective and dataset

The objective is to predict whether an order will be cancelled (`cancelled = 1`) using information available at order time. The business cost assumptions are ₹120 per false negative (FN) and ₹15 per false positive (FP).

The cleaned dataset contains 11,960 orders, split into 9,568 training rows and 2,392 test rows.

| Dataset | Not cancelled (0) | Cancelled (1) | Cancellation rate |
|---|---:|---:|---:|
| Training | 8,942 | 626 | 6.54% |
| Test | 2,235 | 157 | 6.56% |

A classifier that always predicts “not cancelled” achieves 93.44% test accuracy. The no-skill PR-AUC baseline is 0.0656, equal to the test cancellation prevalence.

Accuracy is misleading because the majority class dominates and a model can appear accurate while missing most cancellations. ROC-AUC can also look reassuring with a large negative class, whereas PR-AUC focuses on the precision–recall trade-off for the rare positive class and is therefore the preferred headline metric.

## 2. Leakage investigation

A deliberate leakage demonstration using `refund_issued` and `delivery_time_min` achieved a test ROC-AUC of approximately **0.9975**. This is not a valid estimate of order-time predictive performance.

| Feature | Availability | Decision |
|---|---|---|
| `refund_issued` | Directly tied to cancellation outcome | Exclude — leakage |
| `delivery_time_min` | Known only after delivery | Exclude — leakage |
| `prep_time_min` | Include only if it is an estimate available at order time | Provisionally include |
| `rider_load` | Include only if it is a contemporaneous order-time snapshot | Provisionally include |

The modelling script asserts that `refund_issued`, `delivery_time_min`, and the target `cancelled` are absent from the feature list.

The availability of `prep_time_min` and `rider_load` must be verified against the production data-generation process. If either is recorded only after the order is placed, it must be excluded.

## 3. Logistic regression evaluation

Two logistic regression variants were evaluated at the default threshold of 0.50.

| Model | TN | FP | FN | TP | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 2,229 | 6 | 143 | 14 | 0.7000 | 0.0892 | 0.1582 | 0.8067 | 0.3405 |
| Class-Weighted Logistic Regression | 1,656 | 579 | 44 | 113 | 0.1633 | 0.7197 | 0.2662 | 0.8085 | 0.3398 |

For standard Logistic Regression, the confusion matrix is:

`[[2229, 6], [143, 14]]`

The script calculates precision, recall and F1 manually from the confusion matrix and compares them with scikit-learn's metrics. All three manual metric assertions passed.

### Five test-order examples

The predicted class below uses the default 0.50 threshold.

| Order ID | Actual cancelled | Predicted probability | Predicted class |
|---|---:|---:|---:|
| 100376 | 0 | 0.0203 | 0 |
| 105045 | 0 | 0.1899 | 0 |
| 105272 | 0 | 0.0119 | 0 |
| 104708 | 0 | 0.0068 | 0 |
| 101619 | 1 | 0.5413 | 1 |

A probability is the model's estimated cancellation risk. A predicted class is the binary decision obtained by comparing that probability with a threshold. For example, order `105045` has a probability of 18.99%, but its predicted class is 0 at the default 50% threshold.

## 4. Five-model cross-validation

Five-fold stratified cross-validation was performed with shuffling and `random_state=42`. The same folds were used for all models. SMOTE was placed inside an imbalanced-learn pipeline so that oversampling occurs only within each training fold.

| Model | Precision | Recall | F1 | Mean PR-AUC | PR-AUC std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4676 | 0.0463 | 0.0840 | **0.2625** | 0.0380 | 0.7799 |
| Class-Weighted Logistic Regression | 0.1536 | 0.6790 | 0.2504 | 0.2499 | 0.0335 | 0.7773 |
| SMOTE Logistic Regression | 0.1564 | 0.6838 | 0.2545 | 0.2489 | 0.0316 | 0.7751 |
| XGBoost | 0.1928 | 0.5129 | 0.2800 | 0.2385 | 0.0286 | 0.7568 |
| Balanced Random Forest | 0.2345 | 0.3931 | 0.2932 | 0.2289 | 0.0234 | 0.7588 |

Standard Logistic Regression was selected because it achieved the highest mean PR-AUC of 0.2625.

However, its advantage over class-weighted Logistic Regression is approximately 0.0126, which is smaller than its own fold PR-AUC standard deviation of 0.0380. This is a near-tie rather than decisive evidence of superiority.

Weighted Logistic Regression and SMOTE Logistic Regression achieve higher recall but lower precision and slightly lower mean PR-AUC. Threshold tuning is therefore used separately to account for business costs.

## 5. Decision-tree analysis

| Tree | Train PR-AUC | Test PR-AUC | Train–test gap | Depth | Leaves |
|---|---:|---:|---:|---:|---:|
| Unrestricted tree | 1.0000 | 0.0820 | 0.9180 | 25 | 749 |
| Pruned tree (`max_depth=5`, `min_samples_leaf=30`) | 0.2436 | 0.2196 | 0.0239 | 5 | 24 |

The unrestricted tree achieves perfect training PR-AUC but performs poorly on the test set, indicating severe overfitting. Pruning substantially reduces the train–test gap and improves generalisation.

### Root Gini verification

The manual root Gini calculation is:

`Gini = 1 - (p0² + p1²)`

| Calculation | Gini |
|---|---:|
| Manual root Gini | 0.122291609574 |
| Library root Gini | 0.122291609574 |

The script asserts that the absolute difference is below `1e-9`. **Gini assertion: PASSED.**

The printed pruned-tree rules are saved separately in:

`reports/partB_cancel_tree_rules.txt`

The displayed rules use standardised feature values, not original business units.

## 6. Business-cost threshold tuning

Threshold selection used out-of-fold probabilities from the training data only, generated through stratified five-fold cross-validation.

Thresholds from 0.05 through 0.95 were evaluated in increments of 0.01.

The business-cost formula is:

`Total cost = (FN × ₹120) + (FP × ₹15)`

The minimum-cost threshold selected from training OOF predictions was **0.09**. The test set was not used to select this threshold.

| Test threshold | TN | FP | FN | TP | Precision | Recall | Total cost | Cost per 1,000 orders |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.09 | 1,837 | 398 | 57 | 100 | 0.2008 | 0.6369 | ₹12,810 | ₹5,355.35 |
| 0.50 | 2,229 | 6 | 143 | 14 | 0.7000 | 0.0892 | ₹17,250 | ₹7,211.54 |

At the 0.09 threshold, the test-set estimated cost is approximately **25.7% lower** than at 0.50.

The lower threshold identifies 100 cancellations instead of 14, but increases false alerts from 6 to 398. This is the expected precision–recall and business-cost trade-off.

The selected threshold is saved in `models/cancel_threshold.json`, together with the cost assumptions and threshold-selection details.

## 7. SHAP explainability

Tree SHAP was applied to the XGBoost challenger using raw model output (margin/log-odds). XGBoost was used for this explanation exercise; the selected operational model remains Logistic Regression.

### Global top five features

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | `numeric__rider_load` | 0.513423 |
| 2 | `numeric__distance_km` | 0.504365 |
| 3 | `numeric__order_value_inr` | 0.480639 |
| 4 | `categorical__payment_mode_cod` | 0.429575 |
| 5 | `numeric__promo_used` | 0.265970 |

Mean absolute SHAP represents average contribution magnitude. It does not indicate that a feature always increases or always decreases cancellation risk.

### Three test-order explanations

The explainer base value was approximately 0.0928791. SHAP contributions below are signed contributions in raw-margin/log-odds space.

| Risk example | Order ID | Probability | Raw output | Top three contributions |
|---|---|---:|---:|---|
| Highest | 110762 | 0.9508 | 2.960863 | Order value +0.900867; COD +0.727196; rider load +0.544891 |
| Near median | 103792 | 0.2136 | -1.303595 | COD +0.834368; order value -0.635930; promo used -0.494799 |
| Lowest | 100533 | 0.0028 | -5.878121 | Order value -2.148738; rider load -1.020197; rating -1.011056 |

**Operational interpretation**

- **Highest-risk order:** Order value, COD payment and rider load pushed the model output upward. Similar orders could receive targeted confirmation or closer monitoring.
- **Near-median order:** COD pushed risk upward, while order value and promo use pushed risk downward. Their combined effect produced a moderate predicted risk.
- **Lowest-risk order:** Order value, rider load and rating contributed negatively, reducing the predicted cancellation risk. Routine handling is more appropriate than costly intervention.

For all three examples, the SHAP base value plus feature contributions reconstructed the raw model output. The maximum observed absolute additivity error was approximately `1.91 × 10⁻⁶`, within the required `1e-4` tolerance. All three additivity assertions passed.

These explanations describe the XGBoost model and should not be interpreted as causal relationships.

## 8. Final cancellation pipeline

The final Logistic Regression pipeline was fitted on all 9,568 training rows.

The saved pipeline contains:

1. `feature_engineering` — the `build_features` transformation using training-derived frequency counts.
2. `preprocessing` — numeric imputation and scaling, plus categorical imputation and one-hot encoding.
3. `model` — Logistic Regression.

The pipeline is saved at:

`models/cancel_pipeline.joblib`

Its reported size is approximately 0.02 MB (16,106 bytes in the file listing), below the 25 MB limit.

A reload test successfully loaded the saved pipeline and generated sample cancellation probabilities.

**Important:** The pipeline returns probabilities. Apply the separately saved 0.09 threshold from `models/cancel_threshold.json` to convert those probabilities into business decision labels. The threshold is not embedded in the pipeline.

## 9. Stage 2 artifacts

| Artifact | Purpose |
|---|---|
| `scripts/partB_cancel_logistic.py` | Logistic regression, leakage exclusions and manual metric assertions |
| `experiments/cancel_logistic_results.csv` | Logistic test metrics |
| `experiments/cancel_logistic_predictions.csv` | Test-order probabilities and predicted classes |
| `scripts/partB_cancel_cross_validation.py` | Five-model stratified cross-validation |
| `experiments/cancel_cv_fold_metrics.csv` | Per-fold model metrics |
| `experiments/cancel_cv_results.csv` | Aggregate cross-validation metrics |
| `scripts/partB_cancel_tree_analysis.py` | Decision-tree comparison and Gini assertion |
| `experiments/cancel_tree_results.csv` | Tree train/test metrics |
| `reports/partB_cancel_tree_rules.txt` | Printed pruned-tree rules |
| `scripts/partB_cancel_threshold_tuning.py` | OOF threshold and business-cost evaluation |
| `experiments/cancel_threshold_sweep.csv` | Threshold sweep results |
| `experiments/cancel_threshold_test_results.csv` | Test-set cost comparison |
| `models/cancel_threshold.json` | Selected threshold and cost configuration |
| `scripts/partB_cancel_shap.py` | SHAP global and local explanations |
| `experiments/cancel_shap_global_importance.csv` | Global feature importance |
| `experiments/cancel_shap_order_explanations.csv` | Order-level SHAP contributions |
| `reports/partB_cancel_shap.md` | SHAP explanation report |
| `scripts/partB_build_cancel_pipeline.py` | Final pipeline build and reload validation |
| `models/cancel_pipeline.joblib` | Fitted final cancellation pipeline |

## 10. Conclusion

The cancellation dataset is imbalanced, so accuracy alone is not an adequate model-selection metric. Logistic Regression achieved the highest mean PR-AUC in the five-model comparison, although its advantage over class-weighted Logistic Regression is within fold variability.

The threshold of 0.09, selected exclusively from training OOF probabilities, reduces test-set business cost under the stated FN and FP assumptions, while increasing false alerts.

Leakage controls, manual metric checks, root Gini verification, SHAP additivity checks and final pipeline reload validation were completed. The order-time availability of `prep_time_min` and `rider_load` must be confirmed before deployment.
