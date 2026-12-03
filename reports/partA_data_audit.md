# Part A – Data Foundation and Statistical Audit

## 1. Raw Dataset Overview

The original `orders.csv` dataset contains 12,400 rows and 16 columns.

- Total records: 12,400
- Unique order IDs: 12,000
- Exact duplicate rows: 400
- Initial missing cells across the four audited columns: 1,245

The four columns used for missing-value auditing are:
- `distance_km`
- `prep_time_min`
- `rider_load`
- `weather`

## 2. Data Cleaning Summary

The data cleaning process was performed in four steps, in the required order.

1. **Remove exact duplicates:** Removed exact duplicate records, keeping the first occurrence of each duplicate.
2. **Standardise strings:** Stripped whitespace, converted city names to title case, mapped Bangalore to Bengaluru, and replaced the text value `"NA"` in weather with a true missing value.
3. **Correct data types:** Converted `order_value_inr` from text into numeric values and parsed `order_ts` using two explicit date formats:
   - `%Y-%m-%d %H:%M`
   - `%d/%m/%Y %H:%M`
4. **Remove impossible values:** Removed records with zero items and records with negative delivery distance. Missing delivery distances were retained.

## 3. Cleaning Checkpoint Results

The following table records the row count and total missing cells after each cleaning step.

| Stage | Rows | Missing Cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| After step 1 – Duplicate removal | 12,000 | 1,200 |
| After step 2 – String standardisation | 12,000 | 1,440 |
| After step 3 – Type correction | 12,000 | 1,440 |
| After step 4 – Impossible-record removal | 11,960 | 1,437 |

The missing-cell count increases by 240 after step 2 because the text value `"NA"` is converted into a true missing value.

A total of 400 duplicate rows and 40 impossible records were removed.

## 4. Final Dataset Validation

The cleaned dataset was validated using assertions.

- Final row count: 11,960
- Final column count: 16
- No exact duplicate rows remain.
- Exactly five city values remain: Bengaluru, Delhi, Hyderabad, Mumbai and Pune.
- All item counts are at least 1.
- Delivery distance is positive wherever present.
- All timestamps are parsed and fall within the required period.
- `order_value_inr` is numeric.

The cleaned dataset is saved as `data/orders_cleaned.csv`.

## 5. Training and Test Split

The cleaned dataset was divided into training and test sets using an 80:20 split.

- Random state: 42
- Stratification column: `cancelled`
- Training rows: 9,568
- Test rows: 2,392
- Training cancellation rate: 0.0654
- Test cancellation rate: 0.0656

The split was performed before calculating outlier fences, imputation values and exploratory statistics.

### 5.1 Outlier Detection

The Interquartile Range (IQR) method was used to identify unusual order values.

The IQR boundaries were calculated using the training dataset only.

| Metric | Value |
|---|---:|
| Q1 | 404.00 |
| Q3 | 1,066.00 |
| IQR | 662.00 |
| Lower fence | -589.00 |
| Upper fence | 2,059.00 |

The outlier flag was applied to both training and test datasets using the training-derived boundaries.

| Dataset | Total Rows | Outlier Rows |
|---|---:|---:|
| Training | 9,568 | 124 |
| Test | 2,392 | 30 |

Outlier records were retained. They were flagged using the `is_value_outlier` column and were not deleted or capped.

### 5.2 Missing Value Imputation

Missing values were handled using statistics calculated from the training dataset only.

- Numeric columns: Training-set median
- Weather: Training-set mode

| Column | Training Imputation Value |
|---|---:|
| distance_km | 3.56 |
| prep_time_min | 18.20 |
| rider_load | 2.00 |
| weather | clear |

The same values were applied to the test dataset.

| Dataset | Missing Before Imputation | Missing After Imputation |
|---|---:|---:|
| Training | 1,148 | 0 |
| Test | 289 | 0 |

The original `data/train.csv` and `data/test.csv` retain their missing values. The imputed datasets are saved separately as:

- `data/train_imputed.csv`
- `data/test_imputed.csv`

No test-set statistics were used to calculate the imputation values.

## 6. Data Integration Using Pandas

The imputed training dataset was merged with the restaurant and customer datasets using left joins.

- First join: `restaurant_id`
- Second join: `customer_id`
- Merge indicators: `_merge_restaurant` and `_merge_customer`
- Customer city was dropped before merging to avoid duplicate city columns.

### 6.1 Merge Validation

| Merge Indicator | Both | Left Only | Right Only |
|---|---:|---:|---:|
| Restaurant merge | 9,568 | 0 | 0 |
| Customer merge | 9,568 | 0 | 0 |

The final merged dataset contains 9,568 rows and 27 columns.

Assertions confirmed that no training records were unmatched in either merge.

### 6.2 Mean Delivery Time, Order Count and Cancellation Rate by City and Weather

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 51.683 | 1,332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1,304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1,249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1,502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1,372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

### 6.3 Percentage of Deliveries Above 60 Minutes by City

| City | Total Orders | Orders Above 60 Minutes | Percentage |
|---|---:|---:|---:|
| Bengaluru | 1,892 | 573 | 30.285% |
| Delhi | 1,862 | 572 | 30.720% |
| Hyderabad | 1,733 | 506 | 29.198% |
| Mumbai | 2,119 | 638 | 30.109% |
| Pune | 1,962 | 589 | 30.020% |

These results were calculated using the imputed training dataset only.

## 7. NumPy Analysis and Verification

The same imputed training dataset was converted into NumPy arrays.

Boolean masks and axis-based operations were used to calculate:

1. The percentage of orders with delivery time above 60 minutes for each city.
2. A 5 × 3 matrix of mean delivery time by city and weather.

Python loops over individual rows were not used.

### 7.1 City-wise Percentage Above 60 Minutes

| City | NumPy Percentage |
|---|---:|
| Bengaluru | 30.285% |
| Delhi | 30.720% |
| Hyderabad | 29.198% |
| Mumbai | 30.109% |
| Pune | 30.020% |

### 7.2 City and Weather Mean Delivery Time Matrix

Weather column order: clear, heavy_rain, rain.

| City | Clear | Heavy Rain | Rain |
|---|---:|---:|---:|
| Bengaluru | 51.683 | 65.616 | 57.988 |
| Delhi | 51.388 | 64.714 | 57.213 |
| Hyderabad | 51.418 | 65.839 | 56.650 |
| Mumbai | 51.495 | 64.611 | 58.150 |
| Pune | 51.621 | 67.694 | 57.215 |

### 7.3 NumPy vs Pandas Verification

| Validation | Maximum Absolute Difference |
|---|---:|
| City-wise percentage | 0.000000 |
| City-weather mean matrix | 1.0658141036401503e-13 |

Both NumPy calculations matched their corresponding Pandas results within the required tolerance of 1e-6.

## 8. Exploratory Data Analysis

EDA was performed using the training dataset only.

### 8.1 Skewness Before and After Log Transformation

The log transformation used was `log1p`, which applies log(1 + x).

| Feature | Skewness Before Log | Skewness After Log |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

**Interpretation:**

Delivery time initially showed moderate positive skewness. After log transformation, its distribution became approximately symmetric.

Order value showed extreme positive skewness. The log transformation significantly reduced the skewness, although the distribution remained moderately right-skewed.

The transformed values were used for analysis without overwriting the original feature columns.

### 8.2 Top Three Features Correlated with Delivery Time

| Feature | Correlation with Delivery Time |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

**Interpretation:**

Distance has the strongest positive linear correlation with delivery time, followed by preparation time and rider load.

This suggests that longer delivery distances are associated with longer delivery times. However, correlation does not establish causation.

## 9. Data Quality Assessment

The raw dataset was assessed across four data quality dimensions.

| Dimension | Defect Identified | Affected Rows | Cleaning Action |
|---|---|---:|---|
| Accuracy | Zero item counts and negative delivery distances | 40 | Removed impossible records in cleaning step 4 |
| Completeness | Missing values and text "NA" in audited fields | 1,432 | Standardised text "NA" in step 2; imputed missing values using training statistics |
| Consistency | Mixed date formats, inconsistent city values and text-formatted order values | 4,574 | Standardised strings and converted data types in steps 2 and 3 |
| Timeliness | Unparseable or out-of-window timestamps | 0 | No correction required |

### 9.1 Consistency Defect Breakdown

- Day-first date format records: 2,484
- Inconsistent city records: 1,481
- Text-formatted order value records: 1,254

These categories may overlap because a single row can contain more than one consistency defect. Therefore, their individual counts are not expected to add up to the total number of affected consistency rows.

The timeliness assessment found no unparseable timestamps or timestamps outside the required period of 1 January 2026 to 30 April 2026.

## 10. Hypothesis Testing

All hypothesis tests use the imputed training dataset. The significance level for each test is 0.05.

### 10.1 Hypothesis 1 – Weather Impact on Delivery Time

**Business question:** Is there a statistically significant difference in delivery-time distributions between clear and rainy weather?

**Hypotheses:**

- H₀: There is no statistically significant difference in delivery-time distributions between clear and rainy weather.
- H₁: There is a statistically significant difference in delivery-time distributions between clear and rainy weather.

**Methodology:**

- Selected 500 observations from each weather group using random state 42.
- Used the Shapiro-Wilk test to assess normality.
- Selected the Mann–Whitney U test based on the normality assessment.

**Results:**

| Metric | Result |
|---|---:|
| Statistical test | Mann–Whitney U |
| Test statistic | 5,216,525.0 |
| P-value | 3.269917044535404e-65 |
| Significance level | 0.05 |

**Decision:** Reject the null hypothesis because the p-value is below 0.05.

**Business interpretation:** There is statistically significant evidence that delivery-time distributions differ between clear and rainy weather. This indicates an association between weather conditions and delivery-time differences but does not establish causation.

### 10.2 Hypothesis 2 – Delivery Time Differences Across Cities

**Business question:** Is there a statistically significant difference in delivery times across the five cities?

**Hypotheses:**

- H₀: The delivery-time distributions are the same across the five cities.
- H₁: At least one city has a different delivery-time distribution.

**Statistical test:** Pending implementation.

**Test statistic:** Pending.

**P-value:** Pending.

**Significance level:** 0.05.

**Decision and business interpretation:** To be completed after running the test.

### 10.3 Hypothesis 3 – Payment Mode and Cancellation

**Business question:** Is payment mode statistically associated with order cancellation?

**Hypotheses:**

- H₀: Payment mode and cancellation are independent.
- H₁: Payment mode and cancellation are associated.

**Statistical test:** Chi-square test of independence.

**Observed frequency table:** Pending.

**Expected frequency table:** Pending.

**Test statistic:** Pending.

**P-value:** Pending.

**Significance level:** 0.05.

**Decision and business interpretation:** To be completed after running the test.

A statistically significant association does not prove that payment mode causes order cancellation. Other factors may influence both variables.

### 10.4 Hypothesis 4 – 95% Confidence Interval for Mean Delivery Time

The 95% confidence interval will be calculated using:

CI = x̄ ± 1.96 × (s / √n)

Where:

- x̄ = Sample mean delivery time
- s = Sample standard deviation
- n = Number of training observations

**Sample mean:** Pending.

**Standard deviation:** Pending.

**Sample size:** Pending.

**95% confidence interval:** Pending.

**Interpretation:** A 95% confidence interval means that if the same sampling procedure were repeated many times, approximately 95% of the resulting intervals would contain the true population mean.

### 10.5 Type I and Type II Errors for Hypothesis 1

- **Type I error:** Concluding that clear and rainy weather have different delivery-time distributions when no true difference exists.
- **Type II error:** Failing to identify a real difference in delivery-time distributions between clear and rainy weather.

## 11. Reproducibility and Output Files

The following scripts and datasets support Part A.

**Scripts:**
- `src/cleaning.py`
- `scripts/partA_clean_and_audit.py`
- `scripts/partA_analysis.py`

**Generated datasets:**
- `data/orders_cleaned.csv`
- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`

The analysis scripts use the training dataset for exploratory analysis, outlier calculations, imputation statistics and hypothesis testing. The test dataset is reserved for later model evaluation.

Run the scripts from the repository root using:

```bat
set PYTHONPATH=. && python scripts\partA_clean_and_audit.py
```

```bat
set PYTHONPATH=. && python scripts\partA_analysis.py
```

All random sampling uses random state 42 for reproducibility.


## 10. Hypothesis Testing

All four hypothesis tests were performed using the imputed training dataset (`train_imputed.csv`) containing 9,568 observations. The significance level for all tests was set to α = 0.05.

### Hypothesis 1: Weather impact on delivery time

**Objective:** Determine whether delivery times differ between clear and rainy weather.

**Hypotheses:**
- H0: Delivery-time distributions are the same under clear and rainy weather.
- H1: Delivery-time distributions differ between clear and rainy weather.

**Normality assessment using Shapiro–Wilk test:**

| Weather | Observations | Mean delivery time | Shapiro–Wilk p-value |
|---|---:|---:|---:|
| Clear | 6,759 | 51.52 min | 2.1747 × 10⁻⁹ |
| Rain | 2,053 | 57.47 min | 9.2317 × 10⁻⁶ |

Both normality-test p-values are below 0.05, indicating evidence against normality. Therefore, the non-parametric Mann–Whitney U test was selected.

**Test results:**
- Test: Mann–Whitney U
- U statistic: 5,216,525.0
- p-value: 3.2699 × 10⁻⁶⁵
- Decision: Reject H0.

**Business interpretation:** Delivery-time distributions differ significantly between clear and rainy weather. The observed mean delivery time is higher during rainy weather (57.47 minutes) than during clear weather (51.52 minutes).

### Hypothesis 2: Delivery-time differences across cities

**Objective:** Determine whether delivery times differ across the five cities.

**Hypotheses:**
- H0: Delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.

**City group details:**

| City | Observations | Mean delivery time |
|---|---:|---:|
| Bengaluru | 1,892 | 54.11 min |
| Delhi | 1,862 | 53.73 min |
| Hyderabad | 1,733 | 53.51 min |
| Mumbai | 2,119 | 54.00 min |
| Pune | 1,962 | 54.17 min |

Kruskal–Wallis was selected as the non-parametric test because the normality assessment in Hypothesis 1 indicated non-normality.

**Test results:**
- Test: Kruskal–Wallis
- Test statistic: 2.9936
- p-value: 0.5589
- Decision: Fail to reject H0.

**Business interpretation:** The test did not detect a statistically significant difference in delivery-time distributions across the five cities. The observed mean delivery times are relatively close.

### Hypothesis 3: Payment mode and order cancellation

**Objective:** Determine whether payment mode is associated with order cancellation.

**Hypotheses:**
- H0: Payment mode and order cancellation are independent.
- H1: Payment mode and order cancellation are associated.

**Observed frequency table:**

| Payment mode | Not cancelled | Cancelled |
|---|---:|---:|
| Card | 1,841 | 96 |
| COD | 1,574 | 247 |
| UPI | 4,653 | 245 |
| Wallet | 874 | 38 |

**Expected frequency table:**

| Payment mode | Not cancelled | Cancelled |
|---|---:|---:|
| Card | 1,810.27 | 126.73 |
| COD | 1,701.86 | 119.14 |
| UPI | 4,577.54 | 320.46 |
| Wallet | 852.33 | 59.67 |

**Test results:**
- Test: Chi-square test of independence
- Chi-square statistic: 182.2249
- Degrees of freedom: 3
- p-value: 2.9172 × 10⁻³⁹
- Decision: Reject H0.

**Observed cancellation rates:**

| Payment mode | Cancellation rate |
|---|---:|
| Card | 4.96% |
| COD | 13.56% |
| UPI | 5.00% |
| Wallet | 4.17% |

**Business interpretation:** Payment mode and order cancellation are statistically associated. COD has the highest observed cancellation rate. This association does not establish that payment mode causes cancellation.

### Hypothesis 4: 95% confidence interval for mean delivery time

**Objective:** Estimate the population mean delivery time using the training dataset.

**Calculated statistics:**

| Metric | Value |
|---|---:|
| Sample size | 9,568 |
| Sample mean | 53.9166 minutes |
| Sample standard deviation | 14.5575 minutes |
| Standard error | 0.1488 minutes |
| Margin of error | 0.2917 minutes |

**95% confidence interval:**

- Lower limit: 53.6249 minutes
- Upper limit: 54.2083 minutes

**Business interpretation:** We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes.

### Type I and Type II errors

- **Type I error:** Rejecting a true null hypothesis. For example, concluding that weather significantly affects delivery-time distributions when no actual difference exists.
- **Type II error:** Failing to reject a false null hypothesis. For example, concluding that there is insufficient evidence of a city-level difference when a real difference exists.

### Overall findings

1. Weather is significantly associated with differences in delivery-time distributions.
2. No statistically significant city-level difference was detected.
3. Payment mode is significantly associated with order cancellation.
4. The estimated population mean delivery time is between 53.62 and 54.21 minutes at the 95% confidence level.