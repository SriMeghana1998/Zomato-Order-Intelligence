
import numpy as np
import pandas as pd

# --------------------------------------------------
# STEP 1: LOAD THE IMPUTED TRAINING DATA
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

print("Training data shape:", train.shape)

# --------------------------------------------------
# STEP 2: MERGE WITH RESTAURANTS
# --------------------------------------------------

merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_restaurant"
)

# --------------------------------------------------
# STEP 3: MERGE WITH CUSTOMERS
# --------------------------------------------------

# Customer city is not needed because orders already
# contain the city column.

customers_for_merge = customers.drop(columns=["city"])

merged = merged.merge(
    customers_for_merge,
    on="customer_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_customer"
)

# --------------------------------------------------
# STEP 4: VALIDATE BOTH JOINS
# --------------------------------------------------

print("\nRestaurant join results:")
print(merged["_merge_restaurant"].value_counts())

print("\nCustomer join results:")
print(merged["_merge_customer"].value_counts())

assert (merged["_merge_restaurant"] == "both").all()
assert (merged["_merge_customer"] == "both").all()

assert len(merged) == len(train)

print("\nBoth joins validated successfully!")
print("Final merged shape:", merged.shape)

# --------------------------------------------------
# STEP 5: PANDAS ANALYSIS BY CITY AND WEATHER
# --------------------------------------------------

city_weather_analysis = (
    merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

print("\nPANDAS: CITY AND WEATHER ANALYSIS")
print(city_weather_analysis.round(3).to_string(index=False))


# --------------------------------------------------
# STEP 6: PERCENTAGE OF DELIVERIES ABOVE 60 MINUTES
# --------------------------------------------------

merged["over_60"] = (
    merged["delivery_time_min"] > 60
).astype(int)

city_delay_analysis = (
    merged.groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        orders_over_60=("over_60", "sum")
    )
)

city_delay_analysis["percentage_over_60"] = (
    city_delay_analysis["orders_over_60"]
    / city_delay_analysis["total_orders"]
    * 100
)

print("\nPANDAS: CITY-WISE DELIVERIES ABOVE 60 MINUTES")
print(city_delay_analysis.round(3).to_string())
# --------------------------------------------------
# STEP 7: CONVERT PANDAS COLUMNS INTO NUMPY ARRAYS
# --------------------------------------------------

cities = np.array(sorted(merged["city"].unique()))
weather_types = np.array(sorted(merged["weather"].unique()))

city_values = merged["city"].to_numpy()
weather_values = merged["weather"].to_numpy()

delivery_times = merged["delivery_time_min"].to_numpy(dtype=float)

print("\nNUMPY ARRAY SHAPES")
print("Cities:", cities)
print("Weather:", weather_types)
print("Delivery times:", delivery_times.shape)


# --------------------------------------------------
# STEP 8: NUMPY CITY-WISE PERCENTAGE ABOVE 60 MINUTES
# --------------------------------------------------

# Create one Boolean column for each city.
city_masks = city_values[:, None] == cities[None, :]

# Count orders in each city.
city_counts = city_masks.sum(axis=0)

# Count orders above 60 minutes in each city.
over_60_counts = (
    city_masks & (delivery_times[:, None] > 60)
).sum(axis=0)

# Calculate percentages.
numpy_city_percentages = (
    over_60_counts / city_counts
) * 100

print("\nNUMPY: CITY-WISE DELIVERIES ABOVE 60 MINUTES")

for i, city in enumerate(cities):
    print(city, round(numpy_city_percentages[i], 3))


# --------------------------------------------------
# STEP 9: NUMPY 5 x 3 CITY-WEATHER MEAN MATRIX
# --------------------------------------------------

# Identify matching city and weather for every order.
weather_masks = (
    weather_values[:, None] == weather_types[None, :]
)

# Combine city and weather conditions.
combined_masks = (
    city_masks[:, :, None]
    & weather_masks[:, None, :]
)

# Count orders in each city-weather combination.
combination_counts = combined_masks.sum(axis=0)

# Calculate total delivery time in each combination.
combination_sums = (
    combined_masks * delivery_times[:, None, None]
).sum(axis=0)

# Calculate mean delivery time.
numpy_mean_matrix = combination_sums / combination_counts

print("\nNUMPY: CITY-WEATHER MEAN DELIVERY TIME MATRIX")
print("Weather columns:", weather_types)
print(numpy_mean_matrix.round(3))


# --------------------------------------------------
# STEP 10: VERIFY NUMPY RESULTS AGAINST PANDAS
# --------------------------------------------------

pandas_percentages = (
    city_delay_analysis
    .reindex(cities)["percentage_over_60"]
    .to_numpy()
)

pandas_mean_matrix = (
    city_weather_analysis
    .pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )
    .reindex(index=cities, columns=weather_types)
    .to_numpy()
)

percentage_difference = np.max(
    np.abs(numpy_city_percentages - pandas_percentages)
)

matrix_difference = np.max(
    np.abs(numpy_mean_matrix - pandas_mean_matrix)
)

print("\nNUMPY VS PANDAS VERIFICATION")
print("Maximum percentage difference:", percentage_difference)
print("Maximum matrix difference:", matrix_difference)

assert np.allclose(
    numpy_city_percentages,
    pandas_percentages,
    atol=1e-6,
    rtol=0
)

assert np.allclose(
    numpy_mean_matrix,
    pandas_mean_matrix,
    atol=1e-6,
    rtol=0
)

print("\nSUCCESS: NUMPY AND PANDAS RESULTS MATCH!")

# --------------------------------------------------
# STEP 11: EXPLORATORY DATA ANALYSIS - SKEWNESS
# --------------------------------------------------

# Use the imputed training data only.
# Do not use the test dataset for exploratory statistics.

print("\nEDA: SKEWNESS ANALYSIS")

skewness_results = []

for column in ["delivery_time_min", "order_value_inr"]:

    original_skew = train[column].skew()

    log_values = np.log1p(train[column])

    log_skew = log_values.skew()

    skewness_results.append({
        "feature": column,
        "skew_before_log": original_skew,
        "skew_after_log": log_skew
    })

skewness_table = pd.DataFrame(skewness_results)

print(skewness_table.round(4).to_string(index=False))


# --------------------------------------------------
# STEP 12: TOP THREE FEATURES CORRELATED WITH ETA
# --------------------------------------------------

print("\nEDA: TOP THREE FEATURES CORRELATED WITH DELIVERY TIME")

# Select numeric columns only.
numeric_data = train.select_dtypes(include=np.number)

# Calculate correlations.
correlation_matrix = numeric_data.corr()

# Extract correlations with delivery time.
eta_correlations = (
    correlation_matrix["delivery_time_min"]
    .drop("delivery_time_min")
)

# Rank by absolute correlation strength.
top_three = (
    eta_correlations
    .reindex(eta_correlations.abs().sort_values(ascending=False).index)
    .head(3)
)

correlation_table = pd.DataFrame({
    "feature": top_three.index,
    "correlation_with_delivery_time": top_three.values
})

print(correlation_table.round(4).to_string(index=False))
# --------------------------------------------------
# STEP 13: DATA QUALITY ASSESSMENT
# --------------------------------------------------

raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# ACCURACY: impossible item counts or negative distances
items_numeric = pd.to_numeric(raw["items"], errors="coerce")
distance_numeric = pd.to_numeric(
    raw["distance_km"], errors="coerce"
)

accuracy_mask = (
    (items_numeric == 0)
    | (distance_numeric < 0)
)

# COMPLETENESS: missing values or text NA
completeness_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

completeness_mask = (
    raw[completeness_columns].isna().any(axis=1)
    | raw["weather"].eq("NA")
)

# CONSISTENCY: date formats, city names and order values
day_first_mask = raw["order_ts"].str.match(
    r"^\d{2}/\d{2}/\d{4}",
    na=False
)

standard_city = (
    raw["city"]
    .astype("string")
    .str.strip()
    .str.title()
    .replace({"Bangalore": "Bengaluru"})
)

city_inconsistent_mask = (
    raw["city"].astype("string") != standard_city
)

order_value_text_mask = (
    raw["order_value_inr"]
    .astype(str)
    .str.contains(r"[^\d.]", regex=True)
)

consistency_mask = (
    day_first_mask
    | city_inconsistent_mask
    | order_value_text_mask
)

# TIMELINESS: check timestamp window
parsed_ts = pd.Series(
    pd.NaT,
    index=raw.index,
    dtype="datetime64[ns]"
)

parsed_ts.loc[day_first_mask] = pd.to_datetime(
    raw.loc[day_first_mask, "order_ts"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

year_first_mask = ~day_first_mask

parsed_ts.loc[year_first_mask] = pd.to_datetime(
    raw.loc[year_first_mask, "order_ts"],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

start_window = pd.Timestamp("2026-01-01 00:00")
end_window = pd.Timestamp("2026-04-30 23:59")

timeliness_mask = (
    parsed_ts.isna()
    | (parsed_ts < start_window)
    | (parsed_ts > end_window)
)

# DISPLAY COUNTS
print("\nDATA QUALITY COUNTS")

print("Accuracy affected rows:", accuracy_mask.sum())
print("Completeness affected rows:", completeness_mask.sum())
print("Consistency affected rows:", consistency_mask.sum())
print("Timeliness affected rows:", timeliness_mask.sum())

print("\nCONSISTENCY DETAILS")
print("Day-first date format rows:", day_first_mask.sum())
print("Inconsistent city rows:", city_inconsistent_mask.sum())
print("Text-formatted order value rows:", order_value_text_mask.sum())

# --------------------------------------------------
# STEP 14: HYPOTHESIS 1 - WEATHER IMPACT
# --------------------------------------------------

from scipy import stats

print("\nHYPOTHESIS 1: WEATHER IMPACT ON DELIVERY TIME")

# Select clear and rain observations
clear_times = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
]

rain_times = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
]

# Take reproducible samples of 500 observations
clear_sample = clear_times.sample(
    n=500,
    random_state=42
)

rain_sample = rain_times.sample(
    n=500,
    random_state=42
)

# Shapiro-Wilk normality tests
clear_shapiro = stats.shapiro(clear_sample)
rain_shapiro = stats.shapiro(rain_sample)

print("\nNORMALITY TEST")
print("Clear weather p-value:", clear_shapiro.pvalue)
print("Rain weather p-value:", rain_shapiro.pvalue)

# Select the appropriate statistical test
if clear_shapiro.pvalue > 0.05 and rain_shapiro.pvalue > 0.05:

    test_name = "Independent Samples t-test"

    test_result = stats.ttest_ind(
        clear_times,
        rain_times,
        equal_var=False
    )

else:

    test_name = "Mann-Whitney U test"

    test_result = stats.mannwhitneyu(
        clear_times,
        rain_times,
        alternative="two-sided"
    )

# Display results
alpha = 0.05

print("\nGROUP DETAILS")
print("Clear observations:", len(clear_times))
print("Rain observations:", len(rain_times))
print("Clear mean delivery time:", clear_times.mean())
print("Rain mean delivery time:", rain_times.mean())

print("\nHYPOTHESIS TEST RESULT")
print("Selected test:", test_name)
print("Test statistic:", test_result.statistic)
print("P-value:", test_result.pvalue)

if test_result.pvalue < alpha:
    print("Decision: Reject the null hypothesis")
    print("Conclusion: Delivery times differ significantly between clear and rainy weather.")
else:
    print("Decision: Fail to reject the null hypothesis")
    print("Conclusion: Insufficient evidence of a significant difference in delivery times.")
# ============================================================
# HYPOTHESIS 2: DELIVERY TIME DIFFERENCES ACROSS FIVE CITIES
# ============================================================

print("\nHYPOTHESIS 2: CITY IMPACT ON DELIVERY TIME")

# Create one delivery-time group for each city
city_names = sorted(train["city"].unique())

city_groups = [
    train.loc[train["city"] == city, "delivery_time_min"]
    for city in city_names
]

# Display group details
print("\nCITY GROUP DETAILS")

for city, group in zip(city_names, city_groups):
    print(
        f"{city}: "
        f"Observations = {len(group)}, "
        f"Mean delivery time = {group.mean():.2f}"
    )

# Hypotheses
# H0: Delivery-time distributions are the same across all cities.
# H1: At least one city's delivery-time distribution differs.

# Kruskal-Wallis test
kruskal_result = stats.kruskal(*city_groups)

alpha = 0.05

print("\nHYPOTHESIS TEST RESULT")
print("Selected test: Kruskal-Wallis test")
print("Test statistic:", kruskal_result.statistic)
print("P-value:", kruskal_result.pvalue)

if kruskal_result.pvalue < alpha:
    print("Decision: Reject the null hypothesis")
    print(
        "Conclusion: Delivery-time distributions differ "
        "significantly across at least two cities."
    )
else:
    print("Decision: Fail to reject the null hypothesis")
    print(
        "Conclusion: No statistically significant difference "
        "was detected across the five cities."
    )
# ============================================================
# HYPOTHESIS 3: PAYMENT MODE AND ORDER CANCELLATION
# ============================================================

print("\nHYPOTHESIS 3: PAYMENT MODE VS ORDER CANCELLATION")

# H0: Payment mode and cancellation are independent.
# H1: Payment mode and cancellation are associated.

# Create observed frequency table
observed = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)

print("\nOBSERVED FREQUENCY TABLE")
print(observed)

# Perform Chi-square test
chi2_stat, p_value, degrees_freedom, expected = (
    stats.chi2_contingency(observed)
)

expected_df = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nEXPECTED FREQUENCY TABLE")
print(expected_df.round(2))

alpha = 0.05

print("\nHYPOTHESIS TEST RESULT")
print("Selected test: Chi-square test of independence")
print("Chi-square statistic:", chi2_stat)
print("Degrees of freedom:", degrees_freedom)
print("P-value:", p_value)

if p_value < alpha:
    print("Decision: Reject the null hypothesis")
    print(
        "Conclusion: Payment mode and order cancellation "
        "are significantly associated."
    )
else:
    print("Decision: Fail to reject the null hypothesis")
    print(
        "Conclusion: No statistically significant association "
        "was detected between payment mode and cancellation."
    )
# ============================================================
# HYPOTHESIS 4: 95% CONFIDENCE INTERVAL FOR DELIVERY TIME
# ============================================================

print("\nHYPOTHESIS 4: 95% CONFIDENCE INTERVAL")

# Use delivery times from the imputed training dataset
delivery_times = train["delivery_time_min"]

# Calculate sample statistics
sample_mean = delivery_times.mean()
sample_std = delivery_times.std(ddof=1)
sample_size = len(delivery_times)

# Calculate standard error
standard_error = sample_std / np.sqrt(sample_size)

# Calculate 95% confidence interval
margin_of_error = 1.96 * standard_error

lower_limit = sample_mean - margin_of_error
upper_limit = sample_mean + margin_of_error

print("Sample size:", sample_size)
print("Sample mean:", sample_mean)
print("Sample standard deviation:", sample_std)
print("Standard error:", standard_error)
print("Margin of error:", margin_of_error)

print("\n95% CONFIDENCE INTERVAL")
print(f"Lower limit: {lower_limit:.4f} minutes")
print(f"Upper limit: {upper_limit:.4f} minutes")

print(
    f"We are 95% confident that the population mean delivery "
    f"time lies between {lower_limit:.2f} and "
    f"{upper_limit:.2f} minutes."
)