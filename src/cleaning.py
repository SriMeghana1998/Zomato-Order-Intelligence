
import pandas as pd


def count_missing(df):
    """Count missing cells in the four specified data columns."""
    columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]
    return int(df[columns].isna().sum().sum())


def clean_orders(df):
    """Clean raw order data using the four required cleaning steps."""

    print("Raw rows:", len(df))
    print("Raw missing cells:", count_missing(df))

    # Cleaning Step 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    print("After step 1 - rows:", len(df))
    print("After step 1 - missing cells:", count_missing(df))

    # Cleaning Step 2: Standardise text values
    text_columns = df.select_dtypes(include=["object"]).columns

    for column in text_columns:
        df[column] = df[column].str.strip()

    # Standardise city names
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    # Convert the text NA in weather into a real missing value
    df["weather"] = df["weather"].replace("NA", pd.NA)

    print("After step 2 - rows:", len(df))
    print("After step 2 - missing cells:", count_missing(df))

        # Cleaning Step 3: Correct data types

    # Convert order value from text to numeric
    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace(r"[^\d.]", "", regex=True)
        .astype(float)
    )

    # Identify dates stored in year-first format
    year_first = df["order_ts"].str.match(r"^\d{4}-")

    # Create an empty datetime column
    parsed_dates = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # Parse year-first dates
    parsed_dates.loc[year_first] = pd.to_datetime(
        df.loc[year_first, "order_ts"],
        format="%Y-%m-%d %H:%M"
    )

    # Parse day-first dates
    parsed_dates.loc[~year_first] = pd.to_datetime(
        df.loc[~year_first, "order_ts"],
        format="%d/%m/%Y %H:%M"
    )

    df["order_ts"] = parsed_dates

    print("After step 3 - rows:", len(df))
    print("After step 3 - missing cells:", count_missing(df))

    # Cleaning Step 4: Remove impossible records
    df = df.loc[
        (df["items"] != 0) &
        (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()

    print("After step 4 - rows:", len(df))
    print("After step 4 - missing cells:", count_missing(df))

    return df

def flag_outliers(train_df, test_df):
    """
    Identify order-value outliers using IQR limits
    calculated from training data only.
    """

    # Calculate quartiles using training data
    q1 = train_df["order_value_inr"].quantile(0.25)
    q3 = train_df["order_value_inr"].quantile(0.75)

    # Calculate interquartile range
    iqr = q3 - q1

    # Calculate outlier boundaries
    lower_limit = q1 - (1.5 * iqr)
    upper_limit = q3 + (1.5 * iqr)

    # Flag outliers in training data
    train_df = train_df.copy()
    train_df["is_value_outlier"] = (
        (train_df["order_value_inr"] < lower_limit) |
        (train_df["order_value_inr"] > upper_limit)
    )

    # Apply the same training limits to testing data
    test_df = test_df.copy()
    test_df["is_value_outlier"] = (
        (test_df["order_value_inr"] < lower_limit) |
        (test_df["order_value_inr"] > upper_limit)
    )

    print("\nIQR Outlier Analysis")
    print("--------------------")
    print("Q1:", round(q1, 2))
    print("Q3:", round(q3, 2))
    print("IQR:", round(iqr, 2))
    print("Lower limit:", round(lower_limit, 2))
    print("Upper limit:", round(upper_limit, 2))

    print("Training outliers:", int(train_df["is_value_outlier"].sum()))
    print("Testing outliers:", int(test_df["is_value_outlier"].sum()))

    return train_df, test_df


def impute_train_test(train_df, test_df):
    """
    Impute missing values using statistics calculated
    from training data only.
    """

    train_df = train_df.copy()
    test_df = test_df.copy()

    # Numerical columns use training medians
    numerical_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    # Calculate medians using training data only
    medians = train_df[numerical_columns].median()

    # Apply the same medians to training and testing data
    train_df[numerical_columns] = (
        train_df[numerical_columns].fillna(medians)
    )

    test_df[numerical_columns] = (
        test_df[numerical_columns].fillna(medians)
    )

    # Weather uses the most frequent training category
    weather_mode = train_df["weather"].mode()[0]

    train_df["weather"] = train_df["weather"].fillna(weather_mode)
    test_df["weather"] = test_df["weather"].fillna(weather_mode)

    print("\nImputation Statistics")
    print("---------------------")

    for column in numerical_columns:
        print(f"{column} median: {medians[column]:.2f}")

    print("Weather mode:", weather_mode)

    print("\nRemaining missing values:")
    print("Training:", int(train_df[numerical_columns + ["weather"]].isna().sum().sum()))
    print("Testing:", int(test_df[numerical_columns + ["weather"]].isna().sum().sum()))

    return train_df, test_df

