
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
