
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test
)


def main():
    # Step 1: Load the original raw orders dataset
    raw_orders = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    # Step 2: Clean the raw orders
    cleaned_orders = clean_orders(raw_orders)

    # Step 3: Save the cleaned dataset
    cleaned_orders.to_csv(
        "data/orders_cleaned.csv",
        index=False
    )

    # Step 4: Split data into training and testing datasets
    train_data, test_data = train_test_split(
        cleaned_orders,
        test_size=0.20,
        random_state=42,
        stratify=cleaned_orders["cancelled"]
    )

        # Step 5: Detect outliers using training data only
    train_data, test_data = flag_outliers(
        train_data,
        test_data
    )

    # Step 6: Save datasets with outlier flags
    train_data.to_csv("data/train.csv", index=False)
    test_data.to_csv("data/test.csv", index=False)
    # Step 7: Impute missing values using training statistics
    train_imputed, test_imputed = impute_train_test(
        train_data,
        test_data
    )

    # Step 8: Save imputed datasets separately
    train_imputed.to_csv(
        "data/train_imputed.csv",
        index=False
    )

    test_imputed.to_csv(
        "data/test_imputed.csv",
        index=False
    )

    print("\nImputed datasets saved successfully!")
    print("\nTraining rows:", len(train_data))
    print("Testing rows:", len(test_data))

    print(
        "Training cancellation rate:",
        round(train_data["cancelled"].mean(), 4)
    )

    print(
        "Testing cancellation rate:",
        round(test_data["cancelled"].mean(), 4)
    )

    print("\nCleaning completed successfully!")
    print("Cleaned dataset shape:", cleaned_orders.shape)
    print("Saved to: data/orders_cleaned.csv")


if __name__ == "__main__":
    main()
