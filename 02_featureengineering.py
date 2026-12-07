
import pandas as pd
import numpy as np

# Load preprocessed datasets
train = pd.read_csv("ecommerce_returns_preprocessed.csv")
unseen = pd.read_csv("unseen_orders_preprocessed.csv")

def create_features(df):
    # Discount Percentage
    df["discount_percentage"] = (
        df["discount_amount_inr"] /
        df["original_price_inr"].replace(0, np.nan)
    ) * 100

    # Delivery Delay
    df["delivery_delay"] = (
        df["actual_delivery_days"] -
        df["promised_delivery_days"]
    )

    # Customer Return Frequency
    df["customer_return_frequency"] = (
        df["previous_returns"] /
        df["previous_orders"].replace(0, np.nan)
    )

    # Replace infinite and missing values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    return df

# Apply feature engineering
train = create_features(train)
unseen = create_features(unseen)

# Save datasets
train.to_csv("ecommerce_returns_features.csv", index=False)
unseen.to_csv("unseen_orders_features.csv", index=False)

print("Feature Engineering Completed Successfully!")
print("Training Dataset Shape:", train.shape)
print("Unseen Dataset Shape:", unseen.shape)

print("\nNew Features:")
print(train[[
    "discount_percentage",
    "delivery_delay",
    "customer_return_frequency"
]].head())
