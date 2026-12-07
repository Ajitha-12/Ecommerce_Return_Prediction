
import pandas as pd
import numpy as np

# Load datasets
df = pd.read_csv("ecommerce_returns.csv")
unseen = pd.read_csv("unseen_orders.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicate Records:", df.duplicated().sum())

# Preserve IDs
train_ids = df["order_id"].copy()
unseen_ids = unseen["order_id"].copy()

# Handle invalid values
for data in [df, unseen]:

    data.loc[
        ~data["historical_customer_rating"].between(1, 5),
        "historical_customer_rating"
    ] = np.nan

    data.loc[data["actual_delivery_days"] <= 0,
             "actual_delivery_days"] = np.nan

    for col in ["original_price_inr",
                "discount_amount_inr",
                "paid_price_inr"]:
        data.loc[data[col] < 0, col] = np.nan

    data.loc[
        data["discount_amount_inr"] > data["original_price_inr"],
        "discount_amount_inr"
    ] = np.nan

    # Correct paid price
    valid = (
        data["original_price_inr"].notna() &
        data["discount_amount_inr"].notna()
    )

    data.loc[valid, "paid_price_inr"] = (
        data.loc[valid, "original_price_inr"] -
        data.loc[valid, "discount_amount_inr"]
    )

# Select columns
numeric_cols = [
    "original_price_inr",
    "discount_amount_inr",
    "paid_price_inr",
    "promised_delivery_days",
    "actual_delivery_days",
    "historical_customer_rating",
    "previous_orders",
    "previous_returns"
]

categorical_cols = [
    "product_category",
    "payment_method"
]

# Calculate median and mode
medians = df[numeric_cols].median()
modes = df[categorical_cols].mode().iloc[0]

# Fill missing values
for data in [df, unseen]:

    for col in numeric_cols:
        data[col] = data[col].fillna(medians[col])

    for col in categorical_cols:
        data[col] = data[col].fillna(modes[col])

# Encode target variable
df["return_status"] = df["return_status"].str.strip().map({
    "Not Returned": 0,
    "Returned": 1
})

# Separate features and target
X = df.drop(columns=["order_id", "return_status"])
y = df["return_status"]

X_unseen = unseen.drop(columns=["order_id"])

# One-Hot Encoding
X = pd.get_dummies(
    X, columns=categorical_cols, dtype=int
)

X_unseen = pd.get_dummies(
    X_unseen, columns=categorical_cols, dtype=int
)

# Match columns
X_unseen = X_unseen.reindex(
    columns=X.columns, fill_value=0
)

# Save processed datasets
processed = X.copy()
processed.insert(0, "order_id", train_ids)
processed["return_status"] = y

unseen_processed = X_unseen.copy()
unseen_processed.insert(0, "order_id", unseen_ids)

processed.to_csv(
    "ecommerce_returns_preprocessed.csv", index=False
)

unseen_processed.to_csv(
    "unseen_orders_preprocessed.csv", index=False
)

print("\nPreprocessing Completed Successfully!")
print("Training Shape:", processed.shape)
print("Unseen Shape:", unseen_processed.shape)

print("\nRemaining Missing Values:",
      processed.isnull().sum().sum())

print("\nTarget Distribution:")
print(y.value_counts())

print("\nFinal Dataset:")
print(processed.head())
