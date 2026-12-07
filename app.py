
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Create FastAPI application
app = FastAPI(
    title="E-Commerce Product Return Prediction API",
    description="Predict whether an e-commerce order will be returned",
    version="1.0"
)

# Load saved model
model_data = joblib.load("best_return_model.pkl")

model = model_data["model"]
scaler = model_data["scaler"]
model_name = model_data["model_name"]
features = model_data["features"]


# Input data format
class OrderData(BaseModel):
    original_price_inr: float
    discount_amount_inr: float
    paid_price_inr: float
    promised_delivery_days: float
    actual_delivery_days: float
    historical_customer_rating: float
    previous_orders: float
    previous_returns: float

    product_category: str
    payment_method: str


# Feature engineering for new order
def prepare_input(data):

    df = pd.DataFrame([data])

    # One-hot encode categorical columns
    df = pd.get_dummies(
        df,
        columns=["product_category", "payment_method"]
    )

    # Create required features
    df["discount_percentage"] = (
        df["discount_amount_inr"] /
        df["original_price_inr"].replace(0, float("nan"))
    ) * 100

    df["delivery_delay"] = (
        df["actual_delivery_days"] -
        df["promised_delivery_days"]
    )

    df["customer_return_frequency"] = (
        df["previous_returns"] /
        df["previous_orders"].replace(0, float("nan"))
    )

    # Replace missing and infinite values
    df = df.fillna(0).replace(
        [float("inf"), float("-inf")], 0
    )

    # Align columns with training features
    df = df.reindex(columns=features, fill_value=0)

    return df


# Health check API
@app.get("/health")
def health_check():

    return {
        "status": "API is running",
        "model": model_name
    }


# Prediction API
@app.post("/predict")
def predict_return(order: OrderData):

    try:
        data = order.model_dump()

        input_data = prepare_input(data)

        if scaler is not None:
            input_data = scaler.transform(input_data)

        prediction = model.predict(input_data)[0]

        if prediction == 1:
            result = "Returned"
        else:
            result = "Not Returned"

        return {
            "prediction": result,
            "model_used": model_name
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
