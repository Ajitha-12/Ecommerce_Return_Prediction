
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "API is running"

def test_prediction():
    data = {
        "original_price_inr": 10000,
        "discount_amount_inr": 2000,
        "paid_price_inr": 8000,
        "promised_delivery_days": 5,
        "actual_delivery_days": 7,
        "historical_customer_rating": 4,
        "previous_orders": 10,
        "previous_returns": 2,
        "product_category": "Electronics",
        "payment_method": "UPI"
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert response.json()["prediction"] in [
        "Returned",
        "Not Returned"
    ]
