import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
df = pd.read_csv("ecommerce_returns_features.csv")
print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)
X = df.drop(columns=["order_id", "return_status"])
y = df["return_status"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
lr_model = LogisticRegression(max_iter=5000)
lr_model.fit(X_train_scaled, y_train)
lr_predictions = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_predictions)
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_predictions)
print("\n========== MODEL COMPARISON ==========")
print("Logistic Regression Accuracy:",
      round(lr_accuracy * 100, 2), "%")
print("Random Forest Accuracy:",
      round(rf_accuracy * 100, 2), "%")
if lr_accuracy >= rf_accuracy:
    best_model = lr_model
    best_scaler = scaler
    best_predictions = lr_predictions
    best_name = "Logistic Regression"
    best_accuracy = lr_accuracy
else:
    best_model = rf_model
    best_scaler = None
    best_predictions = rf_predictions
    best_name = "Random Forest"
    best_accuracy = rf_accuracy
print("\n========== SELECTED BEST MODEL ==========")
print("Best Model:", best_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, best_predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, best_predictions))
model_data = {
    "model": best_model,
    "scaler": best_scaler,
    "model_name": best_name,
    "features": list(X.columns)
}
joblib.dump(model_data, "best_return_model.pkl")
print("\nModel saved successfully!")
print("Saved File: best_return_model.pkl")
