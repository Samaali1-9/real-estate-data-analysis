
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

print("\n===== MODEL EVALUATION TEST =====\n")

# Load test datasets
X_test = pd.read_csv(BASE_DIR / "X_test.csv")
y_test = pd.read_csv(BASE_DIR / "y_test.csv")

# Load trusted model
model = joblib.load(BASE_DIR / "price_model.joblib")

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

assert len(X_test) == len(y_test), "Row count mismatch"

features = list(model.feature_names_in_)

assert all(col in X_test.columns for col in features), \
    "Missing model features"

assert "price_egp" in y_test.columns, \
    "Target column not found"

X_test = X_test[features]
y_test = y_test["price_egp"].to_numpy()

# Generate predictions
y_pred = model.predict(X_test)

assert np.isfinite(y_pred).all(), "Invalid predictions"
assert (y_pred > 0).all(), "Non-positive predictions"
assert np.isfinite(y_test).all(), "Invalid target values"

# Evaluation metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n===== MODEL PERFORMANCE =====\n")

print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:,.2f} EGP")
print(f"RMSE: {rmse:,.2f} EGP")

# Compare actual and predicted prices
results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred,
    "Absolute Error": np.abs(y_test - y_pred)
})

print("\n===== SAMPLE PREDICTIONS =====\n")
print(results.head(10).to_string(index=False))

results.to_csv(
    BASE_DIR / "testing" / "evaluation_results.csv",
    index=False
)

print("\n===== EVALUATION COMPLETED =====")

import hashlib
import json

print("\n===== FINAL INTEGRATION TEST =====")

# Load metadata
with open(BASE_DIR / "model_metadata.json",
          encoding="utf-8") as f:
    metadata = json.load(f)

# Verify dataset version
data = (BASE_DIR / "clean_no_outliers.csv").read_bytes()

# Normalize line endings
data = data.replace(b"\r\n", b"\n")

actual_hash = hashlib.sha256(data).hexdigest()

expected_hash = metadata["source_sha256"]

print("Expected SHA256:", expected_hash)
print("Actual SHA256:  ", actual_hash)

assert actual_hash == expected_hash, "Dataset version mismatch"

print("[PASS] Dataset version matches metadata")

# Reload original test files
X = pd.read_csv(BASE_DIR / "X_test.csv")
y = pd.read_csv(BASE_DIR / "y_test.csv")

assert X["row_id"].is_unique
assert y["row_id"].is_unique

print("[PASS] Unique test row IDs")

assert X["row_id"].equals(y["row_id"])

print("[PASS] Test rows are correctly aligned")

assert len(X) == metadata["test_rows"]

print("[PASS] Correct test dataset size")

assert list(model.feature_names_in_) == metadata["raw_inputs"]

print("[PASS] Model inputs match metadata")

assert metadata["provisional"] is False

print("[PASS] Model is marked as non-provisional")

print("\n===== FINAL INTEGRATION TEST COMPLETED =====")