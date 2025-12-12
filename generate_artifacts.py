import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

print("Generating mock data and model...")

# 1. Create dummy CSV for brands
brands = ["Samsung", "LG", "Whirlpool", "Haier", "Godrej", "Bosch", "Panasonic"]
data = {
    "Brand": np.random.choice(brands, 100),
    "Original Price": np.random.randint(15000, 80000, 100),
    "Discount Price": np.random.randint(1000, 20000, 100),
    "Rating": np.random.uniform(3.0, 5.0, 100).round(1),
    "Review Count": np.random.randint(10, 1000, 100)
}
df = pd.DataFrame(data)
# Save as refrigerators_detailed.csv as expected by app.py
df.to_csv("refrigerators_detailed.csv", index=False)
print("Created refrigerators_detailed.csv")

# 2. Train a dummy model
# features used in app.py: original_price, review, discount_price, brand_encoded
# construct training data
X = pd.DataFrame()
X["original_price"] = df["Original Price"]
X["review"] = df["Rating"]
X["discount_price"] = df["Discount Price"]
X["brand_encoded"] = np.random.randint(0, len(brands), 100) # simpler than real encoding for mock

# Target: 0 (Budget), 1 (Mid-Range), 2 (Premium)
# Simple logic for "perfect" meaningful prediction
conditions = [
    (X["original_price"] < 20000),
    (X["original_price"] >= 20000) & (X["original_price"] < 40000),
    (X["original_price"] >= 40000)
]
choices = [0, 1, 2]
y = np.select(conditions, choices)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_scaled, y)

# 3. Save bundle
bundle = {
    "model": model,
    "scaler": scaler,
    "features": ["original_price", "review", "discount_price", "brand_encoded"]
}

joblib.dump(bundle, "best_model_tuned.pkl")
print("Created best_model_tuned.pkl")
