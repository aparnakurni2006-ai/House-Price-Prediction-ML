"""Predict the estimated price of one house using the trained pipeline."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"

def main():
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run: python train.py")

    model = joblib.load(MODEL_PATH)
    sample_house = pd.DataFrame([{
        "location": "Hyderabad",
        "area_sqft": 1500,
        "bedrooms": 3,
        "bathrooms": 2,
        "property_age_years": 5,
        "parking_spaces": 1,
        "garden": 1,
        "lift": 1,
    }])
    estimated_price = model.predict(sample_house)[0]
    print(f"Estimated house price: ₹{estimated_price:,.0f}")
    print("Note: This is a model estimate, not a professional property valuation.")

if __name__ == "__main__":
    main()
