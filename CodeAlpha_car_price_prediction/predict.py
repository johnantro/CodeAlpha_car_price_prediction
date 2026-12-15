"""Inference script for predicting vehicle Selling_Price (INR Lakhs) using the trained model."""

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.modeling import FEATURE_COLUMNS
from src.preprocessing import clean_car_data, engineer_features


DEFAULT_SAMPLES = [
    {
        "Car_Name": "fortuner",
        "Year": 2017,
        "Present_Price": 36.23,
        "Driven_kms": 28000,
        "Fuel_Type": "Diesel",
        "Selling_type": "Dealer",
        "Transmission": "Automatic",
        "Owner": 0,
    },
    {
        "Car_Name": "city",
        "Year": 2016,
        "Present_Price": 11.80,
        "Driven_kms": 34000,
        "Fuel_Type": "Petrol",
        "Selling_type": "Dealer",
        "Transmission": "Manual",
        "Owner": 0,
    },
    {
        "Car_Name": "swift",
        "Year": 2014,
        "Present_Price": 6.87,
        "Driven_kms": 42450,
        "Fuel_Type": "Diesel",
        "Selling_type": "Dealer",
        "Transmission": "Manual",
        "Owner": 0,
    },
    {
        "Car_Name": "Royal Enfield Classic 350",
        "Year": 2016,
        "Present_Price": 1.47,
        "Driven_kms": 15000,
        "Fuel_Type": "Petrol",
        "Selling_type": "Individual",
        "Transmission": "Manual",
        "Owner": 0,
    },
]


def predict_cars(records: list[dict], model_path: str | Path | None = None) -> pd.DataFrame:
    """Predict Selling_Price (INR Lakhs) for one or more raw vehicle dictionaries."""
    root = Path(__file__).resolve().parent
    path = Path(model_path) if model_path is not None else root / "models" / "best_car_price_model.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python main.py` first to train and save the model."
        )

    pipeline = joblib.load(path)
    raw_df = pd.DataFrame(records)
    cleaned_df, _ = clean_car_data(raw_df)
    featured_df = engineer_features(cleaned_df)
    preds = np.maximum(pipeline.predict(featured_df[FEATURE_COLUMNS]), 0.01)

    result = featured_df[["Car_Name", "Brand", "Year", "Present_Price", "Driven_kms", "Brand_Goodwill"]].copy()
    result["Predicted_Selling_Price_Lakhs"] = np.round(preds, 2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Selling_Price (INR Lakhs) from vehicle attributes.")
    parser.add_argument("--car-name", type=str, help="Vehicle name (e.g., city, fortuner, swift)")
    parser.add_argument("--year", type=int, default=2016, help="Manufacturing year")
    parser.add_argument("--present-price", type=float, default=9.5, help="Present ex-showroom price (INR Lakhs)")
    parser.add_argument("--driven-kms", type=int, default=35000, help="Kilometers driven")
    parser.add_argument("--fuel-type", type=str, default="Petrol", help="Petrol, Diesel, or CNG")
    parser.add_argument("--selling-type", type=str, default="Dealer", help="Dealer or Individual")
    parser.add_argument("--transmission", type=str, default="Manual", help="Manual or Automatic")
    parser.add_argument("--owner", type=int, default=0, help="Number of previous owners (0, 1, 3)")
    args = parser.parse_args()

    if args.car_name:
        records = [{
            "Car_Name": args.car_name,
            "Year": args.year,
            "Present_Price": args.present_price,
            "Driven_kms": args.driven_kms,
            "Fuel_Type": args.fuel_type,
            "Selling_type": args.selling_type,
            "Transmission": args.transmission,
            "Owner": args.owner,
        }]
    else:
        records = DEFAULT_SAMPLES

    out = predict_cars(records)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
