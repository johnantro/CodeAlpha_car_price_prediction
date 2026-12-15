"""Unit and integration tests for the CarDekho Car Price Prediction ML pipeline."""

from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src.data_collection import load_car_dataset
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_car_data,
    engineer_features,
    infer_brand_and_category,
)
from predict import DEFAULT_SAMPLES, predict_cars


class TestCarPricePipeline(unittest.TestCase):
    def test_load_car_dataset_columns(self) -> None:
        df = load_car_dataset()
        expected = {
            "Car_Name",
            "Year",
            "Selling_Price",
            "Present_Price",
            "Driven_kms",
            "Fuel_Type",
            "Selling_type",
            "Transmission",
            "Owner",
        }
        self.assertTrue(expected.issubset(set(df.columns)))
        self.assertEqual(len(df), 301)

    def test_clean_car_data_removes_duplicates(self) -> None:
        raw = load_car_dataset()
        cleaned, report = clean_car_data(raw)
        self.assertEqual(report.duplicates_removed, 2)
        self.assertEqual(report.final_rows, 299)
        self.assertEqual(cleaned.duplicated().sum(), 0)

    def test_brand_inference_and_feature_engineering(self) -> None:
        self.assertEqual(infer_brand_and_category("fortuner"), ("Toyota", "Car"))
        self.assertEqual(infer_brand_and_category("city"), ("Honda", "Car"))
        self.assertEqual(infer_brand_and_category("Honda Activa 4G"), ("Honda", "Two-Wheeler"))
        self.assertEqual(infer_brand_and_category("Royal Enfield Classic 350"), ("Royal Enfield", "Two-Wheeler"))

        raw = load_car_dataset().head(10)
        cleaned, _ = clean_car_data(raw)
        feat = engineer_features(cleaned)
        for col in ["Brand", "Vehicle_Category", "Brand_Goodwill", "Car_Age", "Kms_Per_Year", "Depreciation_Proxy"]:
            self.assertIn(col, feat.columns)

        pre = build_preprocessor()
        X_transformed = pre.fit_transform(feat[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        self.assertFalse(np.isnan(X_transformed).any())

    def test_saved_model_inference_sanity(self) -> None:
        model_path = Path(__file__).resolve().parent.parent / "models" / "best_car_price_model.joblib"
        if not model_path.exists():
            self.skipTest("Trained model artifact not present; run `python main.py` first.")

        preds = predict_cars(DEFAULT_SAMPLES, model_path=model_path)
        self.assertEqual(len(preds), len(DEFAULT_SAMPLES))
        self.assertTrue((preds["Predicted_Selling_Price_Lakhs"] > 0).all())
        fortuner_price = float(preds.loc[preds["Car_Name"] == "fortuner", "Predicted_Selling_Price_Lakhs"].iloc[0])
        swift_price = float(preds.loc[preds["Car_Name"] == "swift", "Predicted_Selling_Price_Lakhs"].iloc[0])
        bike_price = float(preds.loc[preds["Car_Name"] == "Royal Enfield Classic 350", "Predicted_Selling_Price_Lakhs"].iloc[0])
        self.assertGreater(fortuner_price, swift_price)
        self.assertGreater(swift_price, bike_price)


if __name__ == "__main__":
    unittest.main()
