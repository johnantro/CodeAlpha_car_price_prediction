"""Data preprocessing, brand/goodwill enrichment, feature engineering, and Scikit-learn pipeline."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REFERENCE_YEAR = 2019  # Dataset spans 2003-2018; +1 puts 2018 vehicles at 1 year old

TARGET_COLUMN = "Selling_Price"

BRAND_GOODWILL_SCORES = {
    "Toyota": 9.1,
    "Honda": 8.5,
    "Royal Enfield": 8.4,
    "Maruti Suzuki": 8.2,
    "Hyundai": 7.9,
    "KTM": 7.8,
    "Yamaha": 7.7,
    "Suzuki": 7.5,
    "Bajaj": 7.2,
    "TVS": 7.1,
    "Hero": 7.0,
    "Mahindra": 7.0,
    "Hyosung": 6.6,
    "UM Motorcycles": 6.4,
    "Other": 7.0,
}

MARUTI_MODELS = {
    "800", "alto 800", "alto k10", "baleno", "ciaz", "dzire", "ertiga",
    "ignis", "omni", "ritz", "s cross", "swift", "sx4", "vitara brezza", "wagon r",
}
HYUNDAI_MODELS = {"creta", "elantra", "eon", "grand i10", "i10", "i20", "verna", "xcent"}
TOYOTA_MODELS = {
    "camry", "corolla", "corolla altis", "etios cross", "etios g",
    "etios gd", "etios liva", "fortuner", "innova", "land cruiser",
}
HONDA_CAR_MODELS = {"amaze", "brio", "city", "jazz"}
HONDA_BIKE_PREFIXES = ("honda ", "activa ")

NUMERIC_FEATURES = [
    "Year",
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age",
    "Kms_Per_Year",
    "Log_Present_Price",
    "Log_Driven_kms",
    "Brand_Goodwill",
    "Goodwill_x_Present_Price",
    "Depreciation_Proxy",
    "Depreciation_Pressure",
    "Is_Two_Wheeler",
]

CATEGORICAL_FEATURES = [
    "Brand",
    "Vehicle_Category",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
]


@dataclass
class CleaningReport:
    """Summary statistics from the data cleaning stage."""

    initial_rows: int
    duplicates_removed: int
    invalid_rows_removed: int
    final_rows: int
    missing_counts_before: dict[str, int]
    missing_counts_after_row_filter: dict[str, int]


def infer_brand_and_category(car_name: object) -> tuple[str, str]:
    """Infer standardized Brand and Vehicle_Category ('Car' or 'Two-Wheeler') from Car_Name."""
    if pd.isna(car_name):
        return "Other", "Car"
    name = " ".join(str(car_name).strip().lower().split())

    if name in MARUTI_MODELS:
        return "Maruti Suzuki", "Car"
    if name in HYUNDAI_MODELS:
        return "Hyundai", "Car"
    if name in TOYOTA_MODELS:
        return "Toyota", "Car"
    if name in HONDA_CAR_MODELS:
        return "Honda", "Car"
    if name.startswith(HONDA_BIKE_PREFIXES):
        return "Honda", "Two-Wheeler"
    if name.startswith("royal enfield"):
        return "Royal Enfield", "Two-Wheeler"
    if name.startswith("bajaj"):
        return "Bajaj", "Two-Wheeler"
    if name.startswith("hero"):
        return "Hero", "Two-Wheeler"
    if name.startswith("yamaha"):
        return "Yamaha", "Two-Wheeler"
    if name.startswith("tvs"):
        return "TVS", "Two-Wheeler"
    if name.startswith("ktm"):
        return "KTM", "Two-Wheeler"
    if name.startswith("suzuki"):
        return "Suzuki", "Two-Wheeler"
    if name.startswith("mahindra"):
        return "Mahindra", "Two-Wheeler"
    if name.startswith("hyosung"):
        return "Hyosung", "Two-Wheeler"
    if name.startswith("um "):
        return "UM Motorcycles", "Two-Wheeler"
    return "Other", "Car"


def _normalize_text(val: object, upper_tokens: set[str] | None = None) -> object:
    if pd.isna(val):
        return val
    text = " ".join(str(val).strip().split())
    if upper_tokens and text.lower() in upper_tokens:
        return text.upper()
    return text.title()


def clean_car_data(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean raw CarDekho dataset: standardize text, cast numeric types, remove duplicates and invalid rows."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    initial_rows = len(cleaned)
    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}

    if "Car_Name" in cleaned.columns:
        cleaned["Car_Name"] = cleaned["Car_Name"].map(
            lambda x: " ".join(str(x).strip().split()) if pd.notna(x) else x
        )
    for col in ["Fuel_Type", "Selling_type", "Transmission"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].map(lambda x: _normalize_text(x, {"cng"}))

    for num_col in ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]:
        if num_col in cleaned.columns:
            cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    # Drop exact duplicates
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    # Filter physically invalid rows while retaining valid cars and two-wheelers
    valid_mask = pd.Series(True, index=cleaned.index)
    if TARGET_COLUMN in cleaned.columns:
        valid_mask &= cleaned[TARGET_COLUMN].notna() & (cleaned[TARGET_COLUMN] > 0)
    if "Present_Price" in cleaned.columns:
        valid_mask &= cleaned["Present_Price"].notna() & (cleaned["Present_Price"] > 0)
    if "Year" in cleaned.columns:
        valid_mask &= cleaned["Year"].notna() & (cleaned["Year"] >= 1995) & (cleaned["Year"] <= 2026)
    if "Driven_kms" in cleaned.columns:
        valid_mask &= cleaned["Driven_kms"].notna() & (cleaned["Driven_kms"] >= 0) & (cleaned["Driven_kms"] <= 1000000)

    before_filter = len(cleaned)
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)
    invalid_rows_removed = before_filter - len(cleaned)

    cleaned["Year"] = cleaned["Year"].astype(int)
    if "Owner" in cleaned.columns:
        cleaned["Owner"] = cleaned["Owner"].fillna(0).astype(int)

    missing_after = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}
    report = CleaningReport(
        initial_rows=initial_rows,
        duplicates_removed=duplicates_removed,
        invalid_rows_removed=invalid_rows_removed,
        final_rows=len(cleaned),
        missing_counts_before=missing_before,
        missing_counts_after_row_filter=missing_after,
    )
    return cleaned, report


def engineer_features(df: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Create brand goodwill, age, usage intensity, and depreciation features."""
    feat = df.copy()

    brand_cat = feat["Car_Name"].map(infer_brand_and_category)
    feat["Brand"] = [pair[0] for pair in brand_cat]
    feat["Vehicle_Category"] = [pair[1] for pair in brand_cat]
    feat["Is_Two_Wheeler"] = (feat["Vehicle_Category"] == "Two-Wheeler").astype(int)

    feat["Brand_Goodwill"] = feat["Brand"].map(BRAND_GOODWILL_SCORES).fillna(7.0)
    feat["Car_Age"] = np.maximum(reference_year - feat["Year"], 1)
    feat["Kms_Per_Year"] = feat["Driven_kms"] / feat["Car_Age"]

    feat["Log_Present_Price"] = np.log1p(np.maximum(feat["Present_Price"], 0.0))
    feat["Log_Driven_kms"] = np.log1p(np.maximum(feat["Driven_kms"], 0.0))
    feat["Goodwill_x_Present_Price"] = (feat["Brand_Goodwill"] - 8.0) * feat["Log_Present_Price"]
    feat["Depreciation_Proxy"] = feat["Present_Price"] * (0.89 ** feat["Car_Age"])
    feat["Depreciation_Pressure"] = feat["Car_Age"] * feat["Log_Driven_kms"]

    return feat


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a leakage-free Scikit-learn ColumnTransformer for numeric and categorical features."""
    num_cols = numeric_features if numeric_features is not None else NUMERIC_FEATURES
    cat_cols = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )
