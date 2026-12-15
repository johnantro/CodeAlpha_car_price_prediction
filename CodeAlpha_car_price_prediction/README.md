# Car Price Prediction with Machine Learning

An end-to-end machine learning regression workflow built on the **CarDekho vehicle dataset** ([car data.csv](car%20data.csv)) using **Pandas**, **Scikit-learn**, **Matplotlib**, and **Seaborn**.

---

## Project Structure

```text
CodeAlpha_car_price_prediction/
├── car data.csv                            # Provided dataset (301 raw rows -> 299 deduplicated)
├── app.py                                  # Interactive Streamlit dashboard
├── models/
│   └── best_car_price_model.joblib         # Saved best Scikit-learn pipeline
├── outputs/
│   ├── metrics.json                        # Best model summary & hyperparameters
│   ├── model_comparison.csv                # Full benchmark across 9 regression models
│   ├── feature_importance.csv              # Permutation importance scores
│   └── plots/                              # Matplotlib/Seaborn visual diagnostics
│       ├── 01_price_distribution_and_correlations.png
│       ├── 02_key_feature_relationships.png
│       ├── 03_model_comparison.png
│       ├── 04_actual_vs_predicted_and_residuals.png
│       └── 05_feature_importance.png
├── src/
│   ├── __init__.py
│   ├── data_collection.py                  # Loads car data.csv
│   ├── preprocessing.py                    # Cleaning, brand/goodwill enrichment & ColumnTransformer
│   ├── modeling.py                         # 9-model training, 5-fold CV, GridSearchCV & evaluation
│   └── visualization.py                    # EDA, comparison, residual & feature-importance plots
├── tests/
│   └── test_pipeline.py                    # Unit & integration tests
├── main.py                                 # End-to-end training & evaluation entrypoint
├── predict.py                              # CLI inference script for sample or custom vehicles
├── requirements.txt
└── README.md
```

---

## 1. Dataset Overview (`car data.csv`)

The dataset contains **301** records (`299` after deduplication) across cars and two-wheelers, with target `Selling_Price` in **INR Lakhs**:

| Column | Type | Description |
|---|---|---|
| `Car_Name` | Categorical (98 unique) | Model name (e.g., `fortuner`, `city`, `swift`, `ciaz`, `Royal Enfield Classic 350`) |
| `Year` | Numeric (2003–2018) | Manufacturing year |
| `Present_Price` | Numeric (INR Lakhs) | Current ex-showroom / new vehicle price (`0.32`–`92.60` L) |
| `Driven_kms` | Numeric | Cumulative odometer reading in kilometers |
| `Fuel_Type` | Categorical | `Petrol` (239), `Diesel` (60), `CNG` (2) |
| `Selling_type` | Categorical | `Dealer` (195), `Individual` (106) |
| `Transmission` | Categorical | `Manual` (261), `Automatic` (40) |
| `Owner` | Numeric | Number of previous owners (`0`, `1`, `3`) |
| `Selling_Price` | Target (INR Lakhs) | Resale price (`0.10`–`35.00` L) |

---

## 2. Data Preprocessing & Feature Engineering

Implemented in `src/preprocessing.py`:

- **Data Cleaning (`clean_car_data`)**:
  - Strips/standardizes whitespace and casing on text columns (`Car_Name`, `Fuel_Type`, `Selling_type`, `Transmission`).
  - Removes `2` exact duplicate rows (`301` → `299` rows).
  - Validates numeric ranges (`Selling_Price > 0`, `Present_Price > 0`, valid `Year` and `Driven_kms`).
- **Domain Feature Engineering (`engineer_features`)**:
  - `Brand` & `Vehicle_Category`: Extracted from `Car_Name` (`Toyota`, `Honda`, `Maruti Suzuki`, `Hyundai`, `Royal Enfield`, `Bajaj`, `Hero`, `Yamaha`, `TVS`, `KTM`, etc.; `Car` vs `Two-Wheeler`).
  - `Brand_Goodwill`: Brand reputation & resale desirability index (`6.4`–`9.1`).
  - `Car_Age`: `2019 - Year` (clipped at `>= 1`).
  - `Kms_Per_Year`: `Driven_kms / Car_Age` (annual usage intensity).
  - `Log_Present_Price` & `Log_Driven_kms`: Log-transformed scale features (`np.log1p`).
  - `Depreciation_Proxy`: `Present_Price * (0.89 ** Car_Age)` (exponential depreciation baseline).
  - `Goodwill_x_Present_Price`: `(Brand_Goodwill - 8.0) * Log_Present_Price` (centered brand-tier interaction).
  - `Depreciation_Pressure`: `Car_Age * Log_Driven_kms`.
- **Scikit-learn `ColumnTransformer`**:
  - Numeric pipeline: `SimpleImputer(strategy="median")` → `StandardScaler()`
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`

---

## 3. Model Training & Evaluation

Nine regression pipelines were evaluated using a stratified 80/20 train/test split (`239` train / `60` test) and 5-fold cross-validation (`src/modeling.py`):

| Model | 5-Fold CV R² (Mean ± Std) | Test R² | Test RMSE (Lakhs) | Test MAE (Lakhs) | Test MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **Linear Regression** | **0.9378 ± 0.0610** | **0.9882** | **0.6343** | **0.4685** | **28.78%** |
| Ridge Regression | 0.9619 ± 0.0056 | 0.9836 | 0.7465 | 0.5204 | 21.72% |
| Lasso Regression | 0.9684 ± 0.0058 | 0.9809 | 0.8061 | 0.5335 | 21.40% |
| Decision Tree | 0.9069 ± 0.0614 | 0.9610 | 1.1515 | 0.6355 | 16.60% |
| Gradient Boosting | 0.9405 ± 0.0518 | 0.9577 | 1.1989 | 0.5259 | 13.94% |
| Gradient Boosting (Tuned) | 0.9475 ± 0.0487 | 0.9568 | 1.2113 | 0.5146 | 14.04% |
| Random Forest | 0.9286 ± 0.0657 | 0.9560 | 1.2235 | 0.6007 | 13.40% |
| Extra Trees | 0.9373 ± 0.0637 | 0.9527 | 1.2681 | 0.5775 | 14.01% |
| HistGradientBoosting (Log-Target) | 0.9228 ± 0.0770 | 0.9456 | 1.3596 | 0.5275 | 13.04% |

**Key Takeaway**: Engineering `Depreciation_Proxy` (`Present_Price * 0.89 ** Car_Age`) and `Goodwill_x_Present_Price` linearizes the underlying exponential depreciation curve, enabling **Linear Regression** to achieve **R² = 0.9882** (`RMSE = 0.6343` Lakhs, `MAE = 0.4685` Lakhs) while **Lasso** (`CV R² = 0.9684 ± 0.0058`) and **Ridge** (`CV R² = 0.9619 ± 0.0056`) provide tight cross-validation stability and tree ensembles excel on low-price percentage accuracy (`MAPE = 13.04%–14.04%`).

Top permutation importance drivers on the test set:
1. `Depreciation_Proxy` (ΔR² = 2.6245)
2. `Goodwill_x_Present_Price` (ΔR² = 0.1225)
3. `Log_Present_Price` (ΔR² = 0.0312)
4. `Is_Two_Wheeler` (ΔR² = 0.0266)
5. `Brand_Goodwill` (ΔR² = 0.0210)

---

## 4. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete ML workflow on car data.csv
python main.py

# Run sample predictions
python predict.py

# Predict a custom vehicle
python predict.py --car-name city --year 2016 --present-price 11.8 --driven-kms 34000 --fuel-type Petrol --selling-type Dealer --transmission Manual --owner 0

# Run automated tests
python -m unittest discover -s tests -v

# Launch the interactive Streamlit app
streamlit run app.py
```

---

## 5. Real-World Applications of ML in Price Prediction

1. **Online Used-Vehicle Marketplaces (CarDekho, Cars24, Carvana, Kelley Blue Book)**: Instant fair-market valuation ranges and automated cash-offer quotes using vehicle model, ex-showroom price, odometer usage, and ownership count.
2. **Dealership Dynamic Pricing & Trade-In Desks**: Calibrating buy-in offers and retail sticker prices across Petrol, Diesel, CNG, Manual, and Automatic trims.
3. **Auto Financing & Lease Residual Value Modeling**: Predicting future depreciation curves at loan/lease origination to manage collateral risk.
4. **Motor Insurance Valuation**: Computing Insured Declared Value (IDV) / Actual Cash Value (ACV) using age-adjusted depreciation models.
5. **Fleet & Rental Lifecycle Management**: Identifying optimal de-fleeting windows before steep maintenance and resale value drops.
