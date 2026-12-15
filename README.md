# Vehicle & Car Price Prediction Studio

A multi-layered interactive machine learning web application built with **Python**, **Streamlit**, **Scikit-learn**, **Matplotlib**, and **Plotly** for **CodeAlpha Data Science Internship — Task 3 (Car Price Prediction with Machine Learning)**. This application provides an end-to-end regression workflow—covering data cleaning, feature engineering, multi-model training, evaluation, and model-specific live resale price prediction.

---

## Project Overview & Key Objectives

This project fulfills the core requirements of **CodeAlpha Task 3**:
- Process real-world vehicle datasets containing car/bike models, manufacturing year, present ex-showroom price, kilometers driven, fuel type, seller type, transmission, and ownership count.
- Engineer domain-specific features (`Car_Age`, `Kms_Per_Year`, `Model_Goodwill_Index`, and `Price_Gap_Lakhs`) to improve predictive accuracy.
- Train and benchmark multiple regression algorithms (**Random Forest Regressor**, **Gradient Boosting Regressor**, and **Linear Regression**) using **Scikit-learn** pipelines.
- Evaluate regression performance using $R^2$ Score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE) alongside **Plotly** and **Matplotlib** diagnostic charts.
- Demonstrate real-world applications of machine learning in used-vehicle valuation, auto insurance, and dealership inventory pricing.

---

## Layered Application Architecture

1. **Sidebar — Dataset Loader & Regression Controls**
   - Includes a built-in 300-record multi-vehicle dataset (`Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`) with automatic TSV/CSV parsing and malformed-row recovery.
   - Supports uploading custom `.csv` or `.tsv` datasets, adjusting train/test split ratios, and switching between trained regression models in real time.

2. **Layer 1 — Interactive Model Price Predictor**
   - Select any specific vehicle model (`Car_Name`) from the dataset; typical specifications (`Year`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`) auto-populate and can be customized before prediction.
   - Displays instant predicted selling price (in Lakhs), estimated fair market range, model $R^2$ score, and annual odometer usage (`km/yr`).

3. **Layer 2 — Regression Model Evaluation**
   - Benchmark table comparing $R^2$ Score, MAE, and RMSE across Random Forest, Gradient Boosting, and Linear Regression.
   - Interactive Actual vs. Predicted scatter plot (Plotly) and prediction residual histogram (Matplotlib).

4. **Layer 3 — Data Preprocessing & Feature Engineering**
   - Preview engineered dataset columns and inspect the Scikit-learn `ColumnTransformer` preprocessing pipeline (`SimpleImputer`, `StandardScaler`, and `OneHotEncoder`).
   - Top 12 influential features importance chart for tree-based models.

5. **Layer 4 — Exploratory Data Analysis & Real-World Insights**
   - Scatter analysis of Present Price vs. Selling Price segmented by fuel type, plus a Top 10 highest average selling price models bar chart.
   - Industry overview highlighting real-world applications across used-vehicle marketplaces, insurance/financing, and dealership pricing.

---

## Tech Stack

- **Language:** Python 3
- **Web UI Framework:** Streamlit
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `RandomForestRegressor`, `GradientBoostingRegressor`, `LinearRegression`)
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Plotly

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/CodeAlpha_Car_Price_Prediction.git
cd CodeAlpha_Car_Price_Prediction

# 2. Install dependencies
pip install streamlit pandas numpy scikit-learn matplotlib plotly

# 3. Run the application
streamlit run app.py
