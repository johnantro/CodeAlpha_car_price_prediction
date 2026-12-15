"""End-to-end Car Price Prediction workflow on `car data.csv`."""

import argparse
from pathlib import Path

from src.data_collection import load_car_dataset
from src.modeling import train_and_evaluate
from src.preprocessing import clean_car_data, engineer_features
from src.visualization import generate_all_plots


def run_pipeline(dataset_path: str | Path | None = None) -> None:
    root = Path(__file__).resolve().parent
    data_path = Path(dataset_path) if dataset_path is not None else root / "car data.csv"
    model_path = root / "models" / "best_car_price_model.joblib"
    outputs_dir = root / "outputs"
    plots_dir = outputs_dir / "plots"

    # 1. Load Dataset
    raw_df = load_car_dataset(data_path)
    print(f"[1/5] Loaded dataset: {data_path} ({raw_df.shape[0]} rows, {raw_df.shape[1]} columns)")

    # 2. Data Cleaning & Preprocessing
    cleaned_df, report = clean_car_data(raw_df)
    print(
        f"[2/5] Cleaned data: {report.initial_rows} -> {report.final_rows} rows "
        f"(removed {report.duplicates_removed} duplicates, {report.invalid_rows_removed} invalid rows)"
    )

    # 3. Feature Engineering
    featured_df = engineer_features(cleaned_df)
    print(f"[3/5] Engineered domain features (Brand, Brand_Goodwill, Car_Age, Kms_Per_Year, Depreciation_Proxy) -> {featured_df.shape[1]} columns")

    # 4. Model Training, Cross-Validation, Tuning & Evaluation
    print("[4/5] Training & evaluating regression models...")
    artifacts = train_and_evaluate(
        featured_df,
        model_output_path=model_path,
        metrics_output_dir=outputs_dir,
    )
    print("\n--- Model Comparison (sorted by RMSE, price in INR Lakhs) ---")
    print(artifacts.comparison_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}" if abs(x) < 20 else f"{x:,.2f}"))
    print(f"\nBest Model: {artifacts.best_model_name}")
    print(f"Tuned Gradient Boosting Hyperparameters: {artifacts.best_params}")
    print(f"Saved model artifact to: {model_path}")

    print("\n--- Top 8 Feature Importances (Permutation R² Drop) ---")
    print(artifacts.feature_importance_df.head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 5. Visualization
    saved_plots = generate_all_plots(featured_df, artifacts, plots_dir=plots_dir)
    print(f"\n[5/5] Saved {len(saved_plots)} Matplotlib/Seaborn charts to {plots_dir}:")
    for p in saved_plots:
        print(f"  - {p.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Car Price Prediction ML pipeline on car data.csv.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to car CSV dataset (defaults to ./car data.csv).",
    )
    args = parser.parse_args()
    run_pipeline(dataset_path=args.data)


if __name__ == "__main__":
    main()
