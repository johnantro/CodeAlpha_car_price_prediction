"""Matplotlib & Seaborn visualizations for CarDekho EDA, model comparison, and diagnostics."""

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.modeling import TrainingArtifacts


plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "font.size": 10,
})


def generate_all_plots(
    df_features: pd.DataFrame,
    artifacts: TrainingArtifacts,
    plots_dir: str | Path,
) -> list[Path]:
    """Generate and save exploratory, comparison, diagnostic, and feature importance charts."""
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    saved_paths: list[Path] = []
    saved_paths.append(_plot_price_and_correlations(df_features, out_dir / "01_price_distribution_and_correlations.png"))
    saved_paths.append(_plot_key_feature_relationships(df_features, out_dir / "02_key_feature_relationships.png"))
    saved_paths.append(_plot_model_comparison(artifacts.comparison_df, out_dir / "03_model_comparison.png"))
    saved_paths.append(_plot_predictions_and_residuals(artifacts, out_dir / "04_actual_vs_predicted_and_residuals.png"))
    saved_paths.append(_plot_feature_importance(artifacts.feature_importance_df, artifacts.best_model_name, out_dir / "05_feature_importance.png"))
    return saved_paths


def _plot_price_and_correlations(df: pd.DataFrame, path: Path) -> Path:
    fig = plt.figure(figsize=(15.5, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    sns.histplot(df["Selling_Price"], bins=28, kde=True, color="#2563EB", ax=ax0)
    ax0.axvline(df["Selling_Price"].median(), color="#DC2626", linestyle="--", linewidth=1.6, label=f"Median: {df['Selling_Price'].median():.2f} L")
    ax0.axvline(df["Selling_Price"].mean(), color="#059669", linestyle=":", linewidth=1.6, label=f"Mean: {df['Selling_Price'].mean():.2f} L")
    ax0.set_title("Selling Price Distribution (INR Lakhs)", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Selling Price (Lakhs)")
    ax0.set_ylabel("Count")
    ax0.legend()

    ax1 = fig.add_subplot(gs[0, 1])
    corr_cols = [
        "Selling_Price",
        "Present_Price",
        "Depreciation_Proxy",
        "Brand_Goodwill",
        "Goodwill_x_Present_Price",
        "Car_Age",
        "Driven_kms",
        "Kms_Per_Year",
        "Owner",
        "Is_Two_Wheeler",
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.85},
        ax=ax1,
        annot_kws={"size": 8},
    )
    ax1.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    ax1.tick_params(axis="x", rotation=35, labelsize=8.5)
    ax1.tick_params(axis="y", rotation=0, labelsize=8.5)

    fig.suptitle("Exploratory Data Analysis: Selling Price & Feature Correlations", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_key_feature_relationships(df: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # 1. Brand Goodwill & Average Selling Price by Brand
    brand_summary = (
        df.groupby("Brand", as_index=False)
        .agg(avg_price=("Selling_Price", "mean"), avg_goodwill=("Brand_Goodwill", "mean"))
        .sort_values("avg_price", ascending=True)
    )
    norm_gw = (brand_summary["avg_goodwill"] - brand_summary["avg_goodwill"].min()) / (
        brand_summary["avg_goodwill"].max() - brand_summary["avg_goodwill"].min() + 1e-9
    )
    colors = plt.cm.viridis(norm_gw)
    axes[0, 0].barh(brand_summary["Brand"], brand_summary["avg_price"], color=colors)
    axes[0, 0].set_title("Average Selling Price by Brand (Color = Goodwill)", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_xlabel("Average Selling Price (INR Lakhs)")
    for idx, (_, row) in enumerate(brand_summary.iterrows()):
        axes[0, 0].text(
            row["avg_price"] + 0.18,
            idx,
            f"GW {row['avg_goodwill']:.1f}",
            va="center",
            fontsize=8,
            color="#334155",
        )
    axes[0, 0].set_xlim(0, brand_summary["avg_price"].max() * 1.22)

    # 2. Present Price vs Selling Price colored by Car Age
    sc = axes[0, 1].scatter(
        df["Present_Price"],
        df["Selling_Price"],
        c=df["Car_Age"],
        cmap="plasma_r",
        alpha=0.75,
        s=32,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=axes[0, 1])
    cbar.set_label("Vehicle Age (Years)")
    axes[0, 1].set_title("Present Price vs. Selling Price (Colored by Age)", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Present Ex-Showroom Price (INR Lakhs)")
    axes[0, 1].set_ylabel("Selling Price (INR Lakhs)")

    # 3. Driven Kms vs Selling Price by Fuel Type
    sns.scatterplot(
        data=df,
        x="Driven_kms",
        y="Selling_Price",
        hue="Fuel_Type",
        style="Transmission",
        alpha=0.75,
        s=40,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Odometer (Driven kms) vs. Selling Price by Fuel & Transmission", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xlabel("Driven Kilometers")
    axes[1, 0].set_ylabel("Selling Price (INR Lakhs)")
    axes[1, 0].legend(fontsize=8, ncol=2)

    # 4. Car Age vs Average Selling Price by Category
    age_curve = (
        df.groupby(["Car_Age", "Vehicle_Category"], as_index=False)["Selling_Price"]
        .mean()
    )
    sns.lineplot(
        data=age_curve,
        x="Car_Age",
        y="Selling_Price",
        hue="Vehicle_Category",
        marker="o",
        linewidth=2.2,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Depreciation Curve: Vehicle Age vs. Average Selling Price", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xlabel("Vehicle Age (Years)")
    axes[1, 1].set_ylabel("Average Selling Price (INR Lakhs)")
    axes[1, 1].legend(title="Category")

    fig.suptitle("Key Vehicle Pricing Relationships (car data.csv)", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_model_comparison(comparison_df: pd.DataFrame, path: Path) -> Path:
    df_plot = comparison_df.sort_values("R2", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))

    palette = ["#94A3B8" if i < len(df_plot) - 1 else "#2563EB" for i in range(len(df_plot))]

    axes[0].barh(df_plot["Model"], df_plot["R2"], color=palette)
    axes[0].set_title("Test R² Score (Higher is Better)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("R²")
    axes[0].set_xlim(max(0.0, df_plot["R2"].min() - 0.08), 1.03)
    for i, v in enumerate(df_plot["R2"]):
        axes[0].text(v + 0.006, i, f"{v:.4f}", va="center", fontsize=8.5)

    axes[1].barh(df_plot["Model"], df_plot["RMSE"], color=palette)
    axes[1].set_title("Test RMSE in Lakhs (Lower is Better)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("RMSE (INR Lakhs)")
    axes[1].set_xlim(0, df_plot["RMSE"].max() * 1.22)
    for i, v in enumerate(df_plot["RMSE"]):
        axes[1].text(v + df_plot["RMSE"].max() * 0.02, i, f"{v:.3f} L", va="center", fontsize=8.5)
    axes[1].set_yticklabels([])

    axes[2].barh(df_plot["Model"], df_plot["MAE"], color=palette)
    axes[2].set_title("Test MAE in Lakhs (Lower is Better)", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("MAE (INR Lakhs)")
    axes[2].set_xlim(0, df_plot["MAE"].max() * 1.22)
    for i, v in enumerate(df_plot["MAE"]):
        axes[2].text(v + df_plot["MAE"].max() * 0.02, i, f"{v:.3f} L", va="center", fontsize=8.5)
    axes[2].set_yticklabels([])

    fig.suptitle("Regression Model Benchmark Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_predictions_and_residuals(artifacts: TrainingArtifacts, path: Path) -> Path:
    y_true = np.asarray(artifacts.y_test)
    y_pred = np.asarray(artifacts.y_pred)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    axes[0].scatter(y_true, y_pred, alpha=0.75, s=34, color="#2563EB", edgecolors="none")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.6, label="Ideal Prediction (y = x)")
    axes[0].set_title("Actual vs. Predicted Price", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Actual Selling Price (INR Lakhs)")
    axes[0].set_ylabel("Predicted Selling Price (INR Lakhs)")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.75, s=34, color="#0D9488", edgecolors="none")
    axes[1].axhline(0, color="#DC2626", linestyle="--", linewidth=1.5)
    axes[1].set_title("Residuals vs. Predicted Price", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Predicted Selling Price (INR Lakhs)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    sns.histplot(residuals, bins=22, kde=True, color="#7C3AED", ax=axes[2])
    axes[2].axvline(0, color="#DC2626", linestyle="--", linewidth=1.5)
    axes[2].set_title("Residual Error Distribution", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Prediction Error (INR Lakhs)")
    axes[2].set_ylabel("Frequency")

    fig.suptitle(f"Diagnostic Evaluation: {artifacts.best_model_name}", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_feature_importance(importance_df: pd.DataFrame, model_name: str, path: Path) -> Path:
    top_df = importance_df.head(12).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    ax.barh(
        top_df["feature"],
        top_df["importance_mean"],
        xerr=top_df["importance_std"],
        color="#2563EB",
        ecolor="#64748B",
        capsize=3,
        alpha=0.9,
    )
    ax.set_title(f"Top 12 Feature Importances (Permutation R² Drop) — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Decrease in R² When Feature is Permuted")
    ax.set_ylabel("Feature")

    max_val = (top_df["importance_mean"] + top_df["importance_std"]).max()
    ax.set_xlim(0, max_val * 1.22)
    for i, (_, row) in enumerate(top_df.iterrows()):
        offset = max(0.0, row["importance_mean"] + row["importance_std"]) + max_val * 0.018
        ax.text(offset, i, f"{row['importance_mean']:.4f}", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
