"""Model training, cross-validation, hyperparameter tuning, and evaluation."""

from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)


FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class TrainingArtifacts:
    """Container holding trained artifacts, metrics, predictions, and feature importances."""

    best_model_name: str
    best_pipeline: Pipeline | TransformedTargetRegressor
    comparison_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    best_params: dict[str, object]


def _regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred_clipped = np.maximum(y_pred, 0.01)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred_clipped)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred_clipped)),
        "R2": float(r2_score(y_true, y_pred_clipped)),
        "MAPE_pct": float(mean_absolute_percentage_error(y_true, y_pred_clipped) * 100.0),
    }


def _build_candidate_models(random_state: int = 42) -> dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=2.0),
        "Lasso Regression": Lasso(alpha=0.05, max_iter=50000, tol=1e-4),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=3,
            random_state=random_state,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.06,
            max_depth=3,
            random_state=random_state,
        ),
        "HistGradientBoosting (Log-Target)": TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            max_iter=250,
                            learning_rate=0.05,
                            max_depth=4,
                            min_samples_leaf=5,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def train_and_evaluate(
    df_features: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    model_output_path: str | Path | None = None,
    metrics_output_dir: str | Path | None = None,
) -> TrainingArtifacts:
    """Train multiple regression models, tune Gradient Boosting, and evaluate on hold-out test set."""
    X = df_features[FEATURE_COLUMNS].copy()
    y = df_features[TARGET_COLUMN].copy()

    stratify_col = df_features["Vehicle_Category"] if "Vehicle_Category" in df_features.columns else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_col
    )

    results = []
    fitted_models: dict[str, object] = {}

    for name, estimator in _build_candidate_models(random_state=random_state).items():
        if isinstance(estimator, TransformedTargetRegressor):
            pipe = estimator
        else:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("regressor", estimator),
                ]
            )

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = _regression_metrics(y_test, y_pred)

        results.append({
            "Model": name,
            "CV_R2_Mean": float(cv_scores.mean()),
            "CV_R2_Std": float(cv_scores.std()),
            **metrics,
        })
        fitted_models[name] = pipe

    # Hyperparameter tuning for Gradient Boosting
    gb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", GradientBoostingRegressor(random_state=random_state)),
        ]
    )

    param_grid = {
        "regressor__n_estimators": [150, 250, 350],
        "regressor__learning_rate": [0.04, 0.07, 0.1],
        "regressor__max_depth": [2, 3, 4],
        "regressor__subsample": [0.85, 1.0],
    }

    grid = GridSearchCV(
        estimator=gb_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    tuned_model = grid.best_estimator_
    tuned_pred = tuned_model.predict(X_test)
    tuned_metrics = _regression_metrics(y_test, tuned_pred)

    tuned_name = "Gradient Boosting (Tuned)"
    results.append({
        "Model": tuned_name,
        "CV_R2_Mean": float(grid.best_score_),
        "CV_R2_Std": float(grid.cv_results_["std_test_score"][grid.best_index_]),
        **tuned_metrics,
    })
    fitted_models[tuned_name] = tuned_model

    comparison_df = (
        pd.DataFrame(results)
        .sort_values(by=["RMSE", "R2"], ascending=[True, False])
        .reset_index(drop=True)
    )

    best_model_name = str(comparison_df.loc[0, "Model"])
    best_pipeline = fitted_models[best_model_name]
    best_pred = np.maximum(best_pipeline.predict(X_test), 0.01)

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )
    feature_importance_df = (
        pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values(by="importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    cleaned_best_params = {
        k.replace("regressor__", ""): v for k, v in grid.best_params_.items()
    }

    if model_output_path is not None:
        model_path = Path(model_output_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, model_path)

    if metrics_output_dir is not None:
        out_dir = Path(metrics_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
        feature_importance_df.to_csv(out_dir / "feature_importance.csv", index=False)

        best_row = comparison_df.iloc[0].to_dict()
        summary_payload = {
            "best_model": best_model_name,
            "best_tuned_gb_params": cleaned_best_params,
            "best_test_metrics": {
                "MAE_lakhs": round(float(best_row["MAE"]), 4),
                "RMSE_lakhs": round(float(best_row["RMSE"]), 4),
                "R2": round(float(best_row["R2"]), 4),
                "MAPE_pct": round(float(best_row["MAPE_pct"]), 2),
                "CV_R2_Mean": round(float(best_row["CV_R2_Mean"]), 4),
            },
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return TrainingArtifacts(
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        comparison_df=comparison_df,
        feature_importance_df=feature_importance_df,
        X_test=X_test,
        y_test=y_test,
        y_pred=best_pred,
        best_params=cleaned_best_params,
    )
