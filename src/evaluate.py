"""Model evaluation and visualization helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

try:
    from .preprocess import TARGET_COLUMN
except ImportError:
    from preprocess import TARGET_COLUMN


LOGGER = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


# =============================================================================
# Calculate error, fit, and tolerance metrics for predicted expenses.
# =============================================================================
def regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray | list[float],
) -> dict[str, float]:
    """Calculate core regression metrics, accuracy percentage, and bounded tolerance scores."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(mse**0.5)
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    safe_y_true = np.where(np.abs(y_true_arr) == 0, 1.0, np.abs(y_true_arr))
    relative_errors = np.abs(y_true_arr - y_pred_arr) / safe_y_true
    mape = float(np.mean(relative_errors))
    accuracy_pct = float(max(0.0, (1.0 - mape) * 100))
    within_10_pct = float(np.mean(relative_errors <= 0.10) * 100)
    within_15_pct = float(np.mean(relative_errors <= 0.15) * 100)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "Accuracy_Pct": accuracy_pct,
        "Within_10Pct_Accuracy": within_10_pct,
        "Within_15Pct_Accuracy": within_15_pct,
    }


# =============================================================================
# Generate dataset-distribution plots used to inspect training data quality.
# =============================================================================
def save_eda_plots(data: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save exploratory data analysis plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_specs = [
        ("Income", "hist", "income_distribution.png"),
        ("Age", "hist", "age_distribution.png"),
        ("Occupation", "count", "occupation_frequency.png"),
        ("City_Tier", "count", "city_tier_frequency.png"),
        ("Dependents", "count", "dependents_distribution.png"),
        (TARGET_COLUMN, "hist", "target_distribution.png"),
    ]

    for column, plot_type, filename in plot_specs:
        if column not in data.columns:
            continue
        plt.figure(figsize=(9, 5))
        if plot_type == "hist":
            sns.histplot(data[column], kde=True, bins=35)
        else:
            sns.countplot(data=data, x=column, order=data[column].value_counts().index)
            plt.xticks(rotation=30, ha="right")
        plt.title(column.replace("_", " "))
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()

    numeric_data = data.select_dtypes(include=["number"])
    if not numeric_data.empty:
        plt.figure(figsize=(12, 9))
        sns.heatmap(numeric_data.corr(), cmap="coolwarm", center=0)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
        plt.close()

    boxplot_columns = [c for c in ["Income", "Age", "Dependents", TARGET_COLUMN] if c in data.columns]
    if boxplot_columns:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for axis, column in zip(axes.flatten(), boxplot_columns):
            sns.boxplot(y=data[column], ax=axis)
            axis.set_title(column.replace("_", " "))
        plt.tight_layout()
        plt.savefig(output_dir / "boxplots_numerical.png", dpi=150)
        plt.close()
    LOGGER.info("EDA plots saved to %s", output_dir)


# =============================================================================
# Visualize prediction accuracy and residual errors on held-out data.
# =============================================================================
def save_prediction_plots(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray | list[float],
    output_dir: Path,
) -> None:
    """Save prediction-vs-actual and residual plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_s = pd.Series(y_true).reset_index(drop=True)
    y_pred_s = pd.Series(y_pred).reset_index(drop=True)
    residuals = y_true_s - y_pred_s

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true_s, y=y_pred_s, alpha=0.65)
    lower = min(float(y_true_s.min()), float(y_pred_s.min()))
    upper = max(float(y_true_s.max()), float(y_pred_s.max()))
    plt.plot([lower, upper], [lower, upper], color="red", linestyle="--")
    plt.xlabel("Actual Monthly Expense")
    plt.ylabel("Predicted Monthly Expense")
    plt.title("Prediction vs Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "prediction_vs_actual.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_pred_s, y=residuals, alpha=0.65)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Monthly Expense")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(output_dir / "residual_plot.png", dpi=150)
    plt.close()


# =============================================================================
# Rank and plot the inputs that have the strongest model influence.
# =============================================================================
def save_feature_importance(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Save model feature importance, falling back to permutation importance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    estimator = None
    preprocessor = None

    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("model")
        preprocessor = model.named_steps.get("preprocessor")
    elif hasattr(model, "estimator_"):
        estimator = model.estimator_
        preprocessor = getattr(model, "preprocessor_", None)

    feature_names = (
        list(preprocessor.get_feature_names_out())
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out")
        else list(x_test.columns)
    )

    if estimator is not None and hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif estimator is not None and hasattr(estimator, "coef_"):
        importances = abs(estimator.coef_)
    else:
        result = permutation_importance(
            model,
            x_test,
            y_test,
            n_repeats=5,
            random_state=42,
            scoring="neg_root_mean_squared_error",
        )
        feature_names = list(x_test.columns)
        importances = result.importances_mean

    importance_data = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(20)
    )

    plt.figure(figsize=(10, 7))
    sns.barplot(data=importance_data, x="importance", y="feature")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


# =============================================================================
# Plot training and validation error as more training examples are added.
# =============================================================================
def save_learning_curve(model: Any, x: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    """Save a learning curve using RMSE as the score."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        x,
        y,
        cv=5,
        scoring="neg_root_mean_squared_error",
        train_sizes=[0.1, 0.325, 0.55, 0.775, 1.0],
        n_jobs=-1,
    )
    train_rmse = -train_scores.mean(axis=1)
    validation_rmse = -validation_scores.mean(axis=1)

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_rmse, marker="o", label="Training RMSE")
    plt.plot(train_sizes, validation_rmse, marker="o", label="Validation RMSE")
    plt.xlabel("Training Examples")
    plt.ylabel("RMSE")
    plt.title("Learning Curve (Diagnosing Bias vs Variance)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png", dpi=150)
    plt.close()
