"""Plot factories, kept separate from core model and data processing."""
from __future__ import annotations
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .contracts import AppConfig, RegressionResult, OptimizationResult, PSOHourResult

class PlotFactory:
    @staticmethod
    def actual_vs_predicted(result: RegressionResult) -> plt.Figure:
        n_targets = len(result.target_names)
        cols = min(2, n_targets)
        rows = math.ceil(n_targets / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), squeeze=False)
        axes_flat = axes.ravel()

        for i, target in enumerate(result.target_names):
            ax = axes_flat[i]
            actual = result.y_test[:, i]
            predicted = result.y_pred[:, i]
            ax.scatter(actual, predicted, alpha=0.70)
            min_val = float(np.nanmin([actual.min(), predicted.min()]))
            max_val = float(np.nanmax([actual.max(), predicted.max()]))
            ax.plot([min_val, max_val], [min_val, max_val], linestyle="--")
            metric_row = result.per_target_metrics[result.per_target_metrics["Target"] == target]
            r2 = float(metric_row["R2"].iloc[0]) if not metric_row.empty else float("nan")
            ax.set_title(f"{target} | R²={r2:.3f}")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.grid(alpha=0.25)

        for i in range(n_targets, len(axes_flat)):
            axes_flat[i].axis("off")
        fig.suptitle("Hold-out Evaluation: Actual vs Predicted", fontsize=14)
        fig.tight_layout()
        return fig

    @staticmethod
    def feature_importance(result: RegressionResult) -> plt.Figure:
        data = result.feature_importance.head(20).sort_values("Importance", ascending=True)
        fig, ax = plt.subplots(figsize=(9, max(4.5, len(data) * 0.38)))
        if data.empty:
            ax.text(0.5, 0.5, "Feature importance unavailable", ha="center", va="center")
            ax.axis("off")
        else:
            ax.barh(data["Feature"], data["Importance"])
            ax.set_xlabel("Importance")
            ax.set_title("XGBoost Feature Importance")
            ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        return fig

    @staticmethod
    def pso_summary(result: OptimizationResult, config: AppConfig) -> plt.Figure:
        hours = [x.hour for x in result.hours]
        mean_down = [float(np.mean(x.downstream_pressures)) for x in result.hours]
        min_down = [float(np.min(x.downstream_pressures)) for x in result.hours]
        max_down = [float(np.max(x.downstream_pressures)) for x in result.hours]

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(hours, mean_down, marker="o", label="Mean downstream pressure")
        ax.plot(hours, min_down, linestyle="--", label="Minimum downstream pressure")
        ax.plot(hours, max_down, linestyle="--", label="Maximum downstream pressure")
        ax.axhline(config.min_pressure, linestyle=":", label="Minimum allowed")
        ax.axhline(config.max_pressure, linestyle=":", label="Maximum allowed")
        ax.axhline(config.target_pressure, linestyle="-.", label="Target pressure")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Pressure")
        ax.set_title("PSO Surrogate Optimization Summary")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        return fig

    @staticmethod
    def pso_convergence(hour_result: PSOHourResult) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(len(hour_result.convergence)), hour_result.convergence)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Objective")
        ax.set_title(f"PSO Convergence - Hour {hour_result.hour}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        return fig

    @staticmethod
    def descriptive_boxplot(df: pd.DataFrame, title: str) -> plt.Figure:
        numeric = df.apply(pd.to_numeric, errors="coerce")
        fig, ax = plt.subplots(figsize=(max(9, len(numeric.columns) * 0.8), 5.5))
        numeric.boxplot(ax=ax, rot=45)
        ax.set_title(title)
        ax.set_ylabel("Value")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        return fig
