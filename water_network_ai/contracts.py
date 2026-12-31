"""Canonical data and result contracts for the offline research application."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import numpy as np
import pandas as pd
from .validation import finite_scalar, finite_vector, InvalidEvidenceError
if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

@dataclass(frozen=True)
class AppConfig:
    """Central configuration for ML, PSO, and UI behavior."""

    random_state: int = 42
    test_size: float = 0.20
    min_training_rows: int = 12
    max_training_rows: int = 50_000
    knn_neighbors: int = 5
    iqr_factor: float = 1.5
    cv_folds: int = 5
    search_iterations: int = 14

    min_pressure: float = 10.0
    max_pressure: float = 60.0
    target_pressure: float = 30.0
    min_prv: float = 10.0
    max_prv: float = 60.0
    optimization_hours: int = 24

    pso_particles: int = 36
    pso_iterations: int = 70
    pso_w_max: float = 0.90
    pso_w_min: float = 0.40
    pso_c1: float = 1.7
    pso_c2: float = 1.9
    pso_velocity_fraction: float = 0.20

    pressure_violation_weight: float = 50.0
    pressure_target_weight: float = 0.15
    stability_weight: float = 0.10
    reference_weight: float = 0.03

    def __post_init__(self) -> None:
        # Application-level validation; these defaults do not constitute
        # hydraulic operating limits or physical certification.
        if not isinstance(self.random_state, int) or self.random_state < 0:
            raise ValueError("random_state must be a nonnegative integer.")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between zero and one.")
        for name in ("min_training_rows", "max_training_rows", "knn_neighbors", "cv_folds",
                     "search_iterations", "optimization_hours", "pso_particles", "pso_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.min_training_rows < 4 or self.max_training_rows < self.min_training_rows or self.cv_folds < 2:
            raise ValueError("Invalid training or cross-validation sample limits.")
        for name in ("iqr_factor", "pso_w_max", "pso_w_min", "pso_c1", "pso_c2", "pso_velocity_fraction",
                     "pressure_violation_weight", "pressure_target_weight", "stability_weight", "reference_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.pso_w_max < self.pso_w_min:
            raise ValueError("Invalid inertia interval.")
        for name in ("min_pressure", "max_pressure", "target_pressure", "min_prv", "max_prv"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
        if not self.min_pressure <= self.target_pressure <= self.max_pressure or self.min_pressure >= self.max_pressure:
            raise ValueError("Invalid pressure interval.")
        if self.min_prv >= self.max_prv:
            raise ValueError("Invalid valve setting interval.")


@dataclass
class Schema:
    """Detected semantic groups in a water-network CSV."""

    prv_columns: List[str] = field(default_factory=list)
    point_after_valve_columns: List[str] = field(default_factory=list)
    critical_point_columns: List[str] = field(default_factory=list)
    demand_column: Optional[str] = None
    ignored_columns: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "prv_columns": self.prv_columns,
            "point_after_valve_columns": self.point_after_valve_columns,
            "critical_point_columns": self.critical_point_columns,
            "demand_column": self.demand_column,
            "ignored_columns": self.ignored_columns,
        }


@dataclass
class WaterNetworkData:
    """Raw data plus detected schema."""

    raw: pd.DataFrame
    schema: Schema
    source_path: Optional[Path] = None

    @property
    def prv_data(self) -> pd.DataFrame:
        return self.raw.loc[:, self.schema.prv_columns].copy()

    @property
    def point_after_valve_data(self) -> pd.DataFrame:
        return self.raw.loc[:, self.schema.point_after_valve_columns].copy()

    @property
    def critical_point_data(self) -> pd.DataFrame:
        return self.raw.loc[:, self.schema.critical_point_columns].copy()

    @property
    def demand_data(self) -> pd.DataFrame:
        if not self.schema.demand_column:
            return pd.DataFrame(index=self.raw.index)
        return self.raw.loc[:, [self.schema.demand_column]].copy()


@dataclass
class RegressionResult:
    pipeline: Pipeline
    feature_names: List[str]
    target_names: List[str]
    metrics: Dict[str, float]
    per_target_metrics: pd.DataFrame
    feature_importance: pd.DataFrame
    best_params: Dict[str, Any]
    best_cv_score: Optional[float]
    training_seconds: float
    y_test: np.ndarray
    y_pred: np.ndarray
    test_indices: np.ndarray


@dataclass
class PSOHourResult:
    hour: int
    demand: float
    prv_settings: np.ndarray
    downstream_pressures: np.ndarray
    critical_pressures: Optional[np.ndarray]
    objective: float
    convergence: List[float]


@dataclass
class OptimizationResult:
    hours: List[PSOHourResult]
    prv_names: List[str]
    downstream_names: List[str]
    critical_names: List[str]
    total_seconds: float

    def to_dataframe(self) -> pd.DataFrame:
        """Export only complete numeric evidence, always labeled unverified."""
        if not self.hours:
            raise InvalidEvidenceError("No research results are available to export.")
        finite_scalar(self.total_seconds, "Total runtime")
        for names in (self.prv_names, self.downstream_names, self.critical_names):
            if len(set(names)) != len(names) or any(not str(n).strip() for n in names):
                raise InvalidEvidenceError("Export names must be nonempty and unique within each group.")
        if not self.prv_names or not self.downstream_names:
            raise InvalidEvidenceError("Export requires named settings and downstream targets.")
        rows: List[Dict[str, Any]] = []
        for item in self.hours:
            finite_scalar(item.demand, "Demand")
            finite_scalar(item.objective, "Objective")
            finite_vector(item.prv_settings, len(self.prv_names), "Settings")
            finite_vector(item.downstream_pressures, len(self.downstream_names), "Downstream pressures")
            if self.critical_names or item.critical_pressures is not None:
                if item.critical_pressures is None or not self.critical_names:
                    raise InvalidEvidenceError("Named critical observations are missing or inconsistent.")
                finite_vector(item.critical_pressures, len(self.critical_names), "Critical pressures")
            finite_vector(item.convergence, len(item.convergence), "Convergence history")
            if not item.convergence:
                raise InvalidEvidenceError("Convergence history is missing.")
            row: Dict[str, Any] = {
                "Hour": item.hour,
                "Demand": item.demand,
                "Objective": item.objective,
                "Evidence_Status": "SURROGATE_ONLY_UNVERIFIED",
                "Downstream_Min": float(np.min(item.downstream_pressures)),
                "Downstream_Mean": float(np.mean(item.downstream_pressures)),
                "Downstream_Max": float(np.max(item.downstream_pressures)),
            }
            for name, value in zip(self.prv_names, item.prv_settings):
                row[f"PRV::{name}"] = float(value)
            for name, value in zip(self.downstream_names, item.downstream_pressures):
                row[f"Downstream::{name}"] = float(value)
            if item.critical_pressures is not None:
                for name, value in zip(self.critical_names, item.critical_pressures):
                    row[f"Critical::{name}"] = float(value)
            rows.append(row)
        return pd.DataFrame(rows)
