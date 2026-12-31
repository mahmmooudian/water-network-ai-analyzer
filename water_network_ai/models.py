"""Canonical fitted-model service; no dependencies on UI or optimization."""
from __future__ import annotations
import logging, math, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from .contracts import AppConfig, RegressionResult
from .preprocessing import IQRClipper
from .validation import prediction_matrix
logger = logging.getLogger(__name__)

class XGBoostRegressionService:
    """Leakage-safe XGBoost training for single or multi-output regression."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.result: Optional[RegressionResult] = None

    def _base_regressor(self) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=self.config.random_state,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        )

    def _build_pipeline(self, multi_output: bool) -> Pipeline:
        model: Any = self._base_regressor()
        if multi_output:
            model = MultiOutputRegressor(model, n_jobs=1)

        return Pipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=self.config.knn_neighbors, weights="distance", keep_empty_features=True)),
                ("iqr", IQRClipper(self.config.iqr_factor)),
                ("model", model),
            ]
        )

    def _param_distributions(self, multi_output: bool) -> Dict[str, Sequence[Any]]:
        prefix = "model__estimator__" if multi_output else "model__"
        return {
            f"{prefix}n_estimators": [100, 160, 240, 320, 450],
            f"{prefix}max_depth": [2, 3, 4, 5, 6, 8],
            f"{prefix}learning_rate": [0.015, 0.03, 0.05, 0.08, 0.12],
            f"{prefix}subsample": [0.70, 0.80, 0.90, 1.0],
            f"{prefix}colsample_bytree": [0.70, 0.80, 0.90, 1.0],
            f"{prefix}min_child_weight": [1, 2, 4, 6],
            f"{prefix}reg_alpha": [0.0, 0.001, 0.01, 0.1],
            f"{prefix}reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
        }

    @staticmethod
    def _clean_numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
        out = df.loc[:, list(columns)].copy()
        for col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def train(
        self,
        df: pd.DataFrame,
        feature_names: Sequence[str],
        target_names: Sequence[str],
        *,
        tune: bool = True,
    ) -> RegressionResult:
        feature_names = list(feature_names)
        target_names = list(target_names)
        if not feature_names:
            raise ValueError("At least one feature is required.")
        if not target_names:
            raise ValueError("At least one target is required.")

        if not df.columns.is_unique:
            raise ValueError("Dataset column names must be unique.")
        if len(set(feature_names)) != len(feature_names) or len(set(target_names)) != len(target_names):
            raise ValueError("Feature and target names must each be unique.")
        if set(feature_names) & set(target_names):
            raise ValueError("Features and targets must be disjoint to prevent label leakage.")
        missing = [c for c in feature_names + target_names if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found in dataset: {missing}")

        X_df = self._clean_numeric_frame(df, feature_names)
        y_df = self._clean_numeric_frame(df, target_names)

        # Targets must be observed; imputing target values would fabricate labels.
        valid_target_mask = ~y_df.isna().any(axis=1)
        X_df = X_df.loc[valid_target_mask]
        y_df = y_df.loc[valid_target_mask]

        # Features with no observed value cannot be imputed meaningfully.
        all_nan_features = [c for c in feature_names if X_df[c].isna().all()]
        if all_nan_features:
            raise ValueError(f"Feature columns contain only missing values: {all_nan_features}")

        if len(X_df) < self.config.min_training_rows:
            raise ValueError(
                f"Insufficient labeled rows: {len(X_df)}. "
                f"Need at least {self.config.min_training_rows}."
            )

        if len(X_df) > self.config.max_training_rows:
            sampled = X_df.sample(
                self.config.max_training_rows,
                random_state=self.config.random_state,
            ).index
            X_df = X_df.loc[sampled]
            y_df = y_df.loc[sampled]

        X = X_df.to_numpy(dtype=float)
        y = y_df.to_numpy(dtype=float)
        if len(target_names) == 1:
            y = y.ravel()

        indices = X_df.index.to_numpy()
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X,
            y,
            indices,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            shuffle=True,
        )

        multi_output = len(target_names) > 1
        pipeline = self._build_pipeline(multi_output)
        start = time.perf_counter()
        best_params: Dict[str, Any] = {}
        best_cv_score: Optional[float] = None

        max_folds = min(self.config.cv_folds, len(X_train))
        # R² is undefined for validation folds with fewer than 2 observations.
        cv_folds = min(max_folds, max(2, len(X_train) // 4))

        if tune and len(X_train) >= 16 and cv_folds >= 2:
            cv = KFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=self.config.random_state,
            )
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=self._param_distributions(multi_output),
                n_iter=self.config.search_iterations,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                random_state=self.config.random_state,
                n_jobs=-1,
                refit=True,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            best_params = dict(search.best_params_)
            best_cv_score = float(search.best_score_)
        else:
            fitted = pipeline
            fitted.fit(X_train, y_train)

        y_pred = fitted.predict(X_test)
        elapsed = time.perf_counter() - start

        y_test_2d = prediction_matrix(y_test, len(X_test), "Holdout labels", len(target_names))
        y_pred_2d = prediction_matrix(y_pred, len(X_test), "Holdout prediction", len(target_names))

        overall_mae = float(mean_absolute_error(y_test_2d, y_pred_2d))
        overall_rmse = float(math.sqrt(mean_squared_error(y_test_2d, y_pred_2d)))
        try:
            overall_r2 = float(r2_score(y_test_2d, y_pred_2d, multioutput="uniform_average"))
        except ValueError:
            overall_r2 = float("nan")

        nonzero = np.abs(y_test_2d) > 1e-9
        if np.any(nonzero):
            mape = float(np.mean(np.abs((y_test_2d[nonzero] - y_pred_2d[nonzero]) / y_test_2d[nonzero])) * 100)
        else:
            mape = float("nan")

        per_target_rows: List[Dict[str, Any]] = []
        for i, target in enumerate(target_names):
            true = y_test_2d[:, i]
            pred = y_pred_2d[:, i]
            try:
                target_r2 = float(r2_score(true, pred))
            except ValueError:
                target_r2 = float("nan")
            per_target_rows.append(
                {
                    "Target": target,
                    "MAE": float(mean_absolute_error(true, pred)),
                    "RMSE": float(math.sqrt(mean_squared_error(true, pred))),
                    "R2": target_r2,
                }
            )

        feature_importance = self._feature_importance(fitted, feature_names)
        result = RegressionResult(
            pipeline=fitted,
            feature_names=feature_names,
            target_names=target_names,
            metrics={"MAE": overall_mae, "RMSE": overall_rmse, "R2": overall_r2, "MAPE": mape},
            per_target_metrics=pd.DataFrame(per_target_rows),
            feature_importance=feature_importance,
            best_params=best_params,
            best_cv_score=best_cv_score,
            training_seconds=elapsed,
            y_test=y_test_2d,
            y_pred=y_pred_2d,
            test_indices=np.asarray(idx_test),
        )
        self.result = result
        logger.info(
            "Model trained | rows=%d | features=%d | targets=%d | RMSE=%.4f | R2=%.4f",
            len(X_df),
            len(feature_names),
            len(target_names),
            overall_rmse,
            overall_r2,
        )
        return result

    @staticmethod
    def _feature_importance(pipeline: Pipeline, feature_names: Sequence[str]) -> pd.DataFrame:
        model = pipeline.named_steps["model"]
        values: Optional[np.ndarray] = None
        if hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_, dtype=float)
        elif isinstance(model, MultiOutputRegressor) and getattr(model, "estimators_", None):
            importances = [
                np.asarray(est.feature_importances_, dtype=float)
                for est in model.estimators_
                if hasattr(est, "feature_importances_")
            ]
            if importances:
                values = np.mean(np.vstack(importances), axis=0)

        if values is None or len(values) != len(feature_names):
            return pd.DataFrame(columns=["Feature", "Importance"])

        frame = pd.DataFrame({"Feature": list(feature_names), "Importance": values})
        return frame.sort_values("Importance", ascending=False).reset_index(drop=True)

    def predict_frame(self, values: pd.DataFrame) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError("Model has not been trained.")
        if values.empty or not values.columns.is_unique:
            raise ValueError("Prediction input must contain rows and unique column names.")
        missing = [c for c in self.result.feature_names if c not in values.columns]
        if missing:
            raise ValueError(f"Prediction input is missing features: {missing}")
        X = self._clean_numeric_frame(values, self.result.feature_names).to_numpy(dtype=float)
        if np.any(np.isnan(X).all(axis=1)):
            raise ValueError("Prediction input includes a row with no observed features.")
        pred = prediction_matrix(self.result.pipeline.predict(X), len(values), "Model prediction", len(self.result.target_names))
        return pd.DataFrame(pred, columns=self.result.target_names, index=values.index)

    def save(self, path: str | Path) -> None:
        if self.result is None:
            raise RuntimeError("No trained model to save.")
        payload = {
            "pipeline": self.result.pipeline,
            "feature_names": self.result.feature_names,
            "target_names": self.result.target_names,
            "metrics": self.result.metrics,
        }
        joblib.dump(payload, path)

    def load(self, path: str | Path, *, trusted: bool = False) -> None:
        # Joblib is pickle-compatible and cannot safely deserialize untrusted files.
        if not trusted:
            raise ValueError("Only explicitly trusted local model artifacts may be loaded.")
        payload = joblib.load(path)
        required = {"pipeline", "feature_names", "target_names"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("Invalid model file.")
        self.result = RegressionResult(
            pipeline=payload["pipeline"],
            feature_names=list(payload["feature_names"]),
            target_names=list(payload["target_names"]),
            metrics=dict(payload.get("metrics", {})),
            per_target_metrics=pd.DataFrame(),
            feature_importance=pd.DataFrame(),
            best_params={},
            best_cv_score=None,
            training_seconds=0.0,
            y_test=np.empty((0, len(payload["target_names"]))),
            y_pred=np.empty((0, len(payload["target_names"]))),
            test_indices=np.array([], dtype=int),
        )
