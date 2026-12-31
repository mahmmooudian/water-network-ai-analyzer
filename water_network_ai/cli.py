"""Command-line entry point and reproducible legacy smoke test."""
from __future__ import annotations
import argparse, logging
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import AppConfig
from .data import SchemaDetector
from .models import XGBoostRegressionService
from .optimization import SurrogatePSOOptimizer

def run_headless_smoke_test() -> int:
    """Train the core ML/PSO services on deterministic synthetic data."""
    rng = np.random.default_rng(42)
    n = 120
    prv1 = rng.uniform(22, 48, n)
    prv2 = rng.uniform(20, 45, n)
    demand = rng.uniform(5, 25, n)
    down1 = 0.55 * prv1 + 0.20 * prv2 - 0.22 * demand + rng.normal(0, 0.6, n)
    down2 = 0.25 * prv1 + 0.65 * prv2 - 0.18 * demand + rng.normal(0, 0.6, n)
    crit1 = 0.58 * down1 + 0.35 * down2 - 0.08 * demand + rng.normal(0, 0.45, n)
    crit2 = 0.30 * down1 + 0.62 * down2 - 0.05 * demand + rng.normal(0, 0.45, n)

    df = pd.DataFrame(
        {
            "PRV-1": prv1,
            "PRV-2": prv2,
            "J-101-B": down1,
            "J-102-B": down2,
            "P-676": demand,
            "J-201": crit1,
            "J-202": crit2,
        }
    )
    # Explicitly test missing values and an extreme feature outlier.
    df.loc[3, "J-101-B"] = np.nan
    df.loc[7, "P-676"] = np.nan
    df.loc[10, "PRV-1"] = 500.0

    config = AppConfig(search_iterations=2, cv_folds=3, pso_particles=8, pso_iterations=8)
    schema = SchemaDetector.detect(df)
    assert len(schema.prv_columns) == 2
    assert len(schema.point_after_valve_columns) == 2
    assert len(schema.critical_point_columns) == 2
    assert schema.demand_column == "P-676"

    critical = XGBoostRegressionService(config)
    result = critical.train(
        df,
        schema.point_after_valve_columns + [schema.demand_column],  # type: ignore[list-item]
        schema.critical_point_columns,
        tune=True,
    )
    assert np.isfinite(result.metrics["RMSE"])

    downstream = XGBoostRegressionService(config)
    downstream.train(
        df,
        schema.prv_columns + [schema.demand_column],  # type: ignore[list-item]
        schema.point_after_valve_columns,
        tune=True,
    )

    def predictor(settings_matrix: np.ndarray, d: float) -> np.ndarray:
        settings_matrix = np.atleast_2d(np.asarray(settings_matrix, dtype=float))
        frame = pd.DataFrame(settings_matrix, columns=schema.prv_columns)
        frame[schema.demand_column] = d  # type: ignore[index]
        return downstream.predict_frame(frame).to_numpy(dtype=float)

    def critical_predictor(downstream_matrix: np.ndarray, d: float) -> np.ndarray:
        downstream_matrix = np.atleast_2d(np.asarray(downstream_matrix, dtype=float))
        frame = pd.DataFrame(downstream_matrix, columns=schema.point_after_valve_columns)
        frame[schema.demand_column] = d  # type: ignore[index]
        return critical.predict_frame(frame).to_numpy(dtype=float)

    optimizer = SurrogatePSOOptimizer(config)
    settings, pressures, score, history = optimizer.optimize_hour(
        demand=float(np.nanmedian(demand)),
        prv_bounds=[(20.0, 50.0), (18.0, 48.0)],
        downstream_predictor=predictor,
        critical_predictor=critical_predictor,
    )
    assert settings.shape == (2,)
    assert pressures.shape == (2,)
    assert np.isfinite(score)
    assert len(history) == config.pso_iterations + 1

    print("SMOKE TEST PASSED")
    print(f"Critical model RMSE: {result.metrics['RMSE']:.4f}")
    print(f"Critical model R2:   {result.metrics['R2']:.4f}")
    print(f"PSO score:           {score:.4f}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Offline water-network research and analysis")
    parser.add_argument("--smoke-test", action="store_true", help="Run the legacy synthetic regression test")
    parser.add_argument("--log-file", type=Path, help="Optional local file for run logs")
    args = parser.parse_args(argv)
    handlers = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", handlers=handlers)
    if args.smoke_test:
        return run_headless_smoke_test()
    import tkinter as tk
    from .desktop import WaterNetworkApp
    root = tk.Tk()
    WaterNetworkApp(root, log_file=str(args.log_file) if args.log_file else None)
    root.mainloop()
    return 0
