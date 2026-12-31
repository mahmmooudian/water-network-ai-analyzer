"""Compatibility entry point. Canonical implementation lives in water_network_ai."""
from water_network_ai.contracts import AppConfig, Schema, WaterNetworkData, RegressionResult, PSOHourResult, OptimizationResult
from water_network_ai.data import CSVService, SchemaDetector
from water_network_ai.preprocessing import IQRClipper
from water_network_ai.models import XGBoostRegressionService
from water_network_ai.optimization import SurrogatePSOOptimizer
from water_network_ai.cli import main, run_headless_smoke_test

__all__ = ["AppConfig", "Schema", "WaterNetworkData", "RegressionResult", "PSOHourResult",
           "OptimizationResult", "CSVService", "SchemaDetector", "IQRClipper",
           "XGBoostRegressionService", "SurrogatePSOOptimizer", "main", "run_headless_smoke_test"]

def __getattr__(name):
    # Optional GUI and simulator dependencies stay out of core imports.
    if name == "WaterNetworkApp":
        from water_network_ai.desktop import WaterNetworkApp
        return WaterNetworkApp
    if name == "PlotFactory":
        from water_network_ai.plots import PlotFactory
        return PlotFactory
    if name == "WNTRService":
        from water_network_ai.hydraulics import WNTRService
        return WNTRService
    raise AttributeError(name)

if __name__ == "__main__":
    raise SystemExit(main())
