"""Independent offline simulator adapter."""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence
import numpy as np
import pandas as pd
from .validation import InvalidEvidenceError
from .numerical import strict_frame,simulator_converged
try:
    import wntr
except ImportError as exc:
    wntr = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = None

class WNTRService:
    @staticmethod
    def available() -> bool:
        return wntr is not None

    @staticmethod
    def simulate_pressures(
        inp_path: str | Path,
        node_names: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        if wntr is None:
            raise RuntimeError(f"WNTR unavailable: {_IMPORT_ERROR}. Install the hydraulics extra.")
        inp_path = Path(inp_path)
        if not inp_path.is_file():
            raise FileNotFoundError(inp_path)

        network = wntr.network.WaterNetworkModel(str(inp_path))
        simulator = wntr.sim.EpanetSimulator(network)
        # Per-run working files are isolated; a simulator error or incomplete
        # result must never be reported as verified evidence.
        with TemporaryDirectory(prefix="water-research-") as workdir:
            results = simulator.run_sim(file_prefix=str(Path(workdir)/"offline"), convergence_error=True)
        if not simulator_converged(results):
            raise InvalidEvidenceError("Simulator returned nonconverged results.")
        pressure = results.node["pressure"].copy()
        time = network.options.time
        if time.report_timestep<=0 or time.report_start>time.duration:
            raise InvalidEvidenceError("Invalid simulator report grid.")
        expected = np.arange(time.report_start,time.duration+1,time.report_timestep,dtype=float)
        strict_frame(pressure,expected,list(network.node_name_list),"SIMULATED_PRESSURE")

        if node_names is not None:
            requested = list(node_names)
            if not requested or len(set(requested)) != len(requested) or any(n not in pressure.columns for n in requested):
                raise InvalidEvidenceError("Every requested pressure series must exist exactly once.")
            pressure = pressure.loc[:, requested]

        # WNTR index is simulation time in seconds; expose hours for readability.
        pressure.index = pressure.index.astype(float) / 3600.0
        pressure.index.name = "Hour"
        pressure.attrs.update({"evidence_status":"UNVERIFIED_SIMULATION","pressure_unit":"m","time_unit":"h","engine":"EPANET 2.2 via WNTR"})
        return pressure
