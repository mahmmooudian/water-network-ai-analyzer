"""CSV ingestion and legacy schema inference."""
from __future__ import annotations
import csv, logging
from pathlib import Path
from typing import List, Optional, Tuple
import pandas as pd
from .contracts import Schema
logger = logging.getLogger(__name__)

class CSVService:
    """CSV reader/writer with encoding fallbacks and clean validation."""

    ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin1")

    @classmethod
    def load(cls, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")

        errors: List[str] = []
        for encoding in cls.ENCODINGS:
            try:
                # Pandas may rename duplicate headers; detect them before parsing.
                with path.open(encoding=encoding, newline="") as handle:
                    header = next(csv.reader(handle), [])
                normalized = [name.strip().casefold() for name in header]
                if not header or any(not name for name in normalized) or len(set(normalized)) != len(normalized):
                    raise ValueError("CSV requires nonempty, case-insensitively unique headers.")
                df = pd.read_csv(path, encoding=encoding)
                if df.empty:
                    raise ValueError("CSV contains no rows.")
                if len(df.columns) < 2:
                    raise ValueError("CSV must contain at least two columns.")
                df.columns = [str(c).strip() for c in df.columns]
                logger.info("Loaded %s: %d rows x %d cols (%s)", path, len(df), len(df.columns), encoding)
                return df
            except UnicodeDecodeError as exc:
                errors.append(f"{encoding}: {exc}")
            except pd.errors.ParserError as exc:
                errors.append(f"{encoding}: {exc}")

        raise ValueError("Could not decode/parse CSV. " + " | ".join(errors[-3:]))

    @staticmethod
    def save(df: pd.DataFrame, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("Saved CSV: %s", path)


class SchemaDetector:
    """Detect repository-compatible water-network column naming patterns."""

    DEMAND_EXACT_NAMES = ("p-676", "deby", "demand", "flow", "total_demand")

    @classmethod
    def detect(cls, df: pd.DataFrame) -> Schema:
        columns = [str(c).strip() for c in df.columns]
        normalized = [c.casefold() for c in columns]
        if any(not c for c in normalized) or len(set(normalized)) != len(columns):
            raise ValueError("Schema requires nonempty, case-insensitively unique columns.")
        lower = {c: c.lower().strip() for c in columns}

        prv = [
            c for c in columns
            if "prv" in lower[c]
            and not any(token in lower[c] for token in ("status", "id", "name"))
        ]

        point_after = [
            c for c in columns
            if (
                lower[c].endswith("-b")
                or lower[c].endswith("_b")
                or "after_valve" in lower[c]
                or "after valve" in lower[c]
                or "downstream" in lower[c]
            )
            and c not in prv
        ]

        demand: Optional[str] = None
        # Repository legacy convention has first priority.
        for candidate in ("P-676", "p-676"):
            match = next((c for c in columns if c.lower() == candidate.lower()), None)
            if match:
                demand = match
                break
        if demand is None:
            for name in cls.DEMAND_EXACT_NAMES:
                match = next((c for c in columns if lower[c] == name), None)
                if match:
                    demand = match
                    break
        if demand is None:
            match = next(
                (
                    c for c in columns
                    if any(token in lower[c] for token in ("demand", "deby", "flow"))
                ),
                None,
            )
            demand = match

        critical = [
            c for c in columns
            if (
                lower[c].startswith("j-")
                or lower[c].startswith("critical")
                or "critical_point" in lower[c]
                or "critical point" in lower[c]
            )
            and c not in point_after
            and c not in prv
            and c != demand
        ]

        used = set(prv + point_after + critical + ([demand] if demand else []))
        ignored = [c for c in columns if c not in used]

        return Schema(
            prv_columns=prv,
            point_after_valve_columns=point_after,
            critical_point_columns=critical,
            demand_column=demand,
            ignored_columns=ignored,
        )

    @staticmethod
    def validate_for_critical_model(schema: Schema) -> None:
        problems: List[str] = []
        if not schema.point_after_valve_columns:
            problems.append("Point After Valve columns (e.g. *-B or downstream*)")
        if not schema.critical_point_columns:
            problems.append("Critical Point columns (e.g. J-*)")
        if not schema.demand_column:
            problems.append("Demand/Deby column (legacy: P-676)")
        if problems:
            raise ValueError("Missing required columns: " + ", ".join(problems))

    @staticmethod
    def validate_for_pso(schema: Schema) -> None:
        SchemaDetector.validate_for_critical_model(schema)
        if not schema.prv_columns:
            raise ValueError("Missing PRV columns. PSO needs historical PRV settings to train its surrogate model.")
