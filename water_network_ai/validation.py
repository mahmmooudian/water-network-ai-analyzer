"""Strict numerical evidence contracts. Invalid evidence never means success."""
from __future__ import annotations
import numpy as np

class InvalidEvidenceError(ValueError):
    """A result is missing, inconsistent or non-finite and cannot be accepted."""

def finite_scalar(value, name: str) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidEvidenceError(f"{name} must be a finite scalar.") from exc
    if not np.isfinite(scalar):
        raise InvalidEvidenceError(f"{name} must be finite.")
    return scalar

def finite_vector(value, size: int, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidEvidenceError(f"{name} must be a numeric vector.") from exc
    if array.shape != (size,) or not np.isfinite(array).all():
        raise InvalidEvidenceError(f"{name} must have exactly {size} finite values.")
    return array

def prediction_matrix(value, rows: int, name: str, columns: int | None = None) -> np.ndarray:
    """Accept an explicit matrix or an unambiguous single-output vector."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidEvidenceError(f"{name} must be numeric.") from exc
    if arr.ndim == 1:
        if rows == 1:
            arr = arr.reshape(1, -1)
        elif len(arr) == rows:
            arr = arr.reshape(rows, 1)
    if arr.ndim != 2 or arr.shape[0] != rows or arr.shape[1] < 1:
        raise InvalidEvidenceError(f"{name} must have {rows} rows and at least one output.")
    if columns is not None and arr.shape[1] != columns:
        raise InvalidEvidenceError(f"{name} must have exactly {columns} target columns.")
    if not np.isfinite(arr).all():
        raise InvalidEvidenceError(f"{name} contains non-finite evidence.")
    return arr
