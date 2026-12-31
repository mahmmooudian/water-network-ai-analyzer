"""Training-local numerical preprocessing."""
from __future__ import annotations
from typing import Optional
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRClipper(BaseEstimator, TransformerMixin):
    """
    Fold-local IQR winsorizer.

    Unlike row deletion, clipping is compatible with sklearn Pipeline and
    therefore is refit independently inside each cross-validation fold. This
    avoids the leakage caused by calculating outlier thresholds on the full
    dataset before splitting.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        if not np.isfinite(self.factor) or self.factor < 0:
            raise ValueError("Clipping factor must be finite and nonnegative.")
        if arr.ndim != 2 or not arr.shape[0] or not arr.shape[1] or not np.isfinite(arr).all():
            raise ValueError("IQR fit requires a nonempty finite numeric matrix.")
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        # Constant columns should not be widened artificially.
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "lower_"):
            raise RuntimeError("IQRClipper must be fitted before transform().")
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.lower_) or not np.isfinite(arr).all():
            raise ValueError("IQR transform requires finite data with the fitted feature count.")
        return np.clip(arr, self.lower_, self.upper_)
