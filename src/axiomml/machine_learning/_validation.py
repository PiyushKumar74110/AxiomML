"""Input checks shared by the linear models."""

import numpy as np
import numpy.typing as npt


def as_features(
    X: npt.ArrayLike, n_features: int | None = None
) -> npt.NDArray[np.float64]:
    """Return ``X`` as a finite 2D array, checking its feature count if given."""
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain only numeric values.") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X must contain only finite values.")
    if n_features is not None and arr.shape[1] != n_features:
        raise ValueError(f"X must have {n_features} features.")
    return arr


def check_target_length(y: np.ndarray, n_samples: int) -> None:
    """Check that ``y`` is 1D with one value per sample."""
    if y.ndim != 1 or y.shape[0] != n_samples:
        raise ValueError("y must be a 1D array with the same length as X.")


def as_numeric_target(y: npt.ArrayLike, n_samples: int) -> npt.NDArray[np.float64]:
    """Return ``y`` as a finite 1D array with one value per sample."""
    try:
        arr = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must contain only numeric values.") from exc
    check_target_length(arr, n_samples)
    if not np.all(np.isfinite(arr)):
        raise ValueError("y must contain only finite values.")
    return arr
