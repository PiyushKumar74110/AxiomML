"""Loss functions that measure how far predictions are from the truth."""

import numpy as np
import numpy.typing as npt

_EPSILON = 1e-15


def _pair(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return both inputs as finite 1D arrays of the same length."""
    try:
        true = np.asarray(y_true, dtype=np.float64)
        pred = np.asarray(y_pred, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true and y_pred must be numeric.") from exc
    if true.ndim != 1 or true.size == 0 or true.shape != pred.shape:
        raise ValueError(
            "y_true and y_pred must be non-empty 1D arrays of the same length."
        )
    if not (np.all(np.isfinite(true)) and np.all(np.isfinite(pred))):
        raise ValueError("y_true and y_pred must contain only finite values.")
    return true, pred


def mean_squared_error(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Calculate the mean of the squared errors.

    Squaring makes large errors count much more than small ones.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.

    Returns
    -------
    float
        Mean squared error.

    Raises
    ------
    ValueError
        If the inputs are empty, not 1D, not finite, or differ in length.

    Examples
    --------
    >>> from axiomml.machine_learning.loss_functions import mean_squared_error
    >>> mean_squared_error([1, 2, 3], [1, 2, 6])
    3.0
    """
    true, pred = _pair(y_true, y_pred)
    return float(np.mean((true - pred) ** 2))


def mean_absolute_error(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Calculate the mean of the absolute errors.

    The result is in the units of the target and is less sensitive to outliers
    than the mean squared error.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.

    Returns
    -------
    float
        Mean absolute error.

    Raises
    ------
    ValueError
        If the inputs are empty, not 1D, not finite, or differ in length.

    Examples
    --------
    >>> from axiomml.machine_learning.loss_functions import mean_absolute_error
    >>> mean_absolute_error([1, 2, 3], [1, 2, 6])
    1.0
    """
    true, pred = _pair(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def binary_cross_entropy(y_true: npt.ArrayLike, y_prob: npt.ArrayLike) -> float:
    """Calculate the mean binary cross-entropy, also called log loss.

    Confident wrong predictions are penalized most heavily.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels, each 0 or 1.
    y_prob : array-like of shape (n_samples,)
        Predicted probabilities of class 1, from 0 to 1.

    Returns
    -------
    float
        Mean binary cross-entropy, in nats.

    Raises
    ------
    ValueError
        If the inputs are empty, not 1D or differ in length, if a label is not
        0 or 1, or if a probability is outside the range from 0 to 1.

    Notes
    -----
    Probabilities are kept at least 1e-15 away from 0 and 1, so the result is
    always finite.

    Examples
    --------
    >>> from axiomml.machine_learning.loss_functions import binary_cross_entropy
    >>> round(binary_cross_entropy([0, 1], [0.1, 0.9]), 4)
    0.1054
    """
    true, prob = _pair(y_true, y_prob)
    if not np.all((true == 0) | (true == 1)):
        raise ValueError("y_true must contain only 0 and 1.")
    if np.any((prob < 0) | (prob > 1)):
        raise ValueError("y_prob must contain values from 0 to 1.")
    prob = np.clip(prob, _EPSILON, 1 - _EPSILON)
    return float(-np.mean(true * np.log(prob) + (1 - true) * np.log(1 - prob)))
