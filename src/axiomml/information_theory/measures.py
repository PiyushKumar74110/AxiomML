"""Entropy, cross-entropy and Kullback-Leibler divergence.

Each function works on discrete probability distributions. The default base is 2,
so results are in bits. Pass ``base=math.e`` for nats.
"""

import math

import numpy as np
import numpy.typing as npt


def _distribution(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Return ``values`` as an array, checking that it is a distribution."""
    try:
        p = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only numeric values.") from exc
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError(f"{name} must contain finite, non-negative values.")
    if not math.isclose(float(p.sum()), 1.0, abs_tol=1e-8):
        raise ValueError(f"{name} must sum to 1.")
    return p


def _pair(
    p: npt.ArrayLike, q: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Validate two distributions over the same outcomes."""
    p_arr, q_arr = _distribution(p, "p"), _distribution(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have the same length.")
    return p_arr, q_arr


def _log_base(base: float) -> float:
    """Return the natural logarithm of a valid base."""
    if not math.isfinite(base) or base <= 1:
        raise ValueError("base must be a finite number greater than 1.")
    return math.log(base)


def entropy(p: npt.ArrayLike, base: float = 2.0) -> float:
    """Calculate the Shannon entropy ``-sum(p * log(p))``.

    Entropy is the average surprise of a distribution. It is zero when one
    outcome is certain and largest when all outcomes are equally likely.

    Parameters
    ----------
    p : array-like of shape (n,)
        Probabilities that sum to 1.
    base : float, default=2.0
        Base of the logarithm, greater than 1.

    Returns
    -------
    float
        Entropy of ``p``.

    Raises
    ------
    ValueError
        If ``p`` is not a probability distribution or ``base`` is invalid.

    Notes
    -----
    Outcomes with zero probability contribute nothing.

    Examples
    --------
    >>> from axiomml.information_theory import entropy
    >>> entropy([0.5, 0.5])
    1.0
    >>> entropy([0.25, 0.25, 0.25, 0.25])
    2.0
    """
    p_arr = _distribution(p, "p")
    log_base = _log_base(base)
    nonzero = p_arr[p_arr > 0]
    return abs(float(np.sum(nonzero * np.log(nonzero)))) / log_base


def cross_entropy(p: npt.ArrayLike, q: npt.ArrayLike, base: float = 2.0) -> float:
    """Calculate the cross-entropy ``-sum(p * log(q))``.

    This is the average surprise when outcomes follow ``p`` but are predicted
    with ``q``. It is never smaller than the entropy of ``p``.

    Parameters
    ----------
    p : array-like of shape (n,)
        True probabilities, summing to 1.
    q : array-like of shape (n,)
        Predicted probabilities, summing to 1.
    base : float, default=2.0
        Base of the logarithm, greater than 1.

    Returns
    -------
    float
        Cross-entropy, or infinity if ``q`` gives zero probability to an
        outcome that is possible under ``p``.

    Raises
    ------
    ValueError
        If ``p`` or ``q`` is not a probability distribution, their lengths
        differ, or ``base`` is invalid.

    Examples
    --------
    >>> from axiomml.information_theory import cross_entropy
    >>> cross_entropy([0.5, 0.5], [0.25, 0.75]) > cross_entropy([0.5, 0.5], [0.5, 0.5])
    True
    """
    p_arr, q_arr = _pair(p, q)
    log_base = _log_base(base)
    possible = p_arr > 0
    if np.any(q_arr[possible] == 0):
        return math.inf
    total = float(np.sum(p_arr[possible] * np.log(q_arr[possible])))
    return abs(total) / log_base


def kl_divergence(p: npt.ArrayLike, q: npt.ArrayLike, base: float = 2.0) -> float:
    """Calculate the Kullback-Leibler divergence ``sum(p * log(p / q))``.

    This is the extra surprise caused by predicting with ``q`` instead of
    ``p``. It is zero when the distributions are equal, and it is not symmetric.

    Parameters
    ----------
    p : array-like of shape (n,)
        True probabilities, summing to 1.
    q : array-like of shape (n,)
        Predicted probabilities, summing to 1.
    base : float, default=2.0
        Base of the logarithm, greater than 1.

    Returns
    -------
    float
        Divergence of ``q`` from ``p``, or infinity if ``q`` gives zero
        probability to an outcome that is possible under ``p``.

    Raises
    ------
    ValueError
        If ``p`` or ``q`` is not a probability distribution, their lengths
        differ, or ``base`` is invalid.

    Examples
    --------
    >>> from axiomml.information_theory import kl_divergence
    >>> kl_divergence([0.5, 0.5], [0.5, 0.5])
    0.0
    >>> round(kl_divergence([0.5, 0.5], [0.25, 0.75]), 4)
    0.2075
    """
    p_arr, q_arr = _pair(p, q)
    log_base = _log_base(base)
    possible = p_arr > 0
    p_pos, q_pos = p_arr[possible], q_arr[possible]
    if np.any(q_pos == 0):
        return math.inf
    total = float(np.sum(p_pos * (np.log(p_pos) - np.log(q_pos))))
    # The exact value is never negative, but rounding can push it just below 0.
    return max(total, 0.0) / log_base
