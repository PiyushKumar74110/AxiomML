"""Gradient descent with a fixed learning rate."""

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float64]


def gradient_descent(
    grad: Callable[[Vector], npt.ArrayLike],
    x0: npt.ArrayLike,
    learning_rate: float = 0.1,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> tuple[Vector, Vector]:
    """Minimize a function by repeatedly stepping against its gradient.

    Each iteration applies ``x = x - learning_rate * grad(x)``. The search stops
    when the length of the gradient is at most ``tol``, or after ``max_iter``
    steps.

    Parameters
    ----------
    grad : callable
        Function that receives a point of shape (n,) and returns the gradient
        there, with the same shape.
    x0 : array-like of shape (n,)
        Starting point.
    learning_rate : float, default=0.1
        Positive step size.
    max_iter : int, default=1000
        Maximum number of steps.
    tol : float, default=1e-6
        Gradient length (Euclidean norm) that counts as converged.

    Returns
    -------
    x : numpy.ndarray of shape (n,)
        Final point.
    path : numpy.ndarray of shape (n_steps + 1, n)
        Every point visited, starting with ``x0`` and ending with ``x``.

    Raises
    ------
    TypeError
        If ``grad`` is not callable.
    ValueError
        If an argument is out of range, if the gradient has the wrong shape, or
        if the search diverges to values that are not finite.

    Notes
    -----
    The result is a point where the gradient is small. For a function that is
    not convex, that may not be the global minimum.

    Examples
    --------
    >>> from axiomml.optimization.gradient_descent import gradient_descent
    >>> x, path = gradient_descent(lambda x: 2 * (x - 3), [0.0])
    >>> print(x.round(4))
    [3.]
    """
    if not callable(grad):
        raise TypeError("grad must be callable.")
    try:
        x = np.array(x0, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("x0 must contain only numeric values.") from exc
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a non-empty 1D array of finite values.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a positive finite number.")
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer.")
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a non-negative finite number.")

    path = [x]
    for _ in range(max_iter):
        direction = np.asarray(grad(x.copy()), dtype=np.float64)
        if direction.shape != x.shape:
            raise ValueError("grad must return an array with the same shape as x0.")
        if np.linalg.norm(direction) <= tol:
            break
        x = x - learning_rate * direction
        if not np.all(np.isfinite(x)):
            raise ValueError("Gradient descent diverged. Try a smaller learning_rate.")
        path.append(x)

    return x.copy(), np.array(path)
