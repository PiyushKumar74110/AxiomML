"""Finite-difference derivatives for real and multivariable functions.

The derivative is estimated from nearby function values, so no symbolic
calculus is needed. Every function divides by the actual floating-point spacing
between sample points, which can differ slightly from the requested step.
"""

import math
from collections.abc import Callable
from numbers import Real

import numpy as np
import numpy.typing as npt


def _finite_real(value: object, name: str) -> float:
    """Return ``value`` as a float, rejecting non-real and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _inputs(f: Callable[[float], float], x: float, h: float) -> tuple[float, float]:
    """Validate the shared arguments and return ``x`` and ``h`` as floats."""
    if not callable(f):
        raise TypeError("f must be callable")
    point = _finite_real(x, "x")
    step = _finite_real(h, "h")
    if step <= 0:
        raise ValueError("h must be positive")
    return point, step


def _span(left: float, right: float) -> float:
    """Return ``right - left``, rejecting spacing that is zero or not finite."""
    span = right - left
    if not math.isfinite(span) or span <= 0:
        raise ValueError("h must produce distinct finite sample points and span")
    return span


def _sample(f: Callable[[float], float], x: float) -> float:
    """Evaluate ``f`` at ``x`` and check that the result is a finite real number."""
    return _finite_real(f(x), "f(x)")


def gradient(
    f: Callable[[npt.NDArray[np.float64]], float],
    x: npt.ArrayLike,
    h: float = 1e-5,
) -> npt.NDArray[np.float64]:
    """Approximate the gradient of a scalar function at a vector of inputs.

    Each partial derivative is calculated with a central difference, changing one
    coordinate at a time.

    Parameters
    ----------
    f : callable
        Function that receives a one-dimensional NumPy array and returns a
        finite real number.
    x : array-like of shape (n,)
        Non-empty point at which to estimate the gradient.
    h : float, default=1e-5
        Positive step size, used for every coordinate.

    Returns
    -------
    numpy.ndarray of shape (n,)
        Estimated partial derivative for each coordinate of ``x``.

    Raises
    ------
    TypeError
        If ``f`` is not callable, or if ``x``, ``h`` or a value returned by
        ``f`` is not real.
    ValueError
        If ``x`` is empty or not one-dimensional, if any number is not finite,
        if ``h`` is not positive, or if ``h`` is too small to move a coordinate
        in floating-point arithmetic.

    Notes
    -----
    ``f`` is evaluated ``2 * n`` times.

    Examples
    --------
    >>> from axiomml.foundations.calculus.derivatives import gradient
    >>> print(gradient(lambda p: p[0] ** 2 + 3 * p[1] ** 2, [2, -1]).round(4))
    [ 4. -6.]
    """
    if not callable(f):
        raise TypeError("f must be callable")

    try:
        point = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("x must contain real numbers") from exc
    if point.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if point.size == 0:
        raise ValueError("x must not be empty")
    if not np.isfinite(point).all():
        raise ValueError("x must contain only finite values")

    step = _finite_real(h, "h")
    if step <= 0:
        raise ValueError("h must be positive")

    result = np.empty_like(point)
    for index, coordinate in enumerate(point):
        value = float(coordinate)
        left = value - step
        right = value + step
        span = _span(left, right)

        left_point = point.copy()
        right_point = point.copy()
        left_point[index] = left
        right_point[index] = right

        left_value = _finite_real(f(left_point), "f(x)")
        right_value = _finite_real(f(right_point), "f(x)")
        result[index] = _finite_real((right_value - left_value) / span, "gradient")

    return result


def forward_difference(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """Approximate ``f'(x)`` by ``(f(x + h) - f(x)) / h``.

    Parameters
    ----------
    f : callable
        Function of one real number that returns a finite real number.
    x : float
        Point at which to estimate the derivative.
    h : float, default=1e-5
        Positive step size.

    Returns
    -------
    float
        Estimated first derivative.

    Raises
    ------
    TypeError
        If ``f`` is not callable, or if ``x``, ``h`` or a value returned by
        ``f`` is not a real number.
    ValueError
        If any of those numbers is not finite, if ``h`` is not positive, or if
        ``h`` is too small to move ``x`` in floating-point arithmetic.

    Notes
    -----
    The truncation error is O(h). Use this method when ``f`` cannot be evaluated
    to the left of ``x``.

    Examples
    --------
    >>> import math
    >>> from axiomml.foundations.calculus.derivatives import forward_difference
    >>> round(forward_difference(math.exp, 0.0), 4)
    1.0
    """
    x, h = _inputs(f, x, h)
    right = x + h
    span = _span(x, right)
    return _finite_real((_sample(f, right) - _sample(f, x)) / span, "derivative")


def backward_difference(
    f: Callable[[float], float], x: float, h: float = 1e-5
) -> float:
    """Approximate ``f'(x)`` by ``(f(x) - f(x - h)) / h``.

    Parameters
    ----------
    f : callable
        Function of one real number that returns a finite real number.
    x : float
        Point at which to estimate the derivative.
    h : float, default=1e-5
        Positive step size.

    Returns
    -------
    float
        Estimated first derivative.

    Raises
    ------
    TypeError
        If ``f`` is not callable, or if ``x``, ``h`` or a value returned by
        ``f`` is not a real number.
    ValueError
        If any of those numbers is not finite, if ``h`` is not positive, or if
        ``h`` is too small to move ``x`` in floating-point arithmetic.

    Notes
    -----
    The truncation error is O(h). Use this method when ``f`` cannot be evaluated
    to the right of ``x``.

    Examples
    --------
    >>> import math
    >>> from axiomml.foundations.calculus.derivatives import backward_difference
    >>> round(backward_difference(math.exp, 0.0), 4)
    1.0
    """
    x, h = _inputs(f, x, h)
    left = x - h
    span = _span(left, x)
    return _finite_real((_sample(f, x) - _sample(f, left)) / span, "derivative")


def central_difference(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """Approximate ``f'(x)`` by ``(f(x + h) - f(x - h)) / (2h)``.

    Parameters
    ----------
    f : callable
        Function of one real number that returns a finite real number.
    x : float
        Point at which to estimate the derivative.
    h : float, default=1e-5
        Positive step size.

    Returns
    -------
    float
        Estimated first derivative.

    Raises
    ------
    TypeError
        If ``f`` is not callable, or if ``x``, ``h`` or a value returned by
        ``f`` is not a real number.
    ValueError
        If any of those numbers is not finite, if ``h`` is not positive, or if
        ``h`` is too small to move ``x`` in floating-point arithmetic.

    Notes
    -----
    The truncation error is O(h²) for a smooth function, so this is usually more
    accurate than a one-sided difference with the same step.

    Examples
    --------
    >>> import math
    >>> from axiomml.foundations.calculus.derivatives import central_difference
    >>> round(central_difference(math.sin, 0.5), 6)
    0.877583
    """
    x, h = _inputs(f, x, h)
    left, right = x - h, x + h
    _span(left, x)
    _span(x, right)
    span = _span(left, right)
    return _finite_real((_sample(f, right) - _sample(f, left)) / span, "derivative")


def second_derivative(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """Approximate ``f''(x)`` by ``(f(x + h) - 2f(x) + f(x - h)) / h²``.

    Parameters
    ----------
    f : callable
        Function of one real number that returns a finite real number.
    x : float
        Point at which to estimate the derivative.
    h : float, default=1e-5
        Positive step size.

    Returns
    -------
    float
        Estimated second derivative.

    Raises
    ------
    TypeError
        If ``f`` is not callable, or if ``x``, ``h`` or a value returned by
        ``f`` is not a real number.
    ValueError
        If any of those numbers is not finite, if ``h`` is not positive, or if
        ``h`` is too small to move ``x`` in floating-point arithmetic.

    Notes
    -----
    The estimate is the difference between the two one-sided slopes, divided by
    half the full span. The truncation error is O(h²) for a smooth function, but
    rounding error grows quickly as ``h`` shrinks.

    Examples
    --------
    >>> from axiomml.foundations.calculus.derivatives import second_derivative
    >>> round(second_derivative(lambda x: x**2, 1.5), 3)
    2.0
    """
    x, h = _inputs(f, x, h)
    left, right = x - h, x + h
    left_span, right_span = _span(left, x), _span(x, right)
    half_span = _span(left, right) / 2
    center = _sample(f, x)
    slope_left = (center - _sample(f, left)) / left_span
    slope_right = (_sample(f, right) - center) / right_span
    return _finite_real((slope_right - slope_left) / half_span, "second derivative")
