"""
Basic vector operations for AxiomML.

Vectors are represented as one-dimensional NumPy arrays.
"""

import numpy as np
import numpy.typing as npt


def create_vector(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Create a one-dimensional vector.

    Parameters
    ----------
    values : array-like of shape (n,)
        Values used to construct the vector.

    Returns
    -------
    numpy.ndarray of shape (n,)
        A one-dimensional vector of floating-point values.

    Raises
    ------
    ValueError
        If ``values`` is empty or not one-dimensional.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import create_vector
    >>> create_vector([2, 3])
    array([2., 3.])
    """
    vector = np.asarray(values, dtype=np.float64)

    if vector.ndim != 1:
        raise ValueError("A vector must be one-dimensional.")

    if vector.size == 0:
        raise ValueError("A vector cannot be empty.")

    return vector


def add_vectors(
    vector_a: npt.ArrayLike,
    vector_b: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Add two vectors element-wise.

    Parameters
    ----------
    vector_a : array-like of shape (n,)
        First vector.
    vector_b : array-like of shape (n,)
        Second vector, with the same length as ``vector_a``.

    Returns
    -------
    numpy.ndarray of shape (n,)
        Element-wise sum.

    Raises
    ------
    ValueError
        If either input is empty or not one-dimensional, or if their lengths
        differ.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import add_vectors
    >>> add_vectors([2, 3], [4, 5])
    array([6., 8.])
    """
    a = create_vector(vector_a)
    b = create_vector(vector_b)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return a + b


def subtract_vectors(
    vector_a: npt.ArrayLike,
    vector_b: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Subtract the second vector from the first.

    Parameters
    ----------
    vector_a : array-like of shape (n,)
        Vector to subtract from.
    vector_b : array-like of shape (n,)
        Vector to subtract, with the same length as ``vector_a``.

    Returns
    -------
    numpy.ndarray of shape (n,)
        Element-wise difference ``vector_a - vector_b``.

    Raises
    ------
    ValueError
        If either input is empty or not one-dimensional, or if their lengths
        differ.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import subtract_vectors
    >>> subtract_vectors([2, 3], [4, 5])
    array([-2., -2.])
    """
    a = create_vector(vector_a)
    b = create_vector(vector_b)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return a - b


def scalar_multiply(
    vector: npt.ArrayLike,
    scalar: float,
) -> npt.NDArray[np.float64]:
    """Multiply every element of a vector by a scalar.

    Parameters
    ----------
    vector : array-like of shape (n,)
        Vector to scale.
    scalar : float
        Factor applied to each element.

    Returns
    -------
    numpy.ndarray of shape (n,)
        Scaled vector.

    Raises
    ------
    ValueError
        If ``vector`` is empty or not one-dimensional.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import scalar_multiply
    >>> scalar_multiply([2, 3], 3)
    array([6., 9.])
    """
    v = create_vector(vector)
    return v * scalar


def dot_product(vector_a: npt.ArrayLike, vector_b: npt.ArrayLike) -> float:
    """Calculate the dot product, the sum of element-wise products.

    Parameters
    ----------
    vector_a : array-like of shape (n,)
        First vector.
    vector_b : array-like of shape (n,)
        Second vector, with the same length as ``vector_a``.

    Returns
    -------
    float
        Dot product. It is zero when the vectors are perpendicular.

    Raises
    ------
    ValueError
        If either input is empty or not one-dimensional, or if their lengths
        differ.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import dot_product
    >>> dot_product([1, 2, 3], [4, 5, 6])
    32.0
    """
    a = create_vector(vector_a)
    b = create_vector(vector_b)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return float(np.sum(a * b))


def vector_norm(vector: npt.ArrayLike) -> float:
    """Calculate the length (Euclidean norm) of a vector.

    Parameters
    ----------
    vector : array-like of shape (n,)
        Vector to measure.

    Returns
    -------
    float
        Square root of the sum of squared elements.

    Raises
    ------
    ValueError
        If ``vector`` is empty or not one-dimensional.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.vectors import vector_norm
    >>> vector_norm([3, 4])
    5.0
    """
    return float(np.sqrt(dot_product(vector, vector)))
