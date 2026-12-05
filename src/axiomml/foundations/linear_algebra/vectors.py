"""
Basic vector operations for AxiomML.

Vectors are represented as one-dimensional NumPy arrays.
"""

import numpy as np
import numpy.typing as npt


def create_vector(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Create a one-dimensional vector.

    Parameters
    ----------
    values : array-like
        Values used to construct the vector.

    Returns
    -------
    numpy.ndarray
        A one-dimensional vector of floating-point values.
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
    """Add two vectors element-wise."""
    a = create_vector(vector_a)
    b = create_vector(vector_b)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return a + b


def subtract_vectors(
    vector_a: npt.ArrayLike,
    vector_b: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Subtract the second vector from the first."""
    a = create_vector(vector_a)
    b = create_vector(vector_b)

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return a - b


def scalar_multiply(
    vector: npt.ArrayLike,
    scalar: float,
) -> npt.NDArray[np.float64]:
    """Multiply every element of a vector by a scalar."""
    v = create_vector(vector)
    return v * scalar
