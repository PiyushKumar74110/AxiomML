import numpy as np
import pytest

from axiomml.foundations.linear_algebra.matrix import (
    add_matrix,
    multiply_matrix,
    scalar_multiply,
    sub_matrix,
    transpose,
)


def test_add_matrix():
    """Test element-wise addition of two matrices."""

    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])

    result = add_matrix(A, B)

    np.testing.assert_array_equal(
        result, np.array([[10, 10, 10], [10, 10, 10], [10, 10, 10]])
    )


def test_sub_matrix():
    """Test element-wise subtraction of two matrices."""

    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])

    result = sub_matrix(A, B)

    np.testing.assert_array_equal(
        result, np.array([[-8, -6, -4], [-2, 0, 2], [4, 6, 8]])
    )


def test_scalar_multiply():
    """Test scalar multiplication of a matrix."""
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    result = scalar_multiply(scalar=2, A=A)

    np.testing.assert_array_equal(result, [[2, 4, 6], [8, 10, 12], [14, 16, 18]])


def test_transpose():
    A = [[1, 2, 3], [4, 5, 6]]
    assert transpose(A) == [[1, 4], [2, 5], [3, 6]]
    assert transpose(transpose(A)) == A


def test_multiply_matrix_matches_numpy():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 3)), rng.normal(size=(3, 4))
    np.testing.assert_allclose(multiply_matrix(A, B), A @ B)


def test_multiply_matrix_rejects_incompatible_shapes():
    with pytest.raises(ValueError):
        multiply_matrix([[1, 2]], [[1, 2]])
