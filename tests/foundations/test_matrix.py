import numpy as np
import pytest

from axiomml.foundations.linear_algebra.matrix import (
    add_matrix,
    determinant,
    identity_matrix,
    inverse_matrix,
    matrix_multiply,
    multiply_matrix,
    scalar_multiply,
    sub_matrix,
    transpose,
    transpose_matrix,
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


def test_transpose_matrix():
    A = [[1, 2, 3], [4, 5, 6]]
    assert transpose_matrix(A) == [[1, 4], [2, 5], [3, 6]]
    assert transpose_matrix([[7]]) == [[7]]


@pytest.mark.parametrize("bad", [[], [[]], [1, 2, 3], [[1, 2], [3]], "ab", ["ab"]])
def test_transpose_rejects_invalid_matrix(bad):
    with pytest.raises(ValueError):
        transpose_matrix(bad)


def test_multiply_matrix_matches_numpy():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 3)), rng.normal(size=(3, 4))
    np.testing.assert_allclose(multiply_matrix(A, B), A @ B)
    np.testing.assert_allclose(matrix_multiply(A, B), A @ B)


def test_matrix_multiply_identity_and_1x1():
    A = [[2, -3], [4, 5]]
    assert matrix_multiply(A, identity_matrix(2)) == A
    assert matrix_multiply([[3]], [[7]]) == [[21]]


def test_multiply_matrix_rejects_incompatible_shapes():
    with pytest.raises(ValueError):
        multiply_matrix([[1, 2]], [[1, 2]])


@pytest.mark.parametrize("bad", [[], [[]], [1, 2], [[1, 2], [3]]])
def test_matrix_multiply_rejects_invalid_matrix(bad):
    with pytest.raises(ValueError):
        matrix_multiply(bad, [[1]])
    with pytest.raises(ValueError):
        matrix_multiply([[1]], bad)


def test_identity_matrix():
    assert identity_matrix(1) == [[1]]
    assert identity_matrix(3) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert identity_matrix(np.int64(2)) == [[1, 0], [0, 1]]


@pytest.mark.parametrize("n", [0, -2, 2.5, True, False, "3"])
def test_identity_matrix_rejects_invalid_size(n):
    with pytest.raises(ValueError):
        identity_matrix(n)


def test_determinant_known_and_random_matrices():
    assert determinant([[5]]) == pytest.approx(5.0)
    assert determinant([[1, 2], [3, 4]]) == pytest.approx(-2.0)
    assert determinant([[0, 1], [1, 0]]) == pytest.approx(-1.0)
    assert determinant([[1, 2], [2, 4]]) == pytest.approx(0.0)
    assert determinant([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert determinant([[1e-6, 0], [0, 1e-6]]) == pytest.approx(1e-12)

    rng = np.random.default_rng(1)
    for size in (2, 3, 5):
        A = rng.normal(size=(size, size))
        assert determinant(A) == pytest.approx(float(np.linalg.det(A)))


def test_determinant_does_not_mutate_input():
    A = [[0, 2], [3, 4]]
    determinant(A)
    assert A == [[0, 2], [3, 4]]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [[1, 2, 3], [4, 5, 6]],
        [[1, 2], [3]],
        [[1, float("nan")], [0, 1]],
        [[1, float("inf")], [0, 1]],
        [[True, 0], [0, 1]],
        [["a", 0], [0, 1]],
        [[np.bool_(True), 0], [0, 1]],
    ],
)
def test_determinant_rejects_invalid_matrix(bad):
    with pytest.raises(ValueError):
        determinant(bad)


def test_inverse_matrix_known_and_random_matrices():
    np.testing.assert_allclose(inverse_matrix([[4]]), [[0.25]])
    np.testing.assert_allclose(inverse_matrix([[0, 1], [1, 0]]), [[0, 1], [1, 0]])
    np.testing.assert_allclose(inverse_matrix(identity_matrix(3)), identity_matrix(3))
    np.testing.assert_allclose(
        inverse_matrix([[1e-8, 0], [0, 1e-8]]), [[1e8, 0], [0, 1e8]]
    )

    rng = np.random.default_rng(2)
    for size in (2, 3, 4):
        A = rng.normal(size=(size, size))
        inv = inverse_matrix(A)
        np.testing.assert_allclose(inv, np.linalg.inv(A), atol=1e-10)
        np.testing.assert_allclose(
            matrix_multiply(A, inv), identity_matrix(size), atol=1e-10
        )


def test_inverse_matrix_does_not_mutate_input():
    A = [[0, 2], [3, 4]]
    inverse_matrix(A)
    assert A == [[0, 2], [3, 4]]


@pytest.mark.parametrize(
    "singular",
    [
        [[0]],
        [[0, 0], [0, 0]],
        [[1, 2], [2, 4]],
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    ],
)
def test_inverse_matrix_rejects_singular_matrix(singular):
    with pytest.raises(ValueError, match="singular"):
        inverse_matrix(singular)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [[1, 2, 3], [4, 5, 6]],
        [[1, 2], [3]],
        [[1, float("nan")], [0, 1]],
        [[1, float("inf")], [0, 1]],
        [[True, 0], [0, 1]],
        [["a", 0], [0, 1]],
    ],
)
def test_inverse_matrix_rejects_invalid_matrix(bad):
    with pytest.raises(ValueError):
        inverse_matrix(bad)
