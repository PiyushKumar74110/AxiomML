"""Basic matrix operations for AxiomML.

A matrix is a non-empty sequence of rows of equal length, such as a list of
lists or a two-dimensional NumPy array. Results are returned as lists of lists.
"""

import math
from numbers import Integral, Real


def _validate_matrix(A, name="A"):
    """Validate that ``A`` is a non-empty rectangular matrix and copy its rows."""
    if isinstance(A, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty 2D matrix.")

    try:
        rows = []
        for row in A:
            if isinstance(row, (str, bytes)):
                raise ValueError(f"{name} must be a non-empty 2D matrix.")
            rows.append(list(row))
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-empty 2D matrix.") from exc

    if not rows or not rows[0]:
        raise ValueError(f"{name} cannot be empty.")

    n_cols = len(rows[0])
    if any(len(row) != n_cols for row in rows):
        raise ValueError(f"{name} must have rows of equal length.")

    return rows


def _as_square_float_matrix(A, name="A"):
    """Validate a square matrix of finite real numbers and return it as floats."""
    rows = _validate_matrix(A, name)
    n = len(rows)
    if len(rows[0]) != n:
        raise ValueError(f"{name} must be a square matrix.")

    result = []
    for row in rows:
        converted = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must contain only real numbers.")
            try:
                num = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must contain only finite values.") from exc
            if not math.isfinite(num):
                raise ValueError(f"{name} must contain only finite values.")
            converted.append(num)
        result.append(converted)

    return result


def add_matrix(A, B):
    """Add two matrices of the same dimensions.

    Parameters
    ----------
    A : sequence of sequences of numbers
        First matrix.
    B : sequence of sequences of numbers
        Second matrix, with the same dimensions as ``A``.

    Returns
    -------
    list of list
        Element-wise sum ``A + B``.

    Raises
    ------
    ValueError
        If ``A`` and ``B`` have different dimensions.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import add_matrix
    >>> add_matrix([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    [[6, 8], [10, 12]]
    """
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrices must have the same dimensions.")

    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def sub_matrix(A, B):
    """Subtract matrix ``B`` from matrix ``A``.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix to subtract from.
    B : sequence of sequences of numbers
        Matrix to subtract, with the same dimensions as ``A``.

    Returns
    -------
    list of list
        Element-wise difference ``A - B``.

    Raises
    ------
    ValueError
        If ``A`` and ``B`` have different dimensions.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import sub_matrix
    >>> sub_matrix([[5, 6], [7, 8]], [[1, 2], [3, 4]])
    [[4, 4], [4, 4]]
    """
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrices must have the same dimensions.")

    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def scalar_multiply(A, scalar):
    """Multiply every element of a matrix by a scalar.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix to scale.
    scalar : number
        Factor applied to each element.

    Returns
    -------
    list of list
        Scaled matrix.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import scalar_multiply
    >>> scalar_multiply([[1, 2], [3, 4]], 2)
    [[2, 4], [6, 8]]
    """
    return [[element * scalar for element in row] for row in A]


def transpose(A):
    """Swap the rows and columns of a matrix.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix of shape (m, n).

    Returns
    -------
    list of list
        Matrix of shape (n, m).

    Raises
    ------
    ValueError
        If ``A`` is empty, not two-dimensional, or has rows of unequal length.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import transpose
    >>> transpose([[1, 2, 3], [4, 5, 6]])
    [[1, 4], [2, 5], [3, 6]]
    """
    rows = _validate_matrix(A)
    return [[row[j] for row in rows] for j in range(len(rows[0]))]


def transpose_matrix(A):
    """Return the transpose of a matrix.

    Alias for :func:`transpose`.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix of shape (m, n).

    Returns
    -------
    list of list
        Matrix of shape (n, m).

    Raises
    ------
    ValueError
        If ``A`` is empty, not two-dimensional, or has rows of unequal length.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import transpose_matrix
    >>> transpose_matrix([[1, 2, 3], [4, 5, 6]])
    [[1, 4], [2, 5], [3, 6]]
    """
    return transpose(A)


def multiply_matrix(A, B):
    """Multiply two matrices.

    Each element of the result is the dot product of a row of ``A`` and a column
    of ``B``.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix of shape (m, n).
    B : sequence of sequences of numbers
        Matrix of shape (n, p).

    Returns
    -------
    list of list
        Matrix product of shape (m, p).

    Raises
    ------
    ValueError
        If either input is empty, not two-dimensional, has rows of unequal
        length, or if the number of columns in ``A`` differs from the number of
        rows in ``B``.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import multiply_matrix
    >>> multiply_matrix([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    [[19, 22], [43, 50]]
    """
    rows_a = _validate_matrix(A, "A")
    rows_b = _validate_matrix(B, "B")
    if len(rows_a[0]) != len(rows_b):
        raise ValueError("Columns of A must match rows of B.")

    return [
        [
            sum(rows_a[i][k] * rows_b[k][j] for k in range(len(rows_b)))
            for j in range(len(rows_b[0]))
        ]
        for i in range(len(rows_a))
    ]


def matrix_multiply(A, B):
    """Multiply two matrices.

    Alias for :func:`multiply_matrix`.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Matrix of shape (m, n).
    B : sequence of sequences of numbers
        Matrix of shape (n, p).

    Returns
    -------
    list of list
        Matrix product of shape (m, p).

    Raises
    ------
    ValueError
        If either input is empty, not two-dimensional, has rows of unequal
        length, or if the number of columns in ``A`` differs from the number of
        rows in ``B``.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import matrix_multiply
    >>> matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    [[19, 22], [43, 50]]
    """
    return multiply_matrix(A, B)


def identity_matrix(n):
    """Create an ``n x n`` identity matrix.

    Parameters
    ----------
    n : int
        Positive integer giving the number of rows and columns.

    Returns
    -------
    list of list
        Square matrix with ``1`` on the main diagonal and ``0`` elsewhere.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import identity_matrix
    >>> identity_matrix(3)
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer.")

    size = int(n)
    return [[1 if i == j else 0 for j in range(size)] for i in range(size)]


def determinant(A):
    """Compute the determinant of a square matrix.

    Uses Gaussian elimination with partial pivoting to reduce the matrix to
    upper triangular form, then multiplies the diagonal entries while tracking
    row-swap signs.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Square matrix of shape (n, n).

    Returns
    -------
    float
        Determinant of ``A``.

    Raises
    ------
    ValueError
        If ``A`` is empty, ragged, non-square, or contains non-real or
        non-finite values.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import determinant
    >>> determinant([[1, 2], [3, 4]])
    -2.0
    """
    work = _as_square_float_matrix(A)
    n = len(work)
    det = 1.0

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(work[row][col]))
        pivot_value = work[pivot][col]
        if pivot_value == 0.0:
            return 0.0

        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det

        det *= pivot_value
        for row in range(col + 1, n):
            factor = work[row][col] / pivot_value
            for k in range(col + 1, n):
                work[row][k] -= factor * work[col][k]

    return 0.0 if det == 0.0 else det


def inverse_matrix(A):
    """Compute the inverse of an invertible square matrix.

    Uses Gauss-Jordan elimination with partial pivoting on the augmented matrix
    ``[A | I]``.

    Parameters
    ----------
    A : sequence of sequences of numbers
        Invertible square matrix of shape (n, n).

    Returns
    -------
    list of list of float
        Inverse matrix ``A⁻¹`` such that ``A @ A⁻¹ = I``.

    Raises
    ------
    ValueError
        If ``A`` is empty, ragged, non-square, singular, or contains non-real
        or non-finite values.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import inverse_matrix
    >>> inverse_matrix([[2, 0], [0, 4]])
    [[0.5, 0.0], [0.0, 0.25]]
    """
    matrix = _as_square_float_matrix(A)
    n = len(matrix)
    scale = max(abs(value) for row in matrix for value in row)
    if scale == 0.0:
        raise ValueError("Matrix is singular and cannot be inverted.")

    tol = 1e-12 * scale
    aug = [
        row + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)
    ]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        pivot_value = aug[pivot][col]
        if abs(pivot_value) <= tol:
            raise ValueError("Matrix is singular and cannot be inverted.")

        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        aug[col][col] = 1.0
        for k in range(col + 1, 2 * n):
            aug[col][k] /= pivot_value

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            aug[row][col] = 0.0
            for k in range(col + 1, 2 * n):
                aug[row][k] -= factor * aug[col][k]

    return [[0.0 if val == 0.0 else val for val in row[n:]] for row in aug]
