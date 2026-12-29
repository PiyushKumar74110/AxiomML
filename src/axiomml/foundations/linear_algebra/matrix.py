"""Basic matrix operations for AxiomML.

A matrix is a non-empty sequence of rows of equal length, such as a list of
lists or a two-dimensional NumPy array. Results are returned as lists of lists.
Dimensions are read from the first row; uneven rows are not detected.
"""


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

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import transpose
    >>> transpose([[1, 2, 3], [4, 5, 6]])
    [[1, 4], [2, 5], [3, 6]]
    """
    return [[row[j] for row in A] for j in range(len(A[0]))]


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
        If the number of columns in ``A`` differs from the number of rows in
        ``B``.

    Examples
    --------
    >>> from axiomml.foundations.linear_algebra.matrix import multiply_matrix
    >>> multiply_matrix([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    [[19, 22], [43, 50]]
    """
    if len(A[0]) != len(B):
        raise ValueError("Columns of A must match rows of B.")

    return [
        [sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
        for i in range(len(A))
    ]
