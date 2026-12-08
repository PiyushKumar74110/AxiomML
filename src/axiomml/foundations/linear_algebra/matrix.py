"""Basic matrix operations for AxiomML."""


def add_matrix(A, B):
    """Add two matrices of the same dimensions."""
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrices must have the same dimensions.")

    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def sub_matrix(A, B):
    """Subtract matrix B from matrix A."""
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrices must have the same dimensions.")

    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def scalar_multiply(A, scalar):
    """Multiply a matrix by a scalar."""
    return [[element * scalar for element in row] for row in A]
