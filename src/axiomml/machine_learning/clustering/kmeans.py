"""K-Means clustering with Lloyd's algorithm.

:func:`kmeans` runs the full algorithm. The helper functions expose its
individual steps so that each one can be studied on its own.
"""

import numpy as np


def _validate_inputs(X: np.ndarray, k: int, max_iter: int, tol: float) -> np.ndarray:
    """Validate the arguments of :func:`kmeans` and return ``X`` as a float array."""
    try:
        arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain only numeric values.") from exc

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X must contain only finite numeric values.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > arr.shape[0]:
        raise ValueError("k cannot be greater than the number of samples in X.")
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer.")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or tol < 0
        or not np.isfinite(tol)
    ):
        raise ValueError("tol must be a non-negative finite number.")
    return arr


def initialize_centroids(
    X: np.ndarray, k: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Choose ``k`` different samples from ``X`` as the initial centroids.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Samples to choose from.
    k : int
        Number of centroids, from 1 to ``n_samples``.
    random_state : int, numpy.random.Generator or None, default=None
        Seed or generator. Pass an integer for reproducible results.

    Returns
    -------
    numpy.ndarray of shape (k, n_features)
        Copies of the chosen samples.

    Raises
    ------
    ValueError
        If ``X`` is not a non-empty 2D array, or if ``k`` is out of range.
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > arr.shape[0]:
        raise ValueError("k cannot be greater than the number of samples in X.")

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    indices = rng.choice(arr.shape[0], size=k, replace=False)
    return arr[indices].copy()


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign each sample to its nearest centroid.

    Distance is squared Euclidean. A tie goes to the centroid with the lowest index.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Samples to assign.
    centroids : array-like of shape (k, n_features)
        Cluster centers.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        Index of the nearest centroid for each sample.

    Raises
    ------
    ValueError
        If either input is empty or not 2D, or if their feature counts differ.

    Examples
    --------
    >>> from axiomml.machine_learning.clustering import assign_clusters
    >>> print(assign_clusters([[0, 0], [1, 0], [9, 9]], [[0, 0], [10, 10]]))
    [0 0 1]
    """
    X_arr = np.asarray(X, dtype=float)
    centroid_arr = np.asarray(centroids, dtype=float)
    if X_arr.ndim != 2 or centroid_arr.ndim != 2:
        raise ValueError("X and centroids must be 2D arrays.")
    if X_arr.shape[1] != centroid_arr.shape[1]:
        raise ValueError("X and centroids must have the same number of features.")
    if X_arr.shape[0] == 0 or centroid_arr.shape[0] == 0:
        raise ValueError("X and centroids must be non-empty.")

    diffs = X_arr[:, np.newaxis, :] - centroid_arr[np.newaxis, :, :]
    sq_distances = np.sum(diffs**2, axis=2)
    return np.argmin(sq_distances, axis=1)


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Move each centroid to the mean of its assigned samples.

    A cluster with no samples is given a randomly chosen sample from ``X`` as its
    new centroid.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Samples being clustered.
    labels : array-like of shape (n_samples,)
        Cluster index of each sample, from 0 to ``k - 1``.
    k : int
        Number of clusters.
    rng : numpy.random.Generator or None, default=None
        Generator used to refill empty clusters. ``None`` creates an unseeded
        one, so the result is not reproducible if a cluster is empty.

    Returns
    -------
    numpy.ndarray of shape (k, n_features)
        Updated centroids.

    Raises
    ------
    ValueError
        If the inputs have the wrong shape, ``k`` is not a positive integer, or
        a label is out of range.

    Examples
    --------
    >>> from axiomml.machine_learning.clustering import update_centroids
    >>> print(update_centroids([[0, 0], [2, 0], [9, 9]], [0, 0, 1], k=2))
    [[1. 0.]
     [9. 9.]]
    """
    X_arr = np.asarray(X, dtype=float)
    label_arr = np.asarray(labels)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if label_arr.ndim != 1 or label_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("labels must be a 1D array with the same length as X.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if np.any((label_arr < 0) | (label_arr >= k)):
        raise ValueError("labels contain an invalid cluster index.")

    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng()
    n_features = X_arr.shape[1]
    new_centroids = np.zeros((k, n_features), dtype=float)

    for cluster_idx in range(k):
        mask = label_arr == cluster_idx
        if np.any(mask):
            new_centroids[cluster_idx] = X_arr[mask].mean(axis=0)
        else:
            random_idx = generator.integers(0, X_arr.shape[0])
            new_centroids[cluster_idx] = X_arr[random_idx]

    return new_centroids


def calculate_inertia(
    X: np.ndarray, labels: np.ndarray, centroids: np.ndarray
) -> float:
    """Calculate the within-cluster sum of squared distances (inertia).

    Lower inertia means that samples lie closer to their centroids.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Clustered samples.
    labels : array-like of int, shape (n_samples,)
        Index of the centroid assigned to each sample.
    centroids : array-like of shape (k, n_features)
        Cluster centers.

    Returns
    -------
    float
        Sum of squared distances from each sample to its centroid.

    Raises
    ------
    ValueError
        If the inputs have incompatible shapes or a label is out of range.

    Examples
    --------
    >>> from axiomml.machine_learning.clustering import calculate_inertia
    >>> calculate_inertia([[0, 0], [2, 0]], [0, 0], [[1, 0]])
    2.0
    """
    X_arr = np.asarray(X, dtype=float)
    label_arr = np.asarray(labels)
    centroid_arr = np.asarray(centroids, dtype=float)
    if X_arr.ndim != 2 or label_arr.ndim != 1:
        raise ValueError("X must be 2D and labels must be 1D.")
    if X_arr.shape[0] != label_arr.shape[0]:
        raise ValueError("labels must have the same length as X.")
    if centroid_arr.ndim != 2 or centroid_arr.shape[1] != X_arr.shape[1]:
        raise ValueError("centroids must be 2D with the same feature count as X.")
    if np.any((label_arr < 0) | (label_arr >= centroid_arr.shape[0])):
        raise ValueError("labels contain an invalid cluster index.")

    assigned_centroids = centroid_arr[label_arr]
    return float(np.sum((X_arr - assigned_centroids) ** 2))


def kmeans(
    X: np.ndarray,
    k: int,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Group samples into ``k`` clusters.

    The algorithm alternates between assigning samples to their nearest centroid
    and moving each centroid to the mean of its samples. It stops when the
    centroids move by no more than ``tol``, or after ``max_iter`` iterations.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite numeric samples.
    k : int
        Number of clusters, from 1 to ``n_samples``.
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-4
        Largest total centroid movement (Frobenius norm) that counts as
        converged.
    random_state : int, numpy.random.Generator or None, default=None
        Seed or generator. Pass an integer for reproducible results.

    Returns
    -------
    centroids : numpy.ndarray of shape (k, n_features)
        Final cluster centers.
    labels : numpy.ndarray of shape (n_samples,)
        Cluster index of each sample.
    inertia : float
        Sum of squared distances from each sample to its centroid.

    Raises
    ------
    ValueError
        If ``X`` is not a non-empty 2D array of finite numbers, or if another
        argument is out of range.

    Notes
    -----
    The result depends on the initial centroids and may be a local optimum. Try
    several seeds and keep the result with the lowest inertia.

    Examples
    --------
    >>> from axiomml.machine_learning.clustering import kmeans
    >>> X = [[1.0, 2.0], [1.5, 1.8], [8.0, 8.5], [9.0, 9.0]]
    >>> centroids, labels, inertia = kmeans(X, k=2, random_state=42)
    >>> bool(labels[0] == labels[1] and labels[2] == labels[3])
    True
    >>> round(inertia, 3)
    0.77
    """
    arr = _validate_inputs(X, k, max_iter, tol)
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    centroids = initialize_centroids(arr, k, random_state=rng)
    labels = assign_clusters(arr, centroids)

    for _ in range(max_iter):
        new_centroids = update_centroids(arr, labels, k, rng=rng)
        shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        labels = assign_clusters(arr, centroids)
        if shift <= tol:
            break

    inertia = calculate_inertia(arr, labels, centroids)
    return centroids, labels, inertia
