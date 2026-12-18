import numpy as np


def _as_feature_matrix(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X must contain only finite numeric values.")
    return arr


def _validate_cluster_count(k: int, n_samples: int) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > n_samples:
        raise ValueError("k cannot be greater than the number of samples in X.")


def _validate_labels(labels: np.ndarray, n_samples: int, k: int) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError("labels must be a 1D array with one label per sample.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("labels must contain integer cluster indices.")
    if np.any(arr < 0) or np.any(arr >= k):
        raise ValueError("labels must contain cluster indices in [0, k).")
    return arr


def _validate_inputs(X: np.ndarray, k: int, max_iter: int, tol: float) -> np.ndarray:
    arr = _as_feature_matrix(X)
    _validate_cluster_count(k, arr.shape[0])
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(
        tol, (int, float, np.integer, np.floating)
    ):
        raise TypeError("tol must be a real number.")
    if tol < 0 or not np.isfinite(tol):
        raise ValueError("tol must be a non-negative finite number.")
    return arr


def initialize_centroids(
    X: np.ndarray, k: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Select k initial centroids from X using a reproducible random generator."""
    arr = _as_feature_matrix(X)
    _validate_cluster_count(k, arr.shape[0])
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    indices = rng.choice(arr.shape[0], size=k, replace=False)
    return arr[indices].copy()


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign each sample in X to the index of the nearest centroid."""
    arr = _as_feature_matrix(X)
    centers = _as_feature_matrix(centroids)
    if centers.shape[1] != arr.shape[1]:
        raise ValueError("X and centroids must have the same number of features.")
    diffs = arr[:, np.newaxis, :] - centers[np.newaxis, :, :]
    sq_distances = np.sum(diffs**2, axis=2)
    return np.argmin(sq_distances, axis=1)


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Recompute cluster centroids as means, handling empty clusters."""
    arr = _as_feature_matrix(X)
    _validate_cluster_count(k, arr.shape[0])
    cluster_labels = _validate_labels(labels, arr.shape[0], k)
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator or None.")
    generator = rng if rng is not None else np.random.default_rng()
    n_features = arr.shape[1]
    new_centroids = np.zeros((k, n_features), dtype=float)

    for cluster_idx in range(k):
        mask = cluster_labels == cluster_idx
        if np.any(mask):
            new_centroids[cluster_idx] = arr[mask].mean(axis=0)
        else:
            random_idx = generator.integers(0, arr.shape[0])
            new_centroids[cluster_idx] = arr[random_idx]

    return new_centroids


def calculate_inertia(
    X: np.ndarray, labels: np.ndarray, centroids: np.ndarray
) -> float:
    """Calculate within-cluster sum of squared distances (inertia)."""
    arr = _as_feature_matrix(X)
    centers = _as_feature_matrix(centroids)
    if centers.shape[1] != arr.shape[1]:
        raise ValueError("X and centroids must have the same number of features.")
    cluster_labels = _validate_labels(labels, arr.shape[0], centers.shape[0])
    assigned_centroids = centers[cluster_labels]
    return float(np.sum((arr - assigned_centroids) ** 2))


def kmeans(
    X: np.ndarray,
    k: int,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run K-Means clustering from scratch and return (centroids, labels, inertia)."""
    arr = _validate_inputs(X, k, max_iter, tol)
    rng = np.random.default_rng(random_state)
    centroids = initialize_centroids(arr, k, random_state=rng)
    labels = assign_clusters(arr, centroids)

    for _ in range(max_iter):
        new_centroids = update_centroids(arr, labels, k, rng=rng)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        labels = assign_clusters(arr, centroids)
        if shift <= tol:
            break

    inertia = calculate_inertia(arr, labels, centroids)
    return centroids, labels, inertia
