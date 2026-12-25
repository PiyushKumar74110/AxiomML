import numpy as np


def _validate_inputs(X: np.ndarray, k: int, max_iter: int, tol: float) -> np.ndarray:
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
    """Select k initial centroids from X using a reproducible random generator."""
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
    """Assign each sample in X to the index of the nearest centroid."""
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
    """Recompute cluster centroids as means, handling empty clusters."""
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
    """Calculate within-cluster sum of squared distances (inertia)."""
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
    """Run K-Means clustering and return (centroids, labels, inertia)."""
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
