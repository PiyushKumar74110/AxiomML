import numpy as np
import pytest

from axiomml.machine_learning.clustering import (
    assign_clusters,
    calculate_inertia,
    initialize_centroids,
    kmeans,
    update_centroids,
)


def test_kmeans_two_clusters_and_reproducibility():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=-5.0, scale=0.3, size=(20, 2))
    cluster_b = rng.normal(loc=5.0, scale=0.3, size=(20, 2))
    X = np.vstack([cluster_a, cluster_b])

    centroids_1, labels_1, inertia_1 = kmeans(X, k=2, random_state=42)
    centroids_2, labels_2, inertia_2 = kmeans(X, k=2, random_state=42)

    assert centroids_1.shape == (2, 2)
    assert labels_1.shape == (40,)
    assert inertia_1 >= 0.0
    assert np.array_equal(labels_1, labels_2)
    assert np.allclose(centroids_1, centroids_2)
    assert np.isclose(inertia_1, inertia_2)

    # Points in cluster_a should share one label, and cluster_b another
    assert len(np.unique(labels_1[:20])) == 1
    assert len(np.unique(labels_1[20:])) == 1
    assert labels_1[0] != labels_1[20]


def test_helper_functions_and_empty_cluster_handling():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    centroids = initialize_centroids(X, k=2, random_state=123)
    labels = assign_clusters(X, centroids)
    inertia = calculate_inertia(X, labels, centroids)

    assert centroids.shape == (2, 2)
    assert labels.shape == (4,)
    assert inertia >= 0.0

    # Force cluster index 2 to have no assigned points to test empty-cluster fallback
    forced_labels = np.array([0, 0, 1, 1])
    updated = update_centroids(X, forced_labels, k=3, rng=np.random.default_rng(7))
    assert updated.shape == (3, 2)
    assert np.all(np.isfinite(updated))


@pytest.mark.parametrize(
    "X,k",
    [
        ([1.0, 2.0, 3.0], 2),          # 1D array
        ([[1.0, np.nan], [2.0, 3.0]], 1), # NaN value
        ([[1.0, 2.0], [3.0, 4.0]], 0),   # k <= 0
        ([[1.0, 2.0], [3.0, 4.0]], 5),   # k > n_samples
    ],
)
def test_kmeans_invalid_inputs(X, k):
    with pytest.raises(ValueError):
        kmeans(X, k=k)
