"""Cluster two well-separated groups of points with K-Means."""

import numpy as np

from axiomml.machine_learning.clustering import kmeans


def main() -> None:
    X = np.array([[1.0, 2.0], [1.5, 1.8], [1.2, 0.8], [8.0, 8.5], [9.0, 9.0]])

    centroids, labels, inertia = kmeans(X, k=2, random_state=42)

    print("Centroids:")
    print(centroids)
    print("Labels:", labels)
    print(f"Inertia: {inertia:.3f}")


if __name__ == "__main__":
    main()
