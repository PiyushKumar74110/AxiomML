# K-Means

![Five starbursts, with every point joined to its cluster centre](../assets/clusters.svg)

K-Means divides unlabelled samples into $k$ groups. It looks for centroids
$\mu_1, \dots, \mu_k$ that minimize the inertia, the total squared distance from
each sample to its nearest centroid:

$$\sum_i \min_j \lVert x_i - \mu_j \rVert^2$$

## The algorithm

1. **Initialize.** Pick $k$ different samples as the starting centroids.
2. **Assign.** Give each sample to its nearest centroid.
3. **Update.** Move each centroid to the mean of its samples.
4. **Repeat** steps 2 and 3 until the centroids move by no more than `tol`, or
   `max_iter` is reached.

Assigning to the nearest centroid cannot increase the inertia. Neither can moving
to the mean, because the mean is the point with the smallest total squared
distance to a set of samples. So the inertia falls or stays level at each step.

The exception is a cluster that loses all its samples. AxiomML restarts it at a
randomly chosen sample.

## Usage

The result depends on where the centroids start, and can be a poor local optimum.
Try several seeds and keep the lowest inertia:

```python
from axiomml.machine_learning.clustering import kmeans

X = [[1.0, 2.0], [1.5, 1.8], [8.0, 8.5], [9.0, 9.0]]

runs = [kmeans(X, k=2, random_state=seed) for seed in range(10)]
centroids, labels, inertia = min(runs, key=lambda run: run[2])
print(round(inertia, 3))  # 0.77
```

## Limitations

- **Scale matters.** A feature with a large range dominates the distance, so put
  features on similar scales first.
- **The number of clusters must be chosen.** The lowest achievable inertia never rises as $k$ grows,
  so low inertia alone does not mean that $k$ is right.
- **Shape matters.** K-Means suits compact, similarly sized groups, not long or
  curved ones.

See the [clustering reference](../api/clustering.md) for the full function and its
individual steps.

## References

- S. P. Lloyd, "Least squares quantization in PCM", *IEEE Transactions on
  Information Theory* 28(2), 129–137, 1982.
  [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)
