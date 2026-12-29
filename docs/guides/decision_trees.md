# Decision trees

![Blue rectangles learned by a decision tree approximate a wavy class boundary](../assets/tree.svg)

A decision tree classifies a sample by asking a series of questions of the form
"is feature $j$ at most $t$?" Each question cuts the data in two with a straight,
axis-aligned line, so a curved boundary becomes a staircase.

## Measuring impurity

A node is pure when all its samples share a class. If $p_k$ is the fraction of
samples in class $k$, the two supported measures are

$$\text{Gini}(y) = 1 - \sum_k p_k^2
\qquad
H(y) = -\sum_k p_k \log_2 p_k$$

Both are zero for a pure node and largest when the classes are evenly mixed.

## Choosing a split

A split sends $n_L$ of the $n$ samples left and $n_R$ right. Its gain is the
impurity it removes:

$$\text{Gain} = I(y) - \frac{n_L}{n} I(y_L) - \frac{n_R}{n} I(y_R)$$

The tree tries the midpoint between every pair of neighbouring distinct values of
every feature, and keeps the split with the largest gain.

Take feature values 1.0, 1.5, 5.0 and 6.0 with classes 0, 0, 1 and 1. The parent
has Gini impurity $1 - (0.5^2 + 0.5^2) = 0.5$. Splitting at 3.25 makes both
children pure, so the gain is the full 0.5.

## Stopping rules

A node becomes a leaf, predicting its most common class, when any of these holds:

- all its samples belong to one class
- it is at `max_depth`
- it has fewer than `min_samples_split` samples
- no split has a positive gain

The last rule has a consequence. The search only looks one split ahead, so it can
stop on a pattern such as XOR, where no single split helps but two together would.

## Usage

```python
from axiomml.machine_learning.classification import DecisionTreeClassifier

X = [[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [6.0, 9.0]]
y = [0, 0, 1, 1]

tree = DecisionTreeClassifier(criterion="entropy", max_depth=3).fit(X, y)
print(tree.predict([[1.1, 1.5], [7.0, 8.2]]))  # [0 1]
```

An unlimited tree can memorize its training data. Lower `max_depth` or raise
`min_samples_split` to keep it simpler, and judge it on data it has not seen.

See the [classification reference](../api/classification.md) for every option.

## References

- L. Breiman, J. Friedman, R. Olshen and C. Stone, *Classification and Regression
  Trees*, Wadsworth, 1984.
- J. R. Quinlan, "Induction of decision trees", *Machine Learning* 1, 81–106, 1986.
  [doi:10.1007/BF00116251](https://doi.org/10.1007/BF00116251)
