# Architecture

This page describes how the library is organized and the conventions its modules
follow.

## Package layout

```text
src/axiomml/
├── foundations/
│   ├── linear_algebra/      vectors.py, matrix.py
│   ├── calculus/            derivatives.py
│   └── probability/
├── information_theory/      measures.py
├── optimization/
│   └── gradient_descent/    batch.py
├── machine_learning/
│   ├── classification/      decision_tree.py, logistic_regression.py
│   ├── clustering/          kmeans.py
│   ├── regression/          linear_regression.py
│   └── loss_functions/      losses.py
└── deep_learning/
    ├── neural_networks/
    ├── backpropagation/
    └── attention/
```

Directories shown without a file are placeholders. Modules are
kept independent so that each can be read on its own. The exception is logistic
regression, which is trained with the library's own gradient descent. The linear models
also share input checks, in `machine_learning/_validation.py`.

## Interfaces

**Functions** are used where a method is a single computation, as in linear
algebra, calculus, information theory, loss functions, gradient descent and K-Means.
K-Means also exposes its individual steps.

**Classes** are used where a model keeps what it has learned.
{py:class}`~axiomml.machine_learning.classification.DecisionTreeClassifier`,
{py:class}`~axiomml.machine_learning.classification.LogisticRegression` and
{py:class}`~axiomml.machine_learning.regression.LinearRegression` all provide `fit`,
`predict` and `score`. Attributes learned from data end with an
underscore, such as `classes_`.

Most packages export their public names, so import from the package:

```python
from axiomml.machine_learning.clustering import kmeans
```

The linear algebra and calculus packages do not. Import from the module, because `vectors` and
`matrix` both define `scalar_multiply`:

```python
from axiomml.foundations.linear_algebra.vectors import scalar_multiply
```

## Conventions

| Topic | Convention |
| --- | --- |
| Input | Array-like values are accepted, including nested lists |
| Output | NumPy arrays, except that matrix functions return nested lists |
| Data layout | `X` has shape `(n_samples, n_features)` |
| Invalid values | Raise `ValueError` |
| Invalid types | Raise `TypeError` in the calculus module and for a gradient that is not callable; otherwise `ValueError` |
| Use before fitting | Raises `RuntimeError` |
| Randomness | Controlled by `random_state`; an integer gives repeatable results |

## Tests

The `tests/` directory follows the package layout. The examples in docstrings can
be run as tests too:

```bash
python -m pytest --doctest-modules tests src
```
