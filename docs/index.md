# AxiomML documentation

![AxiomML banner: a gradient descent path descending a blue wireframe bowl](assets/banner.svg)

AxiomML is an educational Python library that implements machine learning methods
from their mathematical definitions. This documentation covers installation, the
theory behind each method, and the complete public interface.

| Section | Contents |
| --- | --- |
| [Getting started](getting_started.md) | Installation and a first example |
| [Project overview](project_overview.md) | Aims, scope and current status |
| [Learning path](learning_roadmap.md) | Suggested reading order, with exercises |
| [Numerical differentiation](guides/numerical_differentiation.md) | Finite differences, error analysis and step size |
| [Entropy and divergence](guides/information_theory.md) | Entropy, cross-entropy and KL divergence |
| [Gradient descent](guides/gradient_descent.md) | Update rule and learning rate |
| [Linear regression](guides/linear_regression.md) | Least squares and goodness of fit |
| [Logistic regression](guides/logistic_regression.md) | Probabilities, loss and training |
| [Decision trees](guides/decision_trees.md) | Impurity, split selection and stopping rules |
| [K-Means](guides/kmeans.md) | Objective, algorithm and convergence |
| [API reference](api/index.md) | Every public function and class |
| [Architecture](architecture.md) | Package layout and conventions |
| [Contributing](contributing.md) | Workflow and standards |

## Example

```python
from axiomml.machine_learning.classification import DecisionTreeClassifier

X = [[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [6.0, 9.0]]
y = [0, 0, 1, 1]

tree = DecisionTreeClassifier(max_depth=3).fit(X, y)
print(tree.predict([[1.1, 1.5], [7.0, 8.2]]))  # [0 1]
```

```{toctree}
:caption: Introduction
:hidden:

getting_started
project_overview
learning_roadmap
```

```{toctree}
:caption: Guides
:hidden:

guides/numerical_differentiation
guides/information_theory
guides/gradient_descent
guides/linear_regression
guides/logistic_regression
guides/decision_trees
guides/kmeans
```

```{toctree}
:caption: Reference
:hidden:

api/index
```

```{toctree}
:caption: Development
:hidden:

architecture
contributing
```
