# Getting started

## Requirements

AxiomML needs Python 3.11 or newer. NumPy, SciPy and Matplotlib are installed with
it.

## Installation

Clone the repository:

```bash
git clone https://github.com/PiyushKumar74110/AxiomML.git
cd AxiomML
```

Then create an environment and install AxiomML with either tool.

### With uv

```bash
uv venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
uv pip install -e .
```

See the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/)
to install uv itself.

### With pip

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -e .
```

## Verify the installation

```bash
python examples/kmeans_example.py
```

The script prints two centroids, a label for each of five points, and the inertia.

## Minimize a function

Gradient descent finds a minimum by repeatedly stepping against the gradient:

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

The example below minimizes $f(x, y) = x^2 + 3y^2$, whose minimum is at the origin.
The gradient is estimated numerically, so no derivative has to be worked out by hand.

```python
import numpy as np

from axiomml.foundations.calculus.derivatives import gradient


def f(p):
    return p[0] ** 2 + 3 * p[1] ** 2


point = np.array([2.5, 1.3])
step_size = 0.28

for _ in range(12):
    point = point - step_size * gradient(f, point)

print(f(point) < 0.001)  # True
```

The step size $\eta$ controls the behaviour. At 0.1 the path approaches the minimum
without overshooting, at 0.28 it oscillates but converges, and at 0.34 it diverges. The
[gradient descent guide](guides/gradient_descent.md) explains why, and introduces the
built-in `gradient_descent` function.

## Next steps

- Follow the [learning path](learning_roadmap.md) for a suggested reading order.
- Train a first model with [linear regression](guides/linear_regression.md) or
  [decision trees](guides/decision_trees.md).
- Look up a function in the [API reference](api/index.md).
