# Gradient descent

![A gradient descent path descending a blue wireframe bowl](../assets/banner.svg)

Gradient descent minimizes a function by following its slope downhill. It is the
training method behind many models, including
[logistic regression](logistic_regression.md).

## The update rule

The gradient $\nabla f(x)$ points in the direction of steepest increase, so each step
moves the opposite way:

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

The learning rate $\eta$ sets the size of the step. The search stops when
$\lVert \nabla f(x_t) \rVert$ is at most `tol`, or after `max_iter` steps.

## Choosing the learning rate

Consider $f(x) = \frac{a}{2} x^2$ with $a > 0$. Its gradient is $ax$, so

$$x_{t+1} = (1 - \eta a) x_t$$

The value shrinks only if $|1 - \eta a| < 1$, which means $0 < \eta < 2/a$. There are
three cases:

| Learning rate | Behaviour |
| --- | --- |
| $0 < \eta \le 1/a$ | Approaches the minimum from one side |
| $1/a < \eta < 2/a$ | Overshoots, but still converges |
| $\eta > 2/a$ | Diverges |

A function that curves more in one direction than another is harder to minimize. The
steepest direction limits the learning rate, which slows progress along the others.
Putting features on similar scales reduces this problem.

## Usage

```python
from axiomml.optimization.gradient_descent import gradient_descent

x, path = gradient_descent(lambda x: 2 * (x - 3), [0.0], learning_rate=0.1)
print(x.round(4))  # [3.]
print(path[:3].ravel().round(2))  # [0.   0.6  1.08]
```

The second result holds every point visited, which is useful for plotting.

If the gradient is hard to derive, estimate it numerically:

```python
from axiomml.foundations.calculus.derivatives import gradient
from axiomml.optimization.gradient_descent import gradient_descent


def f(p):
    return p[0] ** 2 + 3 * p[1] ** 2


x, path = gradient_descent(lambda p: gradient(f, p), [2.5, 1.3])
print(abs(x).max() < 1e-5)  # True
```

## Limitations

- For a function that is not convex, the result can be a local minimum or a saddle
  point.
- The learning rate is fixed, so it has to suit the whole search.

See the [optimization reference](../api/optimization.md) for every option.

## References

- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press,
  2004, chapter 9.
