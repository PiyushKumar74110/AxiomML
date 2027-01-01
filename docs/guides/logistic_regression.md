# Logistic regression

![An S-shaped probability curve between two classes of points](../assets/logistic.svg)

Logistic regression is a classifier for two classes. It predicts a probability, not
just a label.

## The model

A weighted sum of the features can be any real number. The sigmoid function maps it to
a probability:

$$\sigma(z) = \frac{1}{1 + e^{-z}}
\qquad
P(y = 1 \mid x) = \sigma(w^\top x + b)$$

The predicted class changes where the probability is 0.5, which is where
$w^\top x + b = 0$. The boundary between the classes is therefore a straight line, or a
plane in higher dimensions.

## Training

The model minimizes the mean binary cross-entropy, where $p_i$ is the predicted
probability for sample $i$:

$$L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \right]$$

Because $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, most terms cancel and the gradient is
simple:

$$\nabla_w L = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i) x_i
\qquad
\frac{\partial L}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)$$

Setting these to zero has no closed-form solution, so AxiomML uses
[gradient descent](gradient_descent.md). The loss is convex, so there are no
misleading local minima.

## L2 regularization

If a line separates the classes perfectly, scaling up its weights and intercept
makes every prediction more confident without moving the boundary. The loss
keeps falling, so no finite weights minimize it.

Set `l2` to a positive value $\lambda$ to penalize large weights:

$$J(w, b) = L(w, b) + \frac{\lambda}{2} \sum_j w_j^2$$

Differentiating $\lambda w_j^2 / 2$ gives $\lambda w_j$. The penalty contains
no $b$, so the intercept gradient stays the same:

$$\nabla_w J = \frac{1}{n} X^\top (p - y) + \lambda w
\qquad
\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)$$

Only the data loss is averaged over samples. The penalty strength must be
finite and non-negative. The default `l2=0.0` recovers the original loss.

## Usage

```python
from axiomml.machine_learning.classification import LogisticRegression

X = [[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]]
y = ["no", "no", "yes", "no", "yes", "yes"]

model = LogisticRegression().fit(X, y)
print(model.predict([[-1.5], [1.5]]))  # ['no' 'yes']
print(model.predict_proba([[0.0]]).round(2))  # [[0.5 0.5]]
print(model.n_iter_ < model.max_iter)  # True: training converged
```

If `n_iter_` equals `max_iter`, training may have stopped early. Raise `max_iter`,
adjust `learning_rate`, or put the features on similar scales.

On separable data, compare the fitted weights at two penalty strengths:

```python
from axiomml.machine_learning.classification import LogisticRegression

X = [[-2.0], [-1.0], [1.0], [2.0]]
y = [0, 0, 1, 1]

for strength in (0.1, 1.0):
    model = LogisticRegression(l2=strength).fit(X, y)
    print(strength, model.coef_.round(3))
```

The weight drops from 1.457 to 0.472. Both models still classify all four
samples correctly.

## Limitations

- It supports two classes only.
- The boundary is linear. A [decision tree](decision_trees.md) can model other shapes.
- A large `l2` can require a smaller `learning_rate` for gradient descent to converge.

See the [classification reference](../api/classification.md) for the full interface.

## References

- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*,
  2nd ed., Springer, 2009, section 4.4.
