# Learning path

This path covers everything currently implemented, in an order where each step
prepares for the next. For each step, read the page, run its examples, then look up
the functions in the API reference.

| Step | Topic | Read | Then you can |
| --- | --- | --- | --- |
| 1 | Vectors and matrices | [Linear algebra reference](api/linear_algebra.md) | Combine vectors and matrices, and measure lengths |
| 2 | Derivatives | [Numerical differentiation](guides/numerical_differentiation.md) | Estimate a slope and choose a step size |
| 3 | Gradient descent | [Gradient descent](guides/gradient_descent.md) | Minimize a function and choose a learning rate |
| 4 | Information theory | [Entropy and divergence](guides/information_theory.md) | Explain why cross-entropy is used as a loss |
| 5 | Regression | [Linear regression](guides/linear_regression.md) | Derive the least-squares solution |
| 6 | Classification | [Logistic regression](guides/logistic_regression.md) | Derive the gradient of the loss and train a classifier |
| 7 | Classification | [Decision trees](guides/decision_trees.md) | Compute an impurity gain by hand and limit overfitting |
| 8 | Clustering | [K-Means](guides/kmeans.md) | Explain why the algorithm converges and why its result can vary |

## Exercises

1. Compare the errors of `forward_difference` and `central_difference` for
   $\sin x$ at $x = 0.5$ as $h$ shrinks. Check your results against the table in the
   guide.
2. In the [getting started example](getting_started.md#minimize-a-function), find by experiment the largest step size that
   still converges. Then explain it: each step multiplies $y$ by $1 - 6\eta$, where
   $\eta$ is the step size.
3. Run `kmeans` on the same data with ten seeds and compare the inertia values.
4. Fit a decision tree to the XOR points `(0, 0)`, `(0, 1)`, `(1, 0)`, `(1, 1)`
   with labels `0, 1, 1, 0`. Explain why it predicts the same class for all four.
5. Fit `LinearRegression` to a few points, then minimize `mean_squared_error` for the
   same data with `gradient_descent`. Compare the weights.
6. Show numerically that `cross_entropy(p, q)` equals
   `entropy(p) + kl_divergence(p, q)` for distributions of your choice.
