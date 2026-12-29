# Linear regression

![A fitted line with a vertical line showing the error at each point](../assets/regression.svg)

Linear regression predicts a number as a weighted sum of features:

$$\hat{y} = w^\top x + b$$

## Least squares

The weights minimize the sum of squared errors over $n$ samples:

$$\min_{w, b} \sum_{i=1}^{n} (y_i - w^\top x_i - b)^2$$

Setting the derivative with respect to $b$ to zero gives $b = \bar{y} - w^\top \bar{x}$.
The best fit therefore passes through the mean of the data, and the intercept can be
removed by subtracting the means. Write $\tilde{X}$ and $\tilde{y}$ for the centered
data. Setting the derivative with respect to $w$ to zero gives the normal equations:

$$\tilde{X}^\top \tilde{X} w = \tilde{X}^\top \tilde{y}$$

AxiomML solves the least-squares problem with NumPy's `lstsq` instead of inverting
$\tilde{X}^\top \tilde{X}$. This is more accurate, and it still works when features
are linearly dependent.

## Measuring the fit

`score` returns the coefficient of determination:

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

A value of 1 is a perfect fit, and 0 is no better than always predicting the mean. On
new data it can be negative.

The [loss functions](../api/loss_functions.md) give the error directly. Mean squared
error emphasizes large errors. Mean absolute error is in the units of the target and
is less affected by outliers.

## Usage

```python
from axiomml.machine_learning.loss_functions import mean_squared_error
from axiomml.machine_learning.regression import LinearRegression

X = [[1.0], [2.0], [3.0], [4.0]]
y = [3.1, 4.9, 7.2, 8.8]

model = LinearRegression().fit(X, y)
print(model.coef_.round(2), round(model.intercept_, 2))  # [1.94] 1.15
print(round(mean_squared_error(y, model.predict(X)), 3))  # 0.02
```

## Limitations

- It captures only linear relationships between the features and the target.
- Squared errors make the fit sensitive to outliers.
- There is no regularization, so many features and few samples lead to overfitting.

See the [regression reference](../api/regression.md) for the full interface.

## References

- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*,
  2nd ed., Springer, 2009, chapter 3.
