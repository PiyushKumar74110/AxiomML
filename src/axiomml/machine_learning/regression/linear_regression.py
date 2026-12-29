"""Linear regression by ordinary least squares."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .._validation import as_features, as_numeric_target


class LinearRegression:
    """Linear regression fitted by ordinary least squares.

    The model predicts ``X @ coef_ + intercept_`` and minimizes the sum of
    squared errors on the training data.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,) or None
        Weight of each feature; ``None`` before fitting.
    intercept_ : float or None
        Prediction when every feature is zero; ``None`` before fitting.

    Notes
    -----
    If the features are linearly dependent, many solutions fit equally well.
    The one with the shortest weight vector is used.

    Examples
    --------
    >>> from axiomml.machine_learning.regression import LinearRegression
    >>> model = LinearRegression().fit([[0], [1], [2]], [1, 3, 5])
    >>> print(model.coef_.round(4), round(model.intercept_, 4))
    [2.] 1.0
    >>> print(model.predict([[3]]).round(4))
    [7.]
    """

    def __init__(self) -> None:
        self.coef_: npt.NDArray[np.float64] | None = None
        self.intercept_: float | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> LinearRegression:
        """Find the weights and intercept that minimize the squared error.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        LinearRegression
            The fitted model itself, so calls can be chained.

        Raises
        ------
        ValueError
            If the inputs are empty, not finite, or have incompatible shapes.
        """
        X_arr = as_features(X)
        y_arr = as_numeric_target(y, X_arr.shape[0])

        # Centering removes the intercept from the problem. It is recovered below,
        # because the best-fit plane always passes through the mean of the data.
        X_mean, y_mean = X_arr.mean(axis=0), y_arr.mean()
        self.coef_ = np.linalg.lstsq(X_arr - X_mean, y_arr - y_mean, rcond=None)[0]
        self.intercept_ = float(y_mean - X_mean @ self.coef_)
        return self

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Predict target values.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("This LinearRegression instance is not fitted yet.")
        return as_features(X, self.coef_.size) @ self.coef_ + self.intercept_

    def score(self, X: npt.ArrayLike, y: npt.ArrayLike) -> float:
        """Return the coefficient of determination, R².

        A score of 1 is a perfect fit. A score of 0 is no better than always
        predicting the mean of ``y``, and a negative score is worse than that.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.
        y : array-like of shape (n_samples,)
            True values.

        Returns
        -------
        float
            R² of the predictions.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs are invalid, or if all values in ``y`` are equal, which
            leaves R² undefined.
        """
        predictions = self.predict(X)
        y_arr = as_numeric_target(y, predictions.shape[0])
        if np.all(y_arr == y_arr[0]):
            raise ValueError("R² is undefined when all values in y are equal.")
        residual = np.sum((y_arr - predictions) ** 2)
        total = np.sum((y_arr - y_arr.mean()) ** 2)
        return float(1 - residual / total)
