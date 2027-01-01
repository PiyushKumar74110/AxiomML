"""Binary logistic regression trained with gradient descent."""

from __future__ import annotations

from numbers import Real

import numpy as np
import numpy.typing as npt

from axiomml.optimization.gradient_descent import gradient_descent

from .._validation import as_features, check_target_length


def sigmoid(z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Map real numbers to the range from 0 to 1 with ``1 / (1 + exp(-z))``.

    Parameters
    ----------
    z : array-like
        Input values, of any shape.

    Returns
    -------
    numpy.ndarray
        Sigmoid of each value, with the same shape as ``z``.

    Notes
    -----
    The calculation uses logarithms so that large negative inputs do not
    overflow.

    Examples
    --------
    >>> from axiomml.machine_learning.classification import sigmoid
    >>> print(sigmoid([-2, 0, 2]).round(4))
    [0.1192 0.5    0.8808]
    """
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=np.float64)))


class LogisticRegression:
    """Binary classifier that models the probability of a class.

    The probability of the second class is ``sigmoid(X @ coef_ + intercept_)``.
    Gradient descent minimizes the mean binary cross-entropy plus an optional
    L2 penalty on the weights.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Positive step size for gradient descent.
    max_iter : int, default=1000
        Maximum number of gradient descent steps.
    tol : float, default=1e-4
        Gradient length that counts as converged.
    l2 : float, default=0.0
        Finite, non-negative penalty strength. Adds ``l2 * (w @ w) / 2`` to the
        loss, where ``w`` excludes the intercept. Zero disables regularization.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (2,) or None
        The two class labels in sorted order; ``None`` before fitting.
    coef_ : numpy.ndarray of shape (n_features,) or None
        Weight of each feature; ``None`` before fitting.
    intercept_ : float or None
        Constant term; ``None`` before fitting.
    n_iter_ : int or None
        Number of steps taken; ``None`` before fitting. If it equals
        ``max_iter``, training may have stopped before converging.

    Notes
    -----
    Put features on similar scales before fitting, or training can be slow.
    If a line separates the classes perfectly, use a positive ``l2`` to keep
    the weights from growing without bound.

    Invalid training settings raise ``ValueError`` when ``fit`` is called.

    Examples
    --------
    >>> from axiomml.machine_learning.classification import LogisticRegression
    >>> X = [[-2.0], [-1.0], [1.0], [2.0]]
    >>> model = LogisticRegression().fit(X, ["no", "no", "yes", "yes"])
    >>> print(model.predict([[-1.5], [1.5]]))
    ['no' 'yes']
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-4,
        l2: float = 0.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2

        self.classes_: np.ndarray | None = None
        self.coef_: npt.NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.n_iter_: int | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> LogisticRegression:
        """Learn the weights and intercept from training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples.
        y : array-like of shape (n_samples,)
            Class labels, with exactly two different values.

        Returns
        -------
        LogisticRegression
            The fitted classifier itself, so calls can be chained.

        Raises
        ------
        ValueError
            If the inputs or training settings are invalid, or if ``y`` does not
            contain exactly two classes.
        """
        X_arr = as_features(X)
        y_arr = np.asarray(y)
        check_target_length(y_arr, X_arr.shape[0])
        classes = np.unique(y_arr)
        if classes.size != 2:
            raise ValueError("y must contain exactly two classes.")

        if isinstance(self.l2, bool) or not isinstance(self.l2, Real):
            raise ValueError("l2 must be a real number.")
        try:
            l2 = float(self.l2)
        except OverflowError as exc:
            raise ValueError("l2 must be finite.") from exc
        if not np.isfinite(l2) or self.l2 < 0:
            raise ValueError("l2 must be a non-negative finite number.")

        target = (y_arr == classes[1]).astype(np.float64)
        # A column of ones lets the intercept be learned like any other weight.
        design = np.column_stack([X_arr, np.ones(X_arr.shape[0])])

        def loss_gradient(weights: np.ndarray) -> np.ndarray:
            gradient = design.T @ (sigmoid(design @ weights) - target) / target.size
            if l2 > 0:
                gradient[:-1] += l2 * weights[:-1]
            return gradient

        weights, path = gradient_descent(
            loss_gradient,
            np.zeros(design.shape[1]),
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.classes_ = classes
        self.coef_ = weights[:-1]
        self.intercept_ = float(weights[-1])
        self.n_iter_ = len(path) - 1
        return self

    def predict_proba(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Predict the probability of each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        numpy.ndarray of shape (n_samples, 2)
            Probabilities, with columns in the order of ``classes_``.

        Raises
        ------
        RuntimeError
            If the classifier has not been fitted.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("This LogisticRegression instance is not fitted yet.")
        z = as_features(X, self.coef_.size) @ self.coef_ + self.intercept_
        return np.column_stack([sigmoid(-z), sigmoid(z)])

    def predict(self, X: npt.ArrayLike) -> np.ndarray:
        """Predict the more probable class for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted class labels. A tie goes to the first class.

        Raises
        ------
        RuntimeError
            If the classifier has not been fitted.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def score(self, X: npt.ArrayLike, y: npt.ArrayLike) -> float:
        """Return the classification accuracy on ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.
        y : array-like of shape (n_samples,)
            True class labels.

        Returns
        -------
        float
            Fraction of samples predicted correctly, from 0 to 1.

        Raises
        ------
        RuntimeError
            If the classifier has not been fitted.
        ValueError
            If the inputs are invalid.
        """
        predictions = self.predict(X)
        y_arr = np.asarray(y)
        check_target_length(y_arr, predictions.shape[0])
        return float(np.mean(predictions == y_arr))
