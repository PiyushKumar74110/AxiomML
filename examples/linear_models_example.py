"""Fit linear and logistic regression to small made-up datasets."""

from axiomml.machine_learning.classification import LogisticRegression
from axiomml.machine_learning.loss_functions import (
    binary_cross_entropy,
    mean_squared_error,
)
from axiomml.machine_learning.regression import LinearRegression


def main() -> None:
    hours = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]

    scores = [52.0, 55.0, 61.0, 64.0, 70.0, 73.0]
    line = LinearRegression().fit(hours, scores)
    print("Linear regression")
    print(f"  score = {line.coef_[0]:.2f} * hours + {line.intercept_:.2f}")
    print(f"  R²: {line.score(hours, scores):.3f}")
    print(f"  MSE: {mean_squared_error(scores, line.predict(hours)):.3f}")

    passed = [0, 0, 1, 0, 1, 1]
    classifier = LogisticRegression(max_iter=10_000).fit(hours, passed)
    probabilities = classifier.predict_proba(hours)[:, 1]
    print("Logistic regression")
    print("  P(pass):", probabilities.round(2))
    print(f"  Accuracy: {classifier.score(hours, passed):.3f}")
    print(f"  Log loss: {binary_cross_entropy(passed, probabilities):.3f}")
    print(f"  Steps taken: {classifier.n_iter_}")


if __name__ == "__main__":
    main()
