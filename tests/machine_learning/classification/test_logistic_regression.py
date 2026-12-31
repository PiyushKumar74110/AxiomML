import numpy as np
import pytest
from scipy.optimize import minimize

from axiomml.machine_learning.classification import LogisticRegression, sigmoid
from axiomml.machine_learning.loss_functions import binary_cross_entropy


def overlapping_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 1, (60, 2)), rng.normal(1, 1, (60, 2))])
    return X, np.repeat([0, 1], 60)


def test_sigmoid_is_correct_and_does_not_overflow():
    with np.errstate(over="raise"):
        np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
    assert sigmoid(2.0) == pytest.approx(1 / (1 + np.exp(-2)))


@pytest.mark.parametrize("l2", [0.0, 0.2])
def test_reaches_the_minimum_loss(l2):
    X, y = overlapping_data()
    model = LogisticRegression(learning_rate=0.5, max_iter=10_000, tol=1e-7, l2=l2)
    model.fit(X, y)

    def loss(params):
        w, b = params[:-1], params[-1]
        return binary_cross_entropy(y, sigmoid(X @ w + b)) + l2 * (w @ w) / 2

    best = minimize(loss, np.zeros(3))
    assert best.success
    assert model.n_iter_ < 10_000
    np.testing.assert_allclose([*model.coef_, model.intercept_], best.x, atol=1e-3)
    assert model.score(X, y) > 0.85


def test_l2_is_off_by_default():
    X, y = overlapping_data()
    default = LogisticRegression().fit(X, y)
    unpenalized = LogisticRegression(l2=0.0).fit(X, y)

    np.testing.assert_array_equal(default.coef_, unpenalized.coef_)
    assert default.intercept_ == unpenalized.intercept_
    assert default.n_iter_ == unpenalized.n_iter_


def test_l2_limits_weight_growth_on_separable_data():
    X = [[-2.0], [-1.0], [1.0], [2.0]]
    y = [0, 0, 1, 1]
    weak = LogisticRegression(l2=0.1, tol=1e-8).fit(X, y)
    strong = LogisticRegression(l2=1.0, tol=1e-8).fit(X, y)

    assert weak.n_iter_ < weak.max_iter
    assert strong.n_iter_ < strong.max_iter
    assert 0 < np.linalg.norm(strong.coef_) < np.linalg.norm(weak.coef_)


def test_l2_does_not_penalize_the_intercept():
    model = LogisticRegression(l2=1.0, tol=1e-8).fit(np.zeros((4, 1)), [0, 1, 1, 1])
    assert model.intercept_ == pytest.approx(np.log(3))


@pytest.mark.parametrize(
    "l2",
    [-1, np.inf, -np.inf, np.nan, True, "1", None, pytest.param(10**400, id="huge")],
)
def test_rejects_invalid_l2(l2):
    with pytest.raises(ValueError, match="l2"):
        LogisticRegression(l2=l2).fit([[0.0], [1.0]], [0, 1])


def test_probabilities_and_string_labels():
    X, y = overlapping_data()
    labels = np.where(y == 1, "spam", "ham")
    model = LogisticRegression().fit(X, labels)
    probabilities = model.predict_proba(X)

    assert list(model.classes_) == ["ham", "spam"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(
        model.predict(X) == "spam", probabilities[:, 1] > probabilities[:, 0]
    )


@pytest.mark.parametrize("y", [[0, 0, 0], [0, 1, 2], [0, 1]])
def test_rejects_invalid_labels(y):
    with pytest.raises(ValueError):
        LogisticRegression().fit([[1.0], [2.0], [3.0]], y)


def test_errors():
    with pytest.raises(RuntimeError):
        LogisticRegression().predict([[1.0]])
    with pytest.raises(ValueError, match="learning_rate"):
        LogisticRegression(learning_rate=-1).fit([[0.0], [1.0]], [0, 1])
    model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="features"):
        model.predict([[1.0, 2.0]])
