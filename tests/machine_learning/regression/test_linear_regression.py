import numpy as np
import pytest

from axiomml.machine_learning.regression import LinearRegression


def test_recovers_exact_relationship():
    X = np.random.default_rng(0).normal(size=(30, 3))
    y = X @ [2.0, -1.0, 0.5] + 4.0
    model = LinearRegression().fit(X, y)

    np.testing.assert_allclose(model.coef_, [2.0, -1.0, 0.5])
    assert model.intercept_ == pytest.approx(4.0)
    assert model.score(X, y) == pytest.approx(1.0)


def test_noisy_fit_matches_polyfit():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 50)
    y = 3 * x + 2 + rng.normal(size=50)
    model = LinearRegression().fit(x[:, None], y)
    slope, intercept = np.polyfit(x, y, 1)

    assert model.coef_[0] == pytest.approx(slope)
    assert model.intercept_ == pytest.approx(intercept)
    assert model.score(x[:, None], y) == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)


def test_dependent_features_share_the_weight():
    model = LinearRegression().fit([[0, 0], [1, 1], [2, 2]], [0, 2, 4])
    np.testing.assert_allclose(model.coef_, [1, 1])


def test_errors():
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])
    model = LinearRegression().fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="features"):
        model.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="undefined"):
        model.score([[0.0], [1.0]], [1, 1])


@pytest.mark.parametrize(
    "X,y",
    [
        ([1.0, 2.0], [1, 2]),
        ([[1.0], [2.0]], [1]),
        ([[np.inf]], [1]),
        ([[1.0]], [np.nan]),
        ([["a"]], [1]),
    ],
)
def test_rejects_invalid_training_data(X, y):
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y)
