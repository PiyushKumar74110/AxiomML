import numpy as np
import pytest

from axiomml.foundations.calculus.derivatives import gradient
from axiomml.optimization.gradient_descent import gradient_descent


def bowl_gradient(p):
    return np.array([2 * p[0], 6 * p[1]])


def test_finds_minimum_and_records_path():
    start = np.array([2.5, 1.3])
    x, path = gradient_descent(bowl_gradient, start)

    np.testing.assert_allclose(x, [0, 0], atol=1e-6)
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_array_equal(path[-1], x)
    np.testing.assert_allclose(path[1], start - 0.1 * bowl_gradient(start))


def test_works_with_numerical_gradient():
    x, _ = gradient_descent(
        lambda p: gradient(lambda q: (q[0] - 1) ** 2 + (q[1] + 2) ** 2, p),
        [0, 0],
        tol=1e-5,
    )
    np.testing.assert_allclose(x, [1, -2], atol=1e-4)


def test_stops_immediately_at_minimum_and_respects_max_iter():
    assert len(gradient_descent(bowl_gradient, [0, 0])[1]) == 1
    assert len(gradient_descent(bowl_gradient, [1, 1], max_iter=3)[1]) == 4


def test_divergence_is_reported():
    with pytest.raises(ValueError, match="diverged"), np.errstate(over="ignore"):
        gradient_descent(bowl_gradient, [1, 1], learning_rate=10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x0": []},
        {"x0": [[1.0]]},
        {"x0": [np.nan]},
        {"learning_rate": 0},
        {"max_iter": 0},
        {"max_iter": 1.5},
        {"tol": -1},
    ],
)
def test_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        gradient_descent(**{"grad": lambda x: x, "x0": [1.0], **kwargs})


def test_rejects_bad_gradient_function():
    with pytest.raises(TypeError):
        gradient_descent(3, [1.0])
    with pytest.raises(ValueError, match="shape"):
        gradient_descent(lambda x: [1.0, 2.0], [1.0])
