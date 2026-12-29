import math

import pytest

from axiomml.machine_learning.loss_functions import (
    binary_cross_entropy,
    mean_absolute_error,
    mean_squared_error,
)

LOSSES = [mean_squared_error, mean_absolute_error, binary_cross_entropy]


def test_regression_losses_known_values():
    assert mean_squared_error([1, 2, 3], [1, 4, 0]) == pytest.approx(13 / 3)
    assert mean_absolute_error([1, 2, 3], [1, 4, 0]) == pytest.approx(5 / 3)


@pytest.mark.parametrize("loss", LOSSES)
def test_perfect_predictions_have_no_loss(loss):
    assert loss([0, 1, 1], [0, 1, 1]) == pytest.approx(0, abs=1e-12)


def test_binary_cross_entropy_known_value_and_finite_extremes():
    assert binary_cross_entropy([0, 1], [0.5, 0.5]) == pytest.approx(math.log(2))
    assert math.isfinite(binary_cross_entropy([0, 1], [1, 0]))


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize(
    "true,pred", [([], []), ([1], [1, 0]), ([[1]], [[1]]), ([1], [math.nan])]
)
def test_rejects_invalid_inputs(loss, true, pred):
    with pytest.raises(ValueError):
        loss(true, pred)


def test_binary_cross_entropy_rejects_bad_labels_and_probabilities():
    with pytest.raises(ValueError, match="y_true"):
        binary_cross_entropy([2], [0.5])
    with pytest.raises(ValueError, match="y_prob"):
        binary_cross_entropy([1], [1.5])
