import math

import pytest
from scipy import stats

from axiomml.information_theory import cross_entropy, entropy, kl_divergence

P = [0.1, 0.2, 0.7]
Q = [0.3, 0.3, 0.4]


def test_entropy_known_values():
    assert entropy([1.0, 0.0]) == 0.0
    assert entropy([0.25] * 4) == pytest.approx(2.0)


@pytest.mark.parametrize("base", [2, math.e, 10])
def test_measures_match_scipy(base):
    assert entropy(P, base) == pytest.approx(stats.entropy(P, base=base))
    assert kl_divergence(P, Q, base) == pytest.approx(stats.entropy(P, Q, base=base))


def test_cross_entropy_is_entropy_plus_divergence():
    assert cross_entropy(P, Q) == pytest.approx(entropy(P) + kl_divergence(P, Q))


def test_kl_divergence_is_zero_for_equal_distributions_and_not_symmetric():
    assert kl_divergence(P, P) == 0.0
    assert kl_divergence(P, Q) != pytest.approx(kl_divergence(Q, P))


def test_impossible_prediction_gives_infinity():
    assert cross_entropy([0.5, 0.5], [1.0, 0.0]) == math.inf
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == math.inf
    assert kl_divergence([1.0, 0.0], [0.5, 0.5]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "p", [[], [[0.5, 0.5]], [0.5, 0.6], [-0.5, 1.5], [math.nan, 1.0], ["a"]]
)
def test_rejects_invalid_distributions(p):
    with pytest.raises(ValueError):
        entropy(p)


def test_rejects_invalid_base_and_length_mismatch():
    with pytest.raises(ValueError, match="base"):
        entropy(P, base=1)
    with pytest.raises(ValueError, match="length"):
        kl_divergence(P, [0.5, 0.5])
