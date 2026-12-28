"""Compare numerical gradients with their known analytical values."""

import numpy as np

from axiomml.foundations.calculus.derivatives import gradient


def main() -> None:
    linear_gradient = gradient(lambda x: 3 * x[0] - 2 * x[1] + 4, [2, -1])
    assert np.allclose(linear_gradient, [3, -2], atol=1e-6)
    print(f"Linear function gradient: {linear_gradient}")

    quadratic_gradient = gradient(lambda x: x[0] ** 2 + 3 * x[1] ** 2, [2, -1])
    assert np.allclose(quadratic_gradient, [4, -6], atol=1e-6)
    print(f"Quadratic function gradient: {quadratic_gradient}")

    print("Gradient checks passed.")


if __name__ == "__main__":
    main()
