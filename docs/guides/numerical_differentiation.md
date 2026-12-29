# Numerical differentiation

![Short tangent lines that together trace a sine wave](../assets/tangents.svg)

A finite difference estimates a derivative from nearby function values. It needs
only the ability to evaluate the function, not a formula for its derivative.

## Formulas

For a smooth function $f$ and a step $h > 0$:

| Method | Formula | Truncation error |
| --- | --- | --- |
| Forward | $\dfrac{f(x + h) - f(x)}{h}$ | $O(h)$ |
| Backward | $\dfrac{f(x) - f(x - h)}{h}$ | $O(h)$ |
| Central | $\dfrac{f(x + h) - f(x - h)}{2h}$ | $O(h^2)$ |
| Second derivative | $\dfrac{f(x + h) - 2f(x) + f(x - h)}{h^2}$ | $O(h^2)$ |

## Derivation

Expand $f$ around $x$ in both directions:

$$f(x \pm h) = f(x) \pm h f'(x) + \frac{h^2}{2} f''(x) \pm \frac{h^3}{6} f'''(x) + O(h^4)$$

Subtracting the two expansions cancels the even terms, which gives the central
difference:

$$\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)$$

Adding them cancels the odd terms, which gives the second derivative.

The gradient applies the central difference to each coordinate in turn while the
others stay fixed.

## Choosing a step size

Two errors compete. Truncation error falls as $h$ shrinks, but rounding error
grows, because nearly equal numbers are subtracted and then divided by a small
one. These are the absolute errors measured for $f(x) = \sin x$ at $x = 0.5$:

| $h$ | Forward | Central | Second derivative |
| --- | --- | --- | --- |
| $10^{-1}$ | 2.5e-02 | 1.5e-03 | 4.0e-04 |
| $10^{-3}$ | 2.4e-04 | 1.5e-07 | 4.0e-08 |
| $10^{-5}$ | 2.4e-06 | 1.6e-11 | 8.2e-08 |
| $10^{-7}$ | 2.4e-08 | 5.2e-11 | 4.2e-03 |
| $10^{-9}$ | 3.0e-08 | 7.5e-10 | 6.2e+01 |

The default, $h = 10^{-5}$, suits central differences of functions with moderate
values. The second derivative divides by $h^2$, so it becomes unusable much sooner.
Rounding errors vary slightly between systems. When accuracy matters, compare
results for several values of $h$.

## Usage

```python
import math

from axiomml.foundations.calculus.derivatives import (
    central_difference,
    second_derivative,
)

print(central_difference(math.sin, 0.5))  # approximately 0.87758
print(second_derivative(lambda x: x**2, 1.5))  # approximately 2.0
```

Prefer the central difference by default. Use a forward or backward difference when
the function can be evaluated on only one side of the point.

## Implementation notes

In floating-point arithmetic, `x + h` may not lie exactly `h` away from `x`. AxiomML
divides by the actual spacing, and raises `ValueError` if `h` is too small to move
the point at all.

See the [calculus reference](../api/calculus.md) for every function.

## References

- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006,
  chapter 8.
