# Entropy and divergence

![Cross-entropy lines touching the entropy curve from above](../assets/entropy.svg)

Information theory measures uncertainty. Its quantities appear throughout machine
learning, from choosing splits in a [decision tree](decision_trees.md) to training
[logistic regression](logistic_regression.md).

## Entropy

An outcome with probability $p$ has surprise $-\log p$, so rare outcomes are more
surprising. Entropy is the average surprise of a distribution:

$$H(p) = -\sum_i p_i \log p_i$$

It is zero when one outcome is certain. For $n$ outcomes it is largest, at $\log n$,
when all are equally likely. With base 2 the unit is the bit, so a fair coin has an
entropy of exactly 1 bit.

## Cross-entropy

Cross-entropy is the average surprise when outcomes follow $p$ but the predictions
come from $q$:

$$H(p, q) = -\sum_i p_i \log q_i$$

In the picture, the white curve is the entropy of a two-outcome distribution. Each blue
line is the cross-entropy for one fixed prediction. A line touches the curve only where
the prediction is correct, and lies above it everywhere else.

## Kullback-Leibler divergence

The gap between the two is the cost of predicting with the wrong distribution:

$$D_{\mathrm{KL}}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p, q) - H(p)$$

It is never negative, and is zero only when $p = q$. It is not a distance, because
$D_{\mathrm{KL}}(p \,\|\, q)$ and $D_{\mathrm{KL}}(q \,\|\, p)$ generally differ. If $q$
rules out an outcome that $p$ allows, the divergence is infinite.

The true distribution $p$ does not depend on the model, so minimizing the cross-entropy
also minimizes the divergence. That is why cross-entropy is used as a loss function.

## Usage

```python
from axiomml.information_theory import cross_entropy, entropy, kl_divergence

p = [0.5, 0.5]
q = [0.25, 0.75]

print(entropy(p))  # 1.0
print(round(cross_entropy(p, q), 4))  # 1.2075
print(round(kl_divergence(p, q), 4))  # 0.2075
```

Pass `base=math.e` for results in nats.
[`binary_cross_entropy`](../api/loss_functions.md) also uses nats, and averages over
samples.

See the [information theory reference](../api/information_theory.md) for the full
interface.

## References

- C. E. Shannon, "A mathematical theory of communication", *Bell System Technical
  Journal* 27, 379–423, 1948.
- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006,
  chapter 2.
