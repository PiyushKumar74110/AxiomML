# Project overview

AxiomML is an educational Python library that implements machine learning
methods from their mathematical definitions. Its source is meant to be read as
well as run.

## Aims

- **Explain.** Each method is documented with the mathematics that defines it.
- **Implement plainly.** Algorithms are written directly in Python and NumPy, not
  delegated to a machine learning framework.
- **Verify.** Behaviour is covered by automated tests, and the examples in the API
  reference are executable.

## Scope

AxiomML suits students, teachers and practitioners who want to see how a method
works. It is not designed for large datasets or production systems. For those,
use an established library such as scikit-learn.

## Status

AxiomML is under active development, and its interface may change between
versions.

| Area | Status | Contents |
| --- | --- | --- |
| Linear algebra | Available | Vector and matrix operations |
| Calculus | Available | Finite differences and numerical gradients |
| Information theory | Available | Entropy, cross-entropy and KL divergence |
| Optimization | Available | Gradient descent |
| Loss functions | Available | Mean squared error, mean absolute error, binary cross-entropy |
| Regression | Available | Linear regression |
| Classification | Available | Decision tree, logistic regression |
| Clustering | Available | K-Means |
| Probability | Not started | |
| Deep learning | Not started | |

Areas marked "Not started" exist as empty packages.

## License

AxiomML is released under the MIT license.
