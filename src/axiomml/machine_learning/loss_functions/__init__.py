"""Loss functions for regression and binary classification."""

from .losses import binary_cross_entropy, mean_absolute_error, mean_squared_error

__all__ = [
    "binary_cross_entropy",
    "mean_absolute_error",
    "mean_squared_error",
]
