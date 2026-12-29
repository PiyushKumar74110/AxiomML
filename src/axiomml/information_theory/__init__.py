"""Information theory for discrete probability distributions."""

from .measures import cross_entropy, entropy, kl_divergence

__all__ = [
    "cross_entropy",
    "entropy",
    "kl_divergence",
]
