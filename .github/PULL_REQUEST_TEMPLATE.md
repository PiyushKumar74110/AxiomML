<!--
Thank you for contributing to AxiomML.
Delete any section that does not apply. Small fixes need only a summary and testing.
-->

## Summary

<!-- What does this change, and why? -->

Closes #

## Type of change

- [ ] Bug fix
- [ ] New algorithm or feature
- [ ] Improvement to existing code
- [ ] Documentation
- [ ] Tests, tooling or CI
- [ ] Breaking change (existing code that uses AxiomML may need updating)

## Mathematics

<!--
For new or changed algorithms: the key equations, any assumptions, and a reference.
GitHub renders LaTeX between dollar signs, for example $f'(x)$.
-->

## Implementation notes

<!-- Design choices, edge cases, numerical stability, or anything reviewers should look at closely. -->

## Testing

<!-- How did you check that the result is correct? For example: a hand-worked case, a known analytical value, or a comparison with another library. -->

## Checklist

- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `python -m pytest --doctest-modules tests src` passes
- [ ] Tests cover the new behaviour, including invalid input
- [ ] Public functions have NumPy-style docstrings
- [ ] Documentation is updated, and `python -m sphinx -W -b html docs docs/_build/html` passes
- [ ] New dependencies, if any, are justified above and pinned in `requirements.txt`
