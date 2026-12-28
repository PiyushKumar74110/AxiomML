# AxiomML Tests

Tests mirror the package layout: code in `src/axiomml/<area>/<topic>/` is tested
in `tests/<area>/`, with a `<topic>/` subfolder where an area has several topics.

```bash
python -m pytest                          # everything
python -m pytest tests/machine_learning   # one area
```
