# AxiomML Documentation

**Read it online: <https://piyushkumar74110.github.io/AxiomML/>**

The documentation is built with [Sphinx](https://www.sphinx-doc.org/). Guides are
Markdown files, and the API reference comes from the docstrings in `src/`.

## Build it

From the repository root:

```bash
python -m pip install -r requirements.txt    # with uv: uv pip install -r requirements.txt
python -m pip install -e . --no-deps         # with uv: uv pip install -e . --no-deps
python -m sphinx -W -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html`. The `-W` option turns warnings, such as
broken links, into errors.

## What's here

| Path | Contents |
| --- | --- |
| [`getting_started.md`](getting_started.md) | Installation and a first example |
| [`project_overview.md`](project_overview.md) | Aims, scope and status |
| [`learning_roadmap.md`](learning_roadmap.md) | Reading order and exercises |
| [`architecture.md`](architecture.md) | Package layout and conventions |
| [`guides/`](guides/) | The mathematics behind each algorithm |
| `api/` | Pages that pull in the docstrings |
| `conf.py` | Sphinx settings and theme colours |

## Docstrings

Use the [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html).
Check that the examples in them still work with:

```bash
python -m pytest --doctest-modules src
```
