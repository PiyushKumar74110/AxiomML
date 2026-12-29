"""Sphinx configuration for the AxiomML documentation."""

from importlib.metadata import version as package_version

project = "AxiomML"
author = "AxiomML contributors"
copyright = "2026, AxiomML contributors"
release = package_version("axiomml")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
]
# README.md explains this folder to people browsing it on GitHub.
exclude_patterns = ["_build", "README.md"]

myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3

# Types are written in the docstrings, where they read better than annotations.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
add_module_names = False
autosummary_generate = False
napoleon_google_docstring = False
napoleon_use_rtype = False

html_theme = "furo"
pygments_dark_style = "github-dark"
html_title = "AxiomML"
html_theme_options = {
    "source_repository": "https://github.com/PiyushKumar74110/AxiomML/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#1552c8",
        "color-brand-content": "#1552c8",
        "color-api-name": "#1552c8",
        "color-api-pre-name": "#4a5f8a",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8fd0ff",
        "color-brand-content": "#5aa2ff",
        "color-api-name": "#8fd0ff",
        "color-api-pre-name": "#6f8fc4",
        "color-background-primary": "#05070d",
        "color-background-secondary": "#090e1a",
        "color-background-border": "#1b2a4a",
    },
}
