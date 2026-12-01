"""Sphinx configuration for the alkalichi documentation.

Same toolchain as NLSE: MyST markdown pages, Google docstrings through napoleon,
sphinx-book-theme.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

project = "alkalichi"
author = "Tangui Aladjidi"
copyright = "2026, Tangui Aladjidi"
_version = re.search(
    r'__version__\s*=\s*"([^"]+)"',
    (ROOT / "alkalichi" / "__init__.py").read_text(encoding="utf-8"),
)
release = version = _version.group(1) if _version else "unknown"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
nb_execution_mode = "off"
autosummary_generate = True
autodoc_typehints = "description"
napoleon_numpy_docstring = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
}
exclude_patterns = ["_build", "research/checks"]
html_theme = "sphinx_book_theme"
html_title = f"alkalichi {version}"
html_theme_options = {
    "repository_url": "https://github.com/taladjidi/alkalichi",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "show_toc_level": 2,
}
suppress_warnings = ["myst.header"]
