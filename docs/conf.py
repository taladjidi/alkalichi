"""Sphinx configuration for the alkalichi documentation.

Same toolchain as NLSE: MyST markdown pages, Google docstrings through napoleon,
sphinx-book-theme. Tutorials, how-to guides and explanation pages are MyST notebooks,
executed at build time so that every number and figure comes from the package.
"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The notebook kernels import docs/figstyle.py.
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "docs"), os.environ.get("PYTHONPATH")])
)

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
numfig = True  # {numref} names the figures of a page
# "cache" re-executes a page only when its source changes, not when alkalichi does: CI and
# releases set ALKALICHI_NB_EXECUTION=force.
nb_execution_mode = os.environ.get("ALKALICHI_NB_EXECUTION", "cache")
nb_execution_cache_path = str(ROOT / "docs" / "_build" / ".jupyter_cache")
nb_execution_timeout = 600  # s per notebook; slowest page two-beams.md: 28 s on an M3 Max, 145 s on the box (Ryzen 3 4100)
nb_execution_raise_on_error = True
nb_execution_show_tb = True
autosummary_generate = True
templates_path = ["_templates"]
autodoc_typehints = "description"
napoleon_numpy_docstring = False
napoleon_use_ivar = True  # NamedTuple fields are already documented by autodoc
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
}
# s per connection attempt; without it a host whose IPv6 route hangs stalls the build for minutes
intersphinx_timeout = 10
exclude_patterns = ["_build", "research/checks", "jupyter_execute"]
html_theme = "sphinx_book_theme"
html_title = f"alkalichi {version}"
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_theme_options = {
    "repository_url": "https://github.com/taladjidi/alkalichi",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "show_toc_level": 2,
}
nb_render_markdown_format = "myst"  # tables in Markdown outputs
nb_output_stderr = "remove"  # JAX platform notices
suppress_warnings = ["myst.header"]


def _escape_bars(app, what, name, obj, options, lines):
    """Escape | in docstrings: the package writes |x| for absolute values, not RST substitutions."""
    lines[:] = [line.replace("|", r"\|") for line in lines]


def setup(app):
    """Register the docstring hook."""
    app.connect("autodoc-process-docstring", _escape_bars)
