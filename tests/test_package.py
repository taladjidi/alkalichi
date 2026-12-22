"""Smoke tests: the package exposes its version and its import leaves scipy.interpolate out."""

import re
import subprocess
import sys

import alkalichi


def test_version_is_pep440():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", alkalichi.__version__)


def test_import_leaves_scipy_interpolate_out():
    """Splines import it where they are built: it costs a quarter of the package import."""
    code = "import sys, alkalichi.nonlocal_chi; sys.exit('scipy.interpolate' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
