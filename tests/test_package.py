"""Smoke test: the package imports and exposes its version."""

import re

import alkalichi


def test_version_is_pep440():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", alkalichi.__version__)
