# alkalichi

<img src="docs/_static/logo.svg" alt="alkalichi logo" width="120" align="right">

Susceptibility χ of hot alkali vapours from the optical Bloch equations, for nonlinear
Schrödinger equation (NLSE) propagation codes. The goal is to isolate the effects at work
in a hot vapour (hyperfine and Zeeman optical pumping, transit, spin exchange,
self-broadening) by switching each one on and off.

Status: tier 1 (local χ(I) tables, native pole method by default) and tier 2 (nonlocal
χ(x, y) maps of a slab, `alkalichi.nonlocal_chi.chi_map`) work. Documentation:
<https://taladjidi.github.io/alkalichi/>.

## Install

From a clone, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group docs    # package (editable), dev tools, and matplotlib for the examples
uv run pytest tests/ -q
```

Installing builds the native pole kernels, which needs CMake ≥ 3.26 and a C++20
compiler. If the native library is missing or does not load,
`alkalichi.native.available()` is `False` and `build_chi_table` falls back to the JAX
"direct" method, which gives the same χ more slowly.

Run the examples with `uv run python script.py`, or in a notebook with
`uv run --with jupyterlab jupyter lab`, which adds JupyterLab on top of the project's
environment without making it a dependency.

The 2022 paper code ([arXiv:2202.05764](https://arxiv.org/abs/2202.05764)) is archived
at tag `paper-2022`; the last pre-restart tree at tag `archive-transit-2026-12`.
