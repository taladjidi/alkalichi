# alkalichi

<img src="docs/_static/logo.svg" alt="alkalichi logo" width="120" align="right">

Susceptibility χ of hot alkali vapours from the optical Bloch equations, for nonlinear
Schrödinger equation (NLSE) propagation codes. The goal is to isolate the effects at work
in a hot vapour (hyperfine and Zeeman optical pumping, transit, spin exchange,
self-broadening, radiation trapping) by switching each one on and off.

Status: tier 1 (local χ(I) tables, native pole method by default) and tier 2 (nonlocal
χ(x, y) maps of a slab: one beam with `alkalichi.nonlocal_chi.chi_map`, a D2 fluid and a D1
defect with `two_beam_medium` and `chi_maps`) work. The tier-2 slab solve runs on the CPU
library, on an Apple GPU (Metal, built by default on Apple) or on an NVIDIA GPU (CUDA,
built on request). Documentation: <https://taladjidi.github.io/alkalichi/>.

## Install

From a clone, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group docs    # package (editable), dev tools, and matplotlib for the examples
uv run pytest tests/ -q
```

alkalichi needs Python ≥ 3.12. Installing builds the native library, which needs CMake ≥ 3.26,
a C++20 compiler and network access for FFTW (and VkFFT on Apple):
[Build and extras](https://taladjidi.github.io/alkalichi/contributing.html#build-and-extras)
lists the requirements, the GPU options and what to do offline.

Run the examples with `uv run python script.py`, or in a notebook with
`uv run --with jupyterlab jupyter lab`, which adds JupyterLab on top of the project's
environment without making it a dependency.

The 2022 paper code ([arXiv:2202.05764](https://arxiv.org/abs/2202.05764)) is archived
at tag `paper-2022`; the last pre-restart tree at tag `archive-transit-2026-12`.
