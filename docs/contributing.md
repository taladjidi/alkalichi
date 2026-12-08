# Contributing

## Setup
```bash
uv sync                    # .venv on Python 3.13, package editable + dev group
uv sync --group docs       # Sphinx, MyST-NB, matplotlib
uv run pre-commit install  # ruff, ty, clang-format on commit; tests on push
```

## Build and extras

### Requirements

`uv sync` builds the native libraries (`native/`) with scikit-build-core. It needs:

- Python ≥ 3.12 (`requires-python` in `pyproject.toml`); `uv sync` makes a 3.13
  environment (`.python-version`).
- CMake ≥ 3.26 (`CMakeLists.txt`) and a C++20 compiler with threads.
- FFTW 3.3.11, which the first build downloads from fftw.org and compiles
  (`native/cpu/fftw.cmake`): this needs a C compiler, `make` and either network access or
  `ALKALICHI_FFTW_URL` set to a local copy of the tarball; without both the configure step
  stops with an error. The built FFTW is kept per platform in
  `~/Library/Caches/alkalichi/fftw` (macOS) or `$XDG_CACHE_HOME/alkalichi/fftw` (else
  `~/.cache/alkalichi/fftw`), or `ALKALICHI_FFTW_PREFIX`.
- On Apple, VkFFT 1.3.4 for the Metal library (`native/metal`, on by default): the build
  fetches its tag tarball from GitHub (`native/metal/vkfft.cmake`, SHA-256 pinned; VkFFT is
  MIT, and the metal-cpp headers the tarball bundles are Apache-2.0; both licences are
  installed beside the library). The tarball is kept in `~/Library/Caches/alkalichi/vkfft`,
  or `ALKALICHI_VKFFT_DOWNLOAD_DIR`. Without network, set `ALKALICHI_VKFFT_URL` to a local
  copy of the tarball, put `vkfft-1.3.4.tar.gz` in `ALKALICHI_VKFFT_DOWNLOAD_DIR`, or build
  without Metal; a failed download stops the configure step with a message naming the
  three.

### Options

- `ALKALICHI_METAL=0 uv sync` builds without the Metal library.
- `uv sync --extra cuda` installs JAX for an NVIDIA GPU (`jax[cuda13]`, a CUDA 13 driver);
  without it JAX runs on the CPU, even beside the native CUDA library.
- `ALKALICHI_CUDA=1 uv sync` builds the CUDA tier-2 slab library, with the CUDA toolkit;
  `CUDACXX` and `CUDAHOSTCXX` name nvcc and its host compiler, `CUDAARCHS` the GPU
  architectures (by default the building machine's). Keep them exported for every later
  `uv run`; {doc}`how-to/nonlocal-slab` gives the commands and the host-compiler pitfall.

uv rebuilds the library when one of its `[tool.uv] cache-keys` changes: a file under
`native/`, `CMakeLists.txt`, `pyproject.toml` or `alkalichi/__init__.py`, or the variable
`ALKALICHI_CUDA` or `ALKALICHI_METAL`.

### Check the build

`uv run python -c "import alkalichi.native as n; print(n.available())"` prints `False` when
the library is missing, fails to load, reports another ABI version (a warning names it and
the expected one), lacks its LAPACK routines or lacks its XLA FFI handlers (a stale build:
`uv sync --reinstall-package alkalichi` rebuilds it). {func}`~alkalichi.table.build_chi_table`
then uses the slower `"direct"` method, which gives the same $\chi$.

## Checks
```bash
uv run pytest tests/ -q
uv run ruff check alkalichi/ tests/ docs/ benchmarks/
uv run ruff format --check alkalichi/ tests/ docs/ benchmarks/
uv run ty check
uv run clang-format --dry-run --Werror <native files>
uv run sphinx-build -W --keep-going -b html docs docs/_build/html
```

The docs build re-executes a page only when its source changed (MyST-NB cache in
`docs/_build/.jupyter_cache`). After a change to `alkalichi/`, re-execute every page
with `ALKALICHI_NB_EXECUTION=force uv run sphinx-build ...`, as CI does. An edit to
`docs/explanation/cartoons.py` alone needs the same force: the cache does not see it.

## Conventions
- Google docstrings (ruff pydocstyle `google`).
- Constants at the top of the module, UPPER_CASE, each with its unit and source.
- Every numerical solve is tested against a closed form or a limit case, in physical
  variables.
- Native code (C++ / CUDA / Metal) is formatted with `.clang-format` and linted with
  `.clang-tidy` against a CMake compile database; every kernel is benchmarked against
  the hardware roofline.
- A notebook page imports `figstyle` (`docs/figstyle.py`) and calls `figstyle.apply()` in a
  hidden `remove-cell` setup cell, so that its visible code runs as shown outside the
  build; `docs/conf.py` puts `docs/` on the kernels' `PYTHONPATH`.
- Commits follow Conventional Commits 1.0.0.
