# Contributing

## Setup
```bash
uv sync                    # .venv on Python 3.13, package editable + dev group
uv sync --group docs       # Sphinx, MyST-NB, matplotlib
uv run pre-commit install  # ruff, ty, clang-format on commit; tests on push
```

`uv sync` builds the native CPU library (`native/`) with scikit-build-core: it needs
CMake ≥ 3.26 (`CMakeLists.txt`) and a C++20 compiler with threads. The first build also
compiles FFTW 3.3.11 (`native/cpu/fftw.cmake`), which needs a C compiler, `make` and either
network access to fftw.org or `ALKALICHI_FFTW_URL` set to a local copy of the tarball; without
both the configure step stops with an error. The built FFTW is kept per platform in
`~/Library/Caches/alkalichi/fftw` (macOS) or `$XDG_CACHE_HOME/alkalichi/fftw` (else
`~/.cache/alkalichi/fftw`), or `ALKALICHI_FFTW_PREFIX`. On Apple the build also makes the
Metal library (`native/metal`, on by default): it fetches the VkFFT 1.3.4 tag tarball from
GitHub (`native/metal/vkfft.cmake`, SHA-256 pinned; VkFFT is MIT, and the metal-cpp headers
the tarball bundles are Apache-2.0; both licences are installed beside the library). The
tarball is kept in `~/Library/Caches/alkalichi/vkfft`, or `ALKALICHI_VKFFT_DOWNLOAD_DIR`.
Without network, set `ALKALICHI_VKFFT_URL` to a local copy of the tarball, put
`vkfft-1.3.4.tar.gz` in `ALKALICHI_VKFFT_DOWNLOAD_DIR`, or build without Metal:
`ALKALICHI_METAL=0 uv sync`; a failed download stops the configure step with a message naming
the three. uv rebuilds the library when a
file under `native/`, `CMakeLists.txt` or `pyproject.toml` changes (`[tool.uv]
cache-keys`). Check the build with
`uv run python -c "import alkalichi.native as n; print(n.available())"`: `False` means the
library is missing, failed to load, reports another ABI version (a warning names it and the
expected one) or lacks its LAPACK routines, and
{func}`~alkalichi.table.build_chi_table` then uses the slower `"direct"` method.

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
- Commits follow Conventional Commits 1.0.0.
