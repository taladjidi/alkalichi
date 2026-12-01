# CLAUDE.md

alkalichi: χ of hot alkali vapours from the OBE (JAX, float64 reference), pushed to NLSE
as χ(I) tables or set per slab through NLSE callbacks. Read HANDOFF.md first for state
and owner decisions; design in docs/design/reference_model.md.

## Commands
```bash
uv sync                                  # .venv, Python 3.13, dev group
uv run pytest tests/ -q                  # tests
uv run ruff check alkalichi/ tests/ docs/ && uv run ruff format --check alkalichi/ tests/ docs/
uv run ty check
uv sync --group docs && uv run sphinx-build -W docs docs/_build/html
uv run clang-format --dry-run --Werror <files>   # native C++/CUDA/Metal
```

## Conventions (mirror NLSE_tangui)
- Package at top level `alkalichi/`, tests in `tests/`, docs Sphinx + MyST in `docs/`.
- Google docstrings; constants at file top with unit and source (Steck 2.3.4, Weller 2011).
- alkalichi never imports NLSE.
- Every numerical solve has a closed-form or limit-case test in physical variables.
- No numba; native kernels later (C++/CUDA/Metal via JAX FFI), clang-format/clang-tidy,
  benchmarked against the roofline.
- `docs/research/checks/` are one-off calculation records, excluded from ruff and Sphinx.
