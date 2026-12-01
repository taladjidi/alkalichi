# Contributing

## Setup
```bash
uv sync                    # .venv on Python 3.13, package editable + dev group
uv sync --group docs       # Sphinx
uv run pre-commit install  # ruff, ty, clang-format on commit; tests on push
```

## Checks
```bash
uv run pytest tests/ -q
uv run ruff check alkalichi/ tests/ docs/
uv run ruff format --check alkalichi/ tests/ docs/
uv run ty check
uv run clang-format --dry-run --Werror <native files>
uv run sphinx-build -W docs docs/_build/html
```

## Conventions
- Google docstrings (ruff pydocstyle `google`).
- Constants at the top of the module, UPPER_CASE, each with its unit and source.
- Every numerical solve is tested against a closed form or a limit case, in physical
  variables.
- Native code (C++ / CUDA / Metal) is formatted with `.clang-format` and linted with
  `.clang-tidy` against a CMake compile database; every kernel is benchmarked against
  the hardware roofline.
- Commits follow Conventional Commits 1.0.0.
