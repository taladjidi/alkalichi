# alkalichi

Susceptibility χ of hot alkali vapours from the optical Bloch equations, for nonlinear
propagation codes (NLSE). The goal is to isolate the effects at work in a hot vapour
(hyperfine pumping, transit, spin exchange, collisions, radiation trapping) by switching
each one on and off.

Status: design phase, tier 1 (steady-state OBE → χ(I) table) in progress. Design:
[docs/design/reference_model.md](docs/design/reference_model.md). Session state:
[HANDOFF.md](HANDOFF.md).

```bash
uv sync
uv run pytest tests/ -q
```

The 2022 paper code ([arXiv:2202.05764](https://arxiv.org/abs/2202.05764)) is archived
at tag `paper-2022`; the last pre-restart tree at tag `archive-transit-2026-12`.
