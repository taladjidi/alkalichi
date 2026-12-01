# alkalichi

**alkalichi** computes the susceptibility χ of hot alkali vapours from the optical
Bloch equations, for nonlinear propagation codes such as NLSE. Its purpose is to
separate the effects at work in a hot vapour (optical pumping, transit, spin exchange,
collisions, radiation trapping) by switching each one on and off, rather than to fit
data.

Status: design phase. The [reference model](design/reference_model.md) sets out the
ladder of medium models; tier 1 (steady-state OBE → χ(I) table) is built first.

```{toctree}
:hidden:
:caption: User guide

contributing
api/index
```

```{toctree}
:hidden:
:caption: Design

design/reference_model
design/solvers
design/performance
```

```{toctree}
:hidden:
:caption: Research notes

research/audit-2026-12
research/physics
research/libraries
research/collisions
research/theses
research/datasets
```
