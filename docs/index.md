# alkalichi

alkalichi computes the nonlinear optical susceptibility $\chi(I)$ of a hot alkali vapour:
the optical Bloch equations of every ⁸⁷Rb hyperfine and Zeeman level, with transit,
collisions and spin exchange, solved in steady state for each atomic velocity and averaged
over the Doppler distribution. The result is a table of $\chi$ against intensity, ready
to be used as the medium of a nonlinear Schrödinger (NLSE) propagation.

Install it with `uv sync`. Then start with the tutorial.

```{toctree}
:maxdepth: 1
:caption: Tutorials

tutorials/first-table
```

```{toctree}
:maxdepth: 1
:caption: How-to guides

how-to/detuning
how-to/cell-parameters
how-to/physics-terms
how-to/use-table
how-to/performance
```

```{toctree}
:maxdepth: 1
:caption: Explanation

explanation/physical-system
explanation/obe
explanation/doppler
explanation/susceptibility
explanation/tiers
explanation/nonlocal
```

```{toctree}
:maxdepth: 1
:caption: Reference

api/index
```

```{toctree}
:maxdepth: 1
:caption: Development

contributing
```
