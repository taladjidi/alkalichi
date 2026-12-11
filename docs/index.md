# alkalichi

alkalichi is a model of the nonlinear optical susceptibility $\chi$ of a hot alkali
vapour whose physics terms (optical pumping, transit, spin exchange, self-broadening,
radiation trapping, the level basis) can each be switched on and off, so that a measured hot-vapour effect can be
traced to the terms that cause it. Its production basis is the D2 line of ⁸⁷Rb with every
hyperfine and Zeeman level; it gives tier-1 tables of $\chi(I)$ against the local
intensity and tier-2 maps of $\chi(x, y)$ that include the transport of pumped atoms, both
ready to be used as the medium of a nonlinear Schrödinger equation (NLSE) propagation.

## Start here

- **Learn** by doing: the tutorial {doc}`tutorials/first-table` builds a $\chi(I)$ table and
  reads the index change and absorption from it.
- **Do** a task with the how-to guides:
  - {doc}`Choose the detuning reference <how-to/detuning>` and convert between references.
  - {doc}`Change the temperature, waist or detuning <how-to/cell-parameters>` of a table.
  - {doc}`Switch physics terms on and off <how-to/physics-terms>`, or rescale a rate.
  - {doc}`Use a table <how-to/use-table>` in your own propagation code.
  - {doc}`Propagate a beam through the vapour with NLSE <how-to/use-in-nlse>`, with either
    tier.
  - {doc}`Compute χ(x, y) of a slab <how-to/nonlocal-slab>` with tier 2.
  - {doc}`Compute χ(x, y) of two beams <how-to/two-beams>`, a D2 fluid and a D1 defect.
  - {doc}`Make tables and slab solves faster <how-to/performance>`.
- **Understand** the model: the explanation pages, starting with
  {doc}`explanation/physical-system`; {doc}`explanation/tiers` tells which tier a question
  needs.
- **Check** a formula: the {doc}`derivations <derivations/index>` work each closed form out
  in sympy and assert it against the code.
- **Look up** a symbol, a unit or a function: {doc}`reference/notation` and the
  {doc}`api/index`; the approximations of the model in {doc}`reference/approximations`, the
  accuracy of tier 2 in {doc}`reference/tier2-accuracy`.

## Install

From a clone, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group docs    # package (editable), dev tools, and matplotlib for the examples
```

alkalichi needs Python ≥ 3.12. Installing builds the native library, which needs CMake ≥
3.26, a C++20 compiler and network access for FFTW (and VkFFT on Apple):
[Build and extras](contributing.md#build-and-extras) lists the requirements, the GPU
options and what to do offline. Run the examples with `uv run python script.py`, or in a
notebook with `uv run --with jupyterlab jupyter lab`.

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
how-to/use-in-nlse
how-to/nonlocal-slab
how-to/two-beams
how-to/performance
```

```{toctree}
:maxdepth: 1
:caption: Explanation

explanation/physical-system
explanation/tiers
explanation/saturated-absorption
explanation/obe
explanation/doppler
explanation/susceptibility
explanation/poles
explanation/nonlocal
explanation/two-beams
explanation/dense-vapour
explanation/radiation-trapping
explanation/fine-structure-mixing
```

```{toctree}
:maxdepth: 2
:caption: Derivations

derivations/index
```

```{toctree}
:maxdepth: 1
:caption: Reference

reference/notation
reference/tier2-accuracy
reference/approximations
api/index
```

```{toctree}
:maxdepth: 1
:caption: Development

contributing
```
