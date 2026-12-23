# API reference

Every public function and class of the package, generated from the docstrings.
Units are SI (W/m², m, K, m⁻³), with two exceptions: `detuning=` arguments are lab
detunings in Hz from a named reference, and rates and angular frequencies (decay and
collision rates, Rabi frequencies, internal detunings) are in s⁻¹, that is rad/s. The
symbols and conventions are listed in {doc}`../reference/notation`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   alkalichi
```

## Constants named in the pages

```{eval-rst}
.. autodata:: alkalichi.constants.SPIN_EXCHANGE_CROSS_SECTION

   Rb–Rb spin-exchange cross-section σ_SE, m² (`Shuker et al., arXiv:0807.3110, sec. IV.A
   <https://arxiv.org/abs/0807.3110>`_).

.. autodata:: alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION

   Default velocity-changing cross-section σ_vc of tiers 2 and 3, m²; its source and
   uncertainty are in :doc:`../reference/approximations` (tier 3).

.. autodata:: alkalichi.constants.CELL_RADIUS

   Inner radius of the cell, m: a 1-inch (25.4 mm) cell.

.. autodata:: alkalichi.constants.FINE_STRUCTURE_CROSS_SECTION

   5P3/2 → 5P1/2 fine-structure mixing cross section, m²: 72 Å² at 107 °C (Rae and Krause
   1965, Table IV).

.. autodata:: alkalichi.pumping.TWO_BEAM_POINTS_PER_DECADE

   Nodes per decade of both intensity axes of a two-beam table; its interpolation error is in
   :doc:`../reference/approximations` (tier 2).
```
