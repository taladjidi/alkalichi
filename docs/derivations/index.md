# Derivations

Each page of this section derives one result used by the model, step by step, in
[sympy](https://docs.sympy.org). The pages are executed when the documentation is built:
every closed form quoted in the text is asserted symbolically against the equations it
comes from, and the page ends by asserting it against the alkalichi function that
computes the same quantity. They serve both as worked calculations to read and as a
verification of the code.

```{toctree}
:maxdepth: 1

two-level
lambda-kerr
doppler
poles
saturated-absorption
ballistic-kernel
```
