"""Tier 0: the saturable Kerr medium (n2, alpha, I_sat) of NLSE fitted to a chi(I) table.

NLSE's saturable step solves, per unit length, with one s for index and absorption::

    dphi/dz = k n2 I s,   dI/dz = -alpha I s,   s = 1 / (1 + I / I_sat)

(NLSE 93d69b7:
`docs/physics_problem.md:15-20 <https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/docs/physics_problem.md?plain=1#L15-L20>`__,
the constants `NLSE/solvers/nlse.py:2577-2579 <https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/solvers/nlse.py#L2577-L2579>`__,
the step `NLSE/kernels/cuda_source/nonlinear_step.cuh:46-55 <https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/nonlinear_step.cuh#L46-L55>`__).
NLSE's chi medium steps dphi/dz = (k/2) Re chi(I) and dI/dz = -k Im chi(I) I, with the
uniform Re chi(0) dropped
(`NLSE/solvers/chi_medium.py:5 <https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/solvers/chi_medium.py#L5>`__).
The two agree when::

    Re chi(I) - Re chi(0) = 2 n2 I s,   Im chi(I) = (alpha / k) s

A multilevel chi(I) saturates its index and its absorption with different laws
(`"Why chi(I) is not a Kerr law" <https://taladjidi.github.io/alkalichi/explanation/susceptibility.html#why-i-is-not-a-kerr-law>`__),
so no (n2, alpha, I_sat)
matches a tier-1 table exactly: the fit reports how far it is from it.
"""

import math
import warnings
from typing import NamedTuple

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from alkalichi.table import ChiTable, table_intensities

INDEX_PER_CHI = 0.5  # dimensionless; n - 1 = Re chi / 2 to first order in chi (https://taladjidi.github.io/alkalichi/derivations/two-level.html#kerr-coefficient)
ZERO_SCALE = (
    1.0  # divisor of a part that is zero on every node; any nonzero value keeps it zero
)
SATURATION_MIN = (
    0.0  # lower bound of C = I_max / I_sat: saturation only, I_sat = inf at C = 0
)
SATURATION_FLOOR = 1e-12  # C at or below which I_sat = inf: s differs from 1 by under C on every node (x <= 1); the fit returns C = 9.1e-16 on a table without saturation (measured, tests/test_saturable.py)
GAIN_STACKLEVEL = 3  # warnings.warn stack level: _warn_gain, fit_saturable, its caller
FIT_TOLERANCE = 1e-15  # ftol, xtol and gtol of least_squares, above float64 eps 2.2e-16; scipy's 1e-8 stops 1e-6 short (measured on the -2 GHz production table)
# bounds of (A, B, C) in the scaled model; A and B are free
SCALED_BOUNDS = (
    (-math.inf, -math.inf, SATURATION_MIN),
    (math.inf, math.inf, math.inf),
)


class SaturableFit(NamedTuple):
    """Saturable Kerr medium in NLSE's convention, and how far it is from the table.

    Attributes:
        n2: Kerr coefficient, m^2/W: NLSE's n2.
        alpha: Intensity absorption coefficient below saturation, 1/m: NLSE's alpha (fitted,
            so not exactly k Im chi(0)); negative, with a RuntimeWarning, if the table shows
            gain.
        I_sat: Saturation intensity, W/m^2: NLSE's Isat; math.inf if the table shows none
            (fitted C = I_max / I_sat at most SATURATION_FLOOR).
        index_error: Largest |fit - table| of Re chi(I) - Re chi(0) over the nodes, relative to
            the largest |table|.
        absorption_error: Largest |fit - table| of Im chi(I) over the nodes, relative to the
            largest |table|.
    """

    n2: float
    alpha: float
    I_sat: float
    index_error: float
    absorption_error: float


def _scale(values: np.ndarray) -> float:
    """Largest |value|, or ZERO_SCALE if every value is zero."""
    largest = float(np.max(np.abs(values)))
    if largest > 0:
        return largest
    else:
        return ZERO_SCALE


def _scaled_model(params: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled index A x / (1 + C x) and absorption B / (1 + C x) of params = (A, B, C)."""
    a, b, c = params
    saturation = 1 / (1 + c * x)
    return a * x * saturation, b * saturation


def _residual(
    params: np.ndarray, x: np.ndarray, index: np.ndarray, absorption: np.ndarray
) -> np.ndarray:
    """Scaled model minus scaled table, index nodes then absorption nodes."""
    model_index, model_absorption = _scaled_model(params, x)
    return np.concatenate((model_index - index, model_absorption - absorption))


def _linearised_fit(
    x: np.ndarray, index: np.ndarray, absorption: np.ndarray
) -> np.ndarray:
    """(A, B, C) of the linear least squares of y (1 + C x) = model numerator, C clipped to SATURATION_MIN.

    Exact on an exact saturable law; otherwise it weights node k by 1 + C x_k, so it only
    starts the nonlinear fit.
    """
    zeros = np.zeros_like(x)
    columns = np.block(
        [
            [x[:, None], zeros[:, None], -(x * index)[:, None]],
            [zeros[:, None], np.ones_like(x)[:, None], -(x * absorption)[:, None]],
        ]
    )
    values = np.concatenate((index, absorption))
    a, b, c = np.linalg.lstsq(columns, values, rcond=None)[0]
    return np.array([a, b, max(c, SATURATION_MIN)])


def _check_converged(result: OptimizeResult) -> None:
    """Raise RuntimeError if least_squares did not converge."""
    if not result.success:
        raise RuntimeError(f"the saturable fit did not converge: {result.message}")
    else:
        pass


def _saturation_intensity(intensity_max: float, c: float) -> float:
    """I_sat = I_max / C, W/m^2; math.inf at C <= SATURATION_FLOOR."""
    if c > SATURATION_FLOOR:
        return intensity_max / c
    else:
        return math.inf


def _warn_gain(alpha: float) -> None:
    """Warn (RuntimeWarning) if alpha < 0: NLSE's saturable medium would then amplify."""
    if alpha < 0:
        warnings.warn(
            f"the table shows gain (alpha = {alpha:.3g} 1/m < 0): NLSE's saturable medium "
            "amplifies with it",
            RuntimeWarning,
            stacklevel=GAIN_STACKLEVEL,
        )
    else:
        pass  # absorption, NLSE's usual sign


def fit_saturable(table: ChiTable) -> SaturableFit:
    """Fit NLSE's saturable Kerr medium (n2, alpha, I_sat) to a chi(I) table.

    Least squares over the table nodes of Re chi(I) - Re chi(0) and Im chi(I), each divided
    by its max |value| so that index and absorption weigh the same, against
    2 n2 I s and (alpha / k) s with s = 1 / (1 + I/I_sat) (module docstring). A linear least
    squares starts scipy.optimize.least_squares.

    Args:
        table: The chi table (tier 1).

    Returns:
        n2, alpha and I_sat in NLSE's units, and the relative errors of the fit.

    Raises:
        RuntimeError: If the least squares does not converge.

    Warns:
        RuntimeWarning: If the fitted alpha is negative (a table with gain).
    """
    intensity = table_intensities(
        table.intensity_min, table.intensity_max, table.n_points
    )
    x = intensity / table.intensity_max
    index = table.chi.real - table.chi_zero.real
    index_scale = _scale(index)
    absorption_scale = _scale(table.chi.imag)
    scaled_index = index / index_scale
    scaled_absorption = table.chi.imag / absorption_scale
    result = least_squares(
        _residual,
        _linearised_fit(x, scaled_index, scaled_absorption),
        bounds=SCALED_BOUNDS,
        args=(x, scaled_index, scaled_absorption),
        x_scale="jac",
        ftol=FIT_TOLERANCE,
        xtol=FIT_TOLERANCE,
        gtol=FIT_TOLERANCE,
    )
    _check_converged(result)
    a, b, c = result.x
    model_index, model_absorption = _scaled_model(result.x, x)
    alpha = float(math.tau / table.wavelength * b * absorption_scale)
    _warn_gain(alpha)
    return SaturableFit(
        n2=float(INDEX_PER_CHI * a * index_scale / table.intensity_max),
        alpha=alpha,
        I_sat=_saturation_intensity(table.intensity_max, float(c)),
        index_error=float(np.max(np.abs(model_index - scaled_index))),
        absorption_error=float(np.max(np.abs(model_absorption - scaled_absorption))),
    )
