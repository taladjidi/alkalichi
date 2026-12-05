"""Matplotlib style and colour roles shared by every figure of the documentation.

Pages call ``figstyle.apply()`` in their setup cell; ``explanation/cartoons.py`` imports the
colour roles. One colour keeps one meaning across the whole documentation.
"""

import matplotlib.pyplot as plt
import numpy as np

STYLE = "tableau-colorblind10"  # matplotlib style sheet of every page
FIGSIZE = (6.4, 3.6)  # in, one panel
PAIR_FIGSIZE = (9.0, 3.4)  # in, two panels side by side
TALL_FIGSIZE = (6.4, 5.2)  # in, two panels stacked
PUMP_COLOUR = "C1"  # orange: the driving laser / pump and the strong (fluid, D2) beam
PROBE_COLOUR = "C0"  # blue: the weak probe and the second (defect, D1) beam
# Okabe-Ito bluish green, outside the tableau cycle: fluorescence and trapped light
# (https://jfly.uni-koeln.de/color/#pallet).
FLUORESCENCE_COLOUR = "#009E73"
ATOM_COLOUR = "C0"  # blue: an atom, its path and its curves
# Mid blue: a second atom (a shade of the atom hue, so the same group).
SECOND_ATOM_COLOUR = "C4"
D2_COLOUR = PUMP_COLOUR  # the D2 beam
D1_COLOUR = PROBE_COLOUR  # the D1 beam
AT_REST_COLOUR = "0.45"  # grey, thin: atoms at rest
DOPPLER_COLOUR = "k"  # black: Doppler-averaged
GUIDE_COLOUR = "0.45"  # reference lines, guides
# Vertical markers at the hyperfine transitions.
TRANSITION_STYLE = {"color": "0.5", "linestyle": "--", "linewidth": 0.8}
LEGEND_SIZE = "small"  # legend font size
PRIME = "\u2032"  # prime of F', escaped for ruff RUF001
DETUNING_LABEL = f"laser detuning from F = 2 → F{PRIME} = 3 (GHz)"  # x axis of spectra
SHADE_RANGE = (0.35, 0.95)  # span of the Oranges colormap for a sweep, weak to strong


def apply() -> None:
    """Applies the style and the figure defaults of the documentation."""
    plt.style.use(STYLE)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "figure.figsize": FIGSIZE,
            "legend.fontsize": LEGEND_SIZE,
        }
    )


def intensity_shades(count: int) -> list:
    """Returns shades of orange for a sweep of one quantity.

    Args:
        count: Number of shades.

    Returns:
        ``count`` RGBA colours of the Oranges colormap, ordered weak to strong.
    """
    return list(plt.get_cmap("Oranges")(np.linspace(*SHADE_RANGE, count)))
