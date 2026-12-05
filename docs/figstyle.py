"""Matplotlib style and colour roles shared by every figure of the documentation.

Pages call ``figstyle.apply()`` in their setup cell; ``explanation/cartoons.py`` imports the
colour roles. One colour keeps one meaning across the whole documentation.
"""

import matplotlib.pyplot as plt
import numpy as np
from alkalichi.constants import DETUNING_REFERENCES

STYLE = "tableau-colorblind10"  # matplotlib style sheet of every page
FIGSIZE = (6.4, 3.6)  # in, one panel
PAIR_FIGSIZE = (9.0, 3.4)  # in, two panels side by side
TALL_FIGSIZE = (6.4, 5.2)  # in, two panels stacked
PUMP_COLOUR = "C1"  # orange: the driving laser / pump and the strong (fluid, D2) beam
PROBE_COLOUR = "C0"  # blue: the weak probe and the second (defect, D1) beam
# Okabe-Ito bluish green, outside the tableau cycle: fluorescence and trapped light
# (https://jfly.uni-koeln.de/color/#pallet).
FLUORESCENCE_COLOUR = "#009E73"
ATOM_COLOUR = "#CC79A7"  # Okabe-Ito reddish purple: an atom, its path and its curves
SECOND_ATOM_COLOUR = "#8F3F71"  # darker purple: a second atom
D2_COLOUR = PUMP_COLOUR  # the D2 beam
D1_COLOUR = PROBE_COLOUR  # the D1 beam
AT_REST_COLOUR = "0.45"  # grey, thin: atoms at rest
DOPPLER_COLOUR = "k"  # black: Doppler-averaged
GUIDE_COLOUR = "0.45"  # reference lines, guides
# Vertical markers at the hyperfine transitions.
TRANSITION_STYLE = {"color": "0.5", "linestyle": "--", "linewidth": 0.8}
LEGEND_SIZE = "small"  # legend font size
PRIME = "\u2032"  # prime of F', escaped for ruff RUF001
MINUS = "\u2212"  # minus sign, escaped for ruff RUF001
DETUNING_LABEL = f"laser detuning from F = 2 → F{PRIME} = 3 (GHz)"  # x axis of spectra
SHADE_RANGE = (0.35, 0.95)  # span of the Oranges colormap for a sweep, weak to strong
GHZ = 1e9  # Hz per GHz
AT_REST_LW = 0.8  # pt; thin curve of the atoms at rest
REFERENCE_LW = 1.2  # pt; DETUNING_REFERENCES lines
# Hz; a reference this close to the origin is the origin, named by the x label.
ORIGIN_TOLERANCE = 1.0
REFERENCE_STYLES = {  # DETUNING_REFERENCES key: legend name, line style
    "F2_F3p": (f"\u2078\u2077Rb F = 2 → F{PRIME} = 3", "-"),
    "D2_centroid": ("\u2078\u2077Rb D2 centroid", "-."),
    "Rb85_co": (f"\u2078\u2075Rb F = 3 → F{PRIME} = 2, 3 crossover", ":"),
}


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


def label_top(ax, positions, labels, title=None, rotation=0) -> None:
    """Writes labels at positions on a top axis.

    Args:
        ax: Axes to label.
        positions: Tick positions, in the data units of the x axis.
        labels: Tick labels.
        title: Label of the top axis; none when ``None``.
        rotation: Rotation of the tick labels, in degrees.
    """
    top = ax.secondary_xaxis("top")
    top.set_xticks(positions, labels, rotation=rotation, fontsize=LEGEND_SIZE)
    if title is not None:
        top.set_xlabel(title, fontsize=LEGEND_SIZE)
    top.tick_params(length=0, pad=1)


def mark_references(ax, origin, window) -> None:
    """Draws the DETUNING_REFERENCES inside a window, but the origin, as vertical lines.

    Args:
        ax: Axes drawn in GHz from the origin.
        origin: Absolute frequency of the x axis origin, in Hz.
        window: ``(low, high)`` span of the x axis, in Hz from the origin.
    """
    for key, (name, ls) in REFERENCE_STYLES.items():
        position = DETUNING_REFERENCES[key].frequency - origin
        if window[0] < position < window[1] and abs(position) > ORIGIN_TOLERANCE:
            ax.axvline(
                position / GHZ,
                color=GUIDE_COLOUR,
                ls=ls,
                lw=REFERENCE_LW,
                label=f"{name} ({position / GHZ:+.3f} GHz)".replace("-", MINUS),
            )
