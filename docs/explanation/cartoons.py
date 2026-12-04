"""Cartoons of the explanation pages: drawing primitives and one function per figure.

The pages compute every number with alkalichi and pass it in; this module only draws (and
checks that a printed fraction is exact, exact_fraction). Executed MyST-NB pages run in
their own directory, so a page of docs/explanation imports it with ``from cartoons import ...``.
Within a figure each colour has one meaning (the role constants below), taken from the pages'
tableau-colorblind10 cycle. Each figure function returns its figure; the page shows it with
``plt.show()``.
"""

import itertools
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Arc,
    Circle,
    ConnectionPatch,
    FancyArrowPatch,
    Rectangle,
    Wedge,
)

# Colour roles, tableau-colorblind10 cycle (matplotlib style of the pages).
LASER_COLOUR = "C1"  # orange: the driving laser (the pump) and its absorption arrows
# Mid blue: light that is not the drive, spontaneous photons (wavy) and the weak probe (thin).
WEAK_LIGHT_COLOUR = "C4"
BEAM_FILL = "C8"  # light orange: peak of a beam's intensity
ATOM_COLOUR = "C0"  # blue: an atom, its electron, its path and its curves
# Mid blue as the weak light (the cycle has three hues): no figure has both a second atom and
# weak light, and light blue is too faint on white for a label.
SECOND_ATOM_COLOUR = "C4"
COLLISION_COLOUR = "C3"  # dark grey: collisions between atoms and what they move
NUCLEUS_COLOUR = "C2"  # light grey: nucleus of a spin cartoon
# Light blue, light orange, light grey: one shade per group of rates, in the order of the
# groups (atomic populations, optical coherences, motion); that figure has no atom or beam.
BAND_COLOURS = ("C7", "C8", "C9")
LEVEL_COLOUR = "k"
GUIDE_COLOUR = "0.45"  # dashed paths, circles, virtual levels, axis labels
BACKGROUND = "white"
PRIME = "\u2032"  # prime of F', escaped for ruff RUF001

# Exact fractions printed on the figures.
MAX_DENOMINATOR = (
    24  # D2 branching ratios are multiples of 1/6, spin-exchange rates of R_SE/8
)
FRACTION_ATOL = 1e-12  # a printed fraction equals the computed value to rounding

# Sizes, in points, and drawing order.
LABEL_SIZE = 11  # atom, level and arrow labels
EQUATION_SIZE = 12  # equations written on a figure
LEVEL_LW = 2.2  # level bars
ARROW_LW = 1.6  # straight and wavy arrows
GUIDE_LW = 1.0  # dashed paths and circles
ARROW_HEAD = 12  # mutation scale of the arrow heads
ATOM_EDGE_LW = 1.0
MARKER_SIZE = 4  # collision points
VERTICAL = 90  # deg, rotation of a label along a vertical arrow
TURN = 2 * np.pi  # rad per period of a drawn wave
DIAMETER_PER_RADIUS = 2  # matplotlib arcs take the diameter
BEAM_Z, GUIDE_Z, ARROW_Z, ATOM_Z, SPIN_Z = 0, 1, 2, 3, 4  # zorder, back to front

# Geometry shared by the cartoons, in the data units of the axes.
ATOM_RADIUS = 0.13  # atom disc radius
LABEL_PAD = 0.08  # gap between an object and its label
WAVE_PERIODS_PER_UNIT = 4.0  # periods of a wavy arrow per data unit of length
WAVE_AMPLITUDE = 0.05  # half height of the wiggle of a wavy arrow
WAVE_POINTS = 200  # samples of a wavy arrow
WAVE_HEAD_LENGTH = 0.12  # straight end of a wavy arrow that carries the head
BEAM_PIXELS = 301  # pixels per side of a beam cross-section image
BEAM_SIDE_ALPHA = 0.55  # opacity of a beam seen from the side
GAUSSIAN_EXPONENT = 2.0  # I = I0 exp(-2 r^2 / w^2): w is the 1/e^2 intensity radius
UNIT_WAIST = 1.0  # beam sections drawn in units of the waist w
TIME_SPAN = 1.0  # sketched time axes run from 0 to this, arbitrary units
TWO_PANELS = (1.0, 1.5)  # width ratios of a cartoon next to a plot or a level scheme

# Light: a beam seen from the side, an atom moving along it, and its two levels.
LIGHT_SIZE = (6.4, 2.6)  # in
LIGHT_XLIM, LIGHT_YLIM = (-0.2, 7.4), (-1.75, 1.1)
LIGHT_BEAM = (0.0, 3.6, 0.0, 0.32)  # x start, x end, y centre, half width
LIGHT_ATOM_X, LIGHT_VELOCITY = 1.4, 0.9  # atom position and velocity arrow length
LIGHT_K_ARROW = (2.6, 3.5)  # x span of the wavevector arrow, on the beam axis
LIGHT_LEVEL_X = (4.6, 6.0)  # x span of the levels
LIGHT_GROUND_Y, LIGHT_EXCITED_Y, LIGHT_VIRTUAL_Y = -0.9, 0.9, 0.35  # level heights
LIGHT_DRIVE_X, LIGHT_GAP_X = 5.0, 5.75  # x of the laser arrow and of the detuning arrow
LIGHT_EQUATION_Y = -1.3  # top of the equation line, below the ground level

# Spontaneous emission: hyperfine ladder of the D2 line, evenly spaced (not to scale).
# Each excited bar starts right of the decays of the levels above it, so that no photon
# seems to leave a level it only crosses.
DECAY_SIZE = (6.4, 3.4)  # in
DECAY_XLIM, DECAY_YLIM = (-0.3, 9.6), (-0.3, 4.4)
DECAY_LEVEL_END = 6.3  # right end of every level
DECAY_GROUND_Y = {1: 0.0, 2: 0.7}  # y of F = 1, 2
DECAY_EXCITED_Y = {0: 3.0, 1: 3.35, 2: 3.7, 3: 4.05}  # y of F' = 0 to 3
DECAY_EXCITED_START = {3: 0.0, 2: 1.9, 1: 3.95, 0: 5.7}  # left end of each excited bar
DECAY_UNDRIVEN = 0  # F' that the light from F = 2 cannot reach (|F' - F| > 1)
DECAY_LASER_INSET = 0.25  # x of a laser arrow from the left end of its excited bar
DECAY_COLUMN_X = {3: 1.1, 2: 3.0, 1: 5.0}  # x of the middle of the decays of each F'
DECAY_SPREAD = 0.45  # half the x distance between the two decay arrows of one F'
DECAY_TEXT_X = 7.0  # x of the equations
DECAY_TEXT_Y = (2.2, 1.55)  # y of the two equation lines
DECAY_LABEL_FRACTION = (
    0.4  # height of a branching label along its arrow, from the bottom
)

# Self-broadening: two colliding atoms, and one atom's optical coherence with phase jumps.
SELF_SIZE = (6.4, 2.6)  # in
SELF_XLIM, SELF_YLIM = (-1.2, 1.2), (-0.9, 0.9)
SELF_ATOMS = ((-0.7, 0.0), (0.7, 0.0))  # excited and ground atom
SELF_PERIODS = 6.0  # oscillations of the sketched coherence over TIME_SPAN
SELF_COLLISIONS = (0.27, 0.48, 0.79)  # times of the sketched collisions, in TIME_SPAN
SELF_PHASES = (2.3, -1.9, 2.6)  # phase jump at each sketched collision, rad
SELF_DECAY = 2.2  # decay constant of the sketched average, per TIME_SPAN
SELF_SAMPLES = 1500  # time samples of the sketch
SELF_COHERENCE_LIMIT = 1.6  # half height of the coherence axis, room for the legend
SELF_LEGEND_COLUMNS = 2

# Transit: beam section in units of the waist w.
TRANSIT_SIZE = (6.4, 3.0)  # in
TRANSIT_ANGLES = (np.deg2rad(25.0), np.deg2rad(-40.0))  # direction of each atom's path
VELOCITY_ARROW_PER_U = 1.0  # velocity arrow length per unit of speed u, in w
TRANSIT_THERMAL_STYLE = {"color": GUIDE_COLOUR, "ls": "--", "lw": GUIDE_LW}

# Spin exchange: an electron-spin swap, and the ground Zeeman ladder.
SPIN_SIZE = (6.4, 2.9)  # in
SPIN_PAIR_XLIM, SPIN_PAIR_YLIM = (-0.5, 1.9), (-0.55, 1.75)
NUCLEUS_RADIUS, ELECTRON_RADIUS = 0.2, 0.08  # spin cartoon discs
NUCLEAR_ARROW, ELECTRON_ARROW = 0.28, 0.2  # half lengths of the spin arrows
ELECTRON_OFFSET = (0.36, 0.0)  # electron position from its nucleus
SPIN_NUCLEI = ((0.0, 0.0), (1.0, 0.0))  # nuclei of the two atoms, in each row
SPIN_ROW_GAP = 1.2  # y between the before (top) and after (bottom) rows
SPIN_ELECTRONS_BEFORE, SPIN_ELECTRONS_AFTER = (1, -1), (-1, 1)  # electron spin signs
SPIN_LADDER_XLIM, SPIN_LADDER_YLIM = (-2.6, 3.6), (-0.85, 2.2)
SPIN_LADDER_Y = {1: 0.0, 2: 1.2}  # y of the F = 1 and F = 2 sublevels
SPIN_SUBLEVEL_WIDTH = 0.7  # bar length of a sublevel; the pitch is 1 per unit of m
SPIN_SAME_F_BEND = 0.6  # arc3 curvature of the arrow between neighbours of one F
SPIN_M_LABEL_Y = -0.45  # y of the m labels

# Radiation trapping: beam section and a chain of re-absorbed photons, in units of w.
TRAP_SIZE = (6.4, 2.8)  # in
TRAP_EXTENT = 2.3  # half width of the drawn section, in w
TRAP_CHAIN = ((0.15, -0.1), (1.6, 0.9), (0.6, 1.9), (-1.5, 1.2), (-1.0, -1.6))  # atoms
TRAP_TEXT_X = 3.0  # room right of the section for the equations, in w
TRAP_TEXT_Y = (0.25, -0.35)  # y of the two text lines, in w

# Rate scales: one logarithmic axis of rates, with the time scale on top.
SCALE_SIZE = (6.4, 2.8)  # in
SCALE_LIMITS = (1e4, 1e10)  # s^-1
SCALE_LABEL_HEIGHTS = (0.25, 0.45)  # label heights of alternate rates, axes fraction
SCALE_LABEL_SIDES = ("right", "left")  # alignment of alternate rate labels
SCALE_GROUP_Y = 0.97  # top of the group names, axes fraction
SCALE_GROUP_WIDTH = 3.0  # factor each group band reaches beyond its outer rates
SCALE_RATIO_Y = (
    0.62  # height of the ratio arrow between the first two groups, axes fraction
)
SCALE_MARKER_SIZE = 7

# Transport: one atom's path in the cell cross-section, in mm.
TRANSPORT_SIZE = (7.6, 4.2)  # in
TRANSPORT_WIDTHS = (1.0, 1.0)  # widths of the cell and zoom columns
TRANSPORT_HEIGHTS = (3.0, 1.0)  # heights of the zoom panel and the text below it
TRANSPORT_MARGIN = 1.08  # drawn half height of the cell panel, in cell radii
TRANSPORT_TEXT_X = 0.02  # x of the labels and equations, in text-panel widths
TRANSPORT_TEXT_Y = (0.85, 0.6, 0.35, 0.1)  # y of the text lines, in text-panel heights
TRANSPORT_ATOM_RADIUS = 0.03  # start atom radius in the cell panel, in cell radii
ZOOM_COLLISIONS = 30  # collisions in the zoom panel and its window; the cell panel draws the whole path
WINDOW_COLOUR = "k"  # zoom window and its connectors in the cell panel
WINDOW_LW = 1.2  # zoom window edge, pt
ZOOM_ATOM_RADIUS = 0.025  # start atom radius in the zoom panel, in window sides
ZOOM_BAR_X = 0.3  # scale-bar start, from the window's left edge, in mean free paths
ZOOM_BAR_Y = 0.5  # scale-bar height, from the window's bottom edge, in mean free paths
WALL_MARKER_SIZE = 10  # wall hit "x" in the cell panel, pt

# Saturated absorption: beams, velocity classes and hyperfine pumping.
PUMP_LW = 2.6  # strong pump beam or arrow
PROBE_LW = GUIDE_LW  # weak probe beam or arrow

# SAS setup, seen from above: laser, splitter, mirrors, cell and photodiode.
SETUP_SIZE = (6.4, 2.5)  # in
SETUP_XLIM, SETUP_YLIM = (-0.2, 7.0), (-0.95, 1.8)
SETUP_LASER = (0.0, 1.0, 0.0, 0.2)  # x start, x end, y centre, half height of the laser
SETUP_SPLITTER_X = 1.6  # x of the beam splitter, on the laser axis y = 0
SETUP_PROBE_Y, SETUP_PUMP_Y = 0.85, 1.15  # y of the probe and of the returning pump
SETUP_MIRROR_X = 6.7  # x of the two mirrors that send the pump back
SETUP_PUMP_END = 2.2  # x where the drawn pump ends, past the cell
SETUP_CELL = (2.8, 5.0, 0.55, 1.45)  # x start, x end, y bottom, y top of the cell
SETUP_DIODE = (6.0, 0.7, 0.2, 0.3)  # x, y of the lower left corner, width, height
SETUP_OPTIC_HALF = 0.18  # half length of a mirror or the splitter along x
SETUP_ATOM = (3.5, 1.0)  # atom in the cell, between the two beams
SETUP_ATOM_RADIUS = 0.1
SETUP_VELOCITY = 0.6  # length of the velocity arrow, along the probe
SETUP_EQUATION_Y = -0.55  # y of the equation line
RISING, FALLING = 1.0, -1.0  # slope of a mirror bar: rising or falling to the right

# Velocity classes: one ground level, two excited levels (spacing not to scale).
CLASSES_SIZE = (6.4, 3.0)  # in
CLASSES_XLIM, CLASSES_YLIM = (-0.3, 3.3), (-0.6, 4.1)
CLASSES_LEVEL_X = (0.0, 2.6)  # x span of the levels
CLASSES_GROUND_Y = 0.0
CLASSES_EXCITED_Y = (3.0, 3.8)  # y of F'_1 and F'_2: the frequencies nu_1 < nu_2
CLASSES_PAIR_GAP = 0.3  # x from the pump arrow to the probe arrow of one class
CLASSES_DIP_X = 1.1  # x of the pump arrow of the class v = 0
CLASSES_CROSS_X = (0.5, 1.7)  # x of the pump arrows of the classes +v and -v

# Hyperfine pumping: the decay ladder with the pump on F' = 3 and F' = 2.
PUMPING_SIZE = (6.4, 3.9)  # in
PUMPING_YLIM = (-1.5, 4.4)
# x of the middle of the decays of each pumped F'
PUMPING_COLUMN_X = {3: DECAY_COLUMN_X[3], 2: 3.05}
PUMPING_SPREAD = 0.6  # half the x distance between the two decays of F' = 2
PUMPING_DARK_X = (4.7, 5.05, 5.4)  # atoms resting in F = 1
PUMPING_BRACKET_X = 7.35  # x of the bar that spans both ground levels
PUMPING_THERMAL_X = 8.2  # x of the thermal vapour label
PUMPING_EQUATION_Y = (-0.75, -1.2)  # y of the two equation lines

# Length scales: the rate-scales layout on an axis of lengths.
LENGTH_LIMITS = (2e-8, 1.0)  # m

# Dense vapour: a slice of the gas one mean spacing thick, in units of the wavelength lambda.
DENSE_SIZE = (4.8, 3.6)  # in
DENSE_XLIM, DENSE_YLIM = (-0.1, 3.9), (-1.12, 2.5)
DENSE_SPAN = 2.0  # side of the drawn slice, in lambda
DENSE_ATOM_RADIUS = 0.03  # atom marker, in lambda; not to scale
DENSE_WAVE_Y = 2.3  # axis of the sketched light wave, in lambda
DENSE_WAVE_AMPLITUDE = 0.1  # half height of the sketched wave, in lambda
DENSE_WAVE_POINTS = 400  # samples of the sketched wave
DENSE_BAR_Y = (-0.25, -0.55, -0.85)  # y of the scale bars under the slice, in lambda
# Short end caps, so that the caps of bars that start at the same x stay apart.
DENSE_BAR_STYLE = "|-|,widthA=0.4,widthB=0.4"
DENSE_TEXT_X = 2.3  # x of the text lines, in lambda
DENSE_TEXT_Y = (1.4, 0.9)  # y of the text lines, in lambda

# Self-broadened wing: absorption against detuning, the impact limit shaded.
WING_SIZE = (6.4, 3.2)  # in
WING_BAND = BAND_COLOURS[2]  # light grey: detunings outside the impact regime
WING_BAND_LABEL_Y = 0.95  # top of the band label, axes fraction
WING_NATURAL_STYLE = {"color": GUIDE_COLOUR, "ls": "--", "lw": ARROW_LW}

# Where the laser's excitation goes: the two levels, the laser's virtual level, two branches.
SOURCE_SIZE = (6.4, 2.6)  # in
SOURCE_XLIM, SOURCE_YLIM = (-0.2, 7.9), (-1.2, 1.25)
SOURCE_LEVEL_X = (0.0, 4.4)  # x span of the levels
SOURCE_GROUND_Y, SOURCE_EXCITED_Y, SOURCE_VIRTUAL_Y = -0.9, 0.9, 0.2  # level heights
SOURCE_LASER_X = 0.4  # x of the laser arrow
SOURCE_GAP_X = 0.9  # x of the detuning arrow
SOURCE_RAYLEIGH_X = 1.7  # x of the Rayleigh photon
SOURCE_COLLISION_X = 3.3  # x of the collision arrow and of the resonance photon
SOURCE_PHOTON_DX = 0.35  # x from the collision arrow to the resonance photon
SOURCE_TEXT_X = 5.5  # x of the equations
SOURCE_TEXT_Y = (0.35, -0.35)  # y of the two equation lines

# Photon walk: one path of resonance photons from the axis to the wall, in mm.
WALK_SIZE = (6.4, 3.5)  # in
WALK_MARGIN = 1.05  # drawn half width, in cell radii
WALK_PATH_LW = 0.7  # pt; thin, so that the um flights merge into small tangles
WALK_ATOM_RADIUS = 0.05  # first atom, in cell radii

# Cylinder operator: a quarter of the cell section, the axis in the lower left corner, in
# units of the cell radius R. Ring radii come from the page; atoms and flights are schematic.
OPERATOR_SIZE = (4.4, 3.4)  # in
OPERATOR_XLIM, OPERATOR_YLIM = (-0.06, 1.42), (-0.06, 1.06)  # escape label on the right
OPERATOR_QUARTER = (0.0, 90.0)  # deg, angular span of the drawn quarter
OPERATOR_ATOM_RADIUS = 0.035  # atom marker, in R; not to scale
OPERATOR_NODE_SIZE = 3  # pt, node markers, on the lower edge of the quarter
OPERATOR_LABEL_PAD = 0.04  # gap between a flight or the wall and its label, in R
OPERATOR_RING_LABEL_ANGLE = np.deg2rad(82.0)  # direction of the ring labels
OPERATOR_EMITTER_ANGLE = np.deg2rad(32.0)  # emitting atom, in ring a
OPERATOR_ABSORBER_ANGLE = np.deg2rad(62.0)  # absorbing atom, in ring b
OPERATOR_NEAR_ANGLE = np.deg2rad(60.0)  # atom of ring a hit by a short flight
OPERATOR_ESCAPE_ANGLE = np.deg2rad(8.0)  # point where a flight hits the wall
OPERATOR_FLIGHT_LABEL_AT = 0.65  # share of its flight before the P_ab label

# Tiers: one beam section per tier, in units of the waist w; atoms and paths are schematic.
TIERS_SIZE = (6.4, 2.5)  # in
TIERS_EXTENT = 1.9  # half width of each drawn section, in w
TIERS_TEXT_Y = -2.15  # top of the text under each section, in w
TIERS_TEXT_SIZE = 9  # pt; four panels share the page width
TIERS_TEXT_ROOM = 0.6  # height of the text under each section, in w
TIERS_LOCAL_ATOMS = ((0.0, 0.0), (0.8, 0.5), (-0.6, 0.9), (-1.0, -0.6), (0.9, -1.0))
TIERS_FLOW_ANGLES = np.deg2rad(np.arange(0.0, 360.0, 60.0))  # outward population flow
TIERS_FLOW_SPAN = (0.55, 1.6)  # radii of the start and end of each flow arrow, in w
# Test atoms: free flights between collisions (the corners), first point on the left.
TIERS_PATHS = (
    ((-1.7, 0.4), (-0.4, 0.2), (0.3, 1.1), (1.5, 1.4)),
    ((-1.2, -1.6), (-0.3, -0.5), (0.9, -0.9), (1.6, 0.1)),
)


def exact_fraction(value):
    """The fraction that a computed ratio or rate is, checked to rounding.

    Args:
        value: The computed value.

    Returns:
        The Fraction with denominator <= MAX_DENOMINATOR.

    Raises:
        ValueError: If value is not that fraction to FRACTION_ATOL.
    """
    fraction = Fraction(float(value)).limit_denominator(MAX_DENOMINATOR)
    if abs(float(value) - fraction) > FRACTION_ATOL:
        raise ValueError(
            f"{value} is not a fraction with denominator <= {MAX_DENOMINATOR}"
        )
    else:
        return fraction


def new_cartoon(ax, xlim, ylim):
    """Turns ax into a blank drawing area with equal scales on x and y.

    Args:
        ax: Matplotlib axes.
        xlim: (left, right) data limits.
        ylim: (bottom, top) data limits.
    """
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")


def draw_atom(ax, xy, colour, radius=ATOM_RADIUS):
    """Draws an atom as a filled disc with a black edge.

    Args:
        ax: Matplotlib axes.
        xy: Centre, data units.
        colour: Fill colour.
        radius: Disc radius, data units.
    """
    ax.add_patch(
        Circle(
            xy, radius, facecolor=colour, edgecolor="k", lw=ATOM_EDGE_LW, zorder=ATOM_Z
        )
    )


def draw_arrow(
    ax, start, end, colour, style="-|>", lw=ARROW_LW, bend=0.0, zorder=ARROW_Z
):
    """Draws an arrow from start to end, straight or bent into an arc.

    Args:
        ax: Matplotlib axes.
        start: Tail, data units.
        end: Head, data units.
        colour: Line colour.
        style: Matplotlib arrow style; "<|-|>" for a double arrow, "|-|" for a scale bar.
        lw: Line width, pt.
        bend: Curvature of the arc (matplotlib arc3 rad); 0 is straight, > 0 bends to the left.
        zorder: Drawing order.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=ARROW_HEAD,
            color=colour,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={bend}",
            zorder=zorder,
        )
    )


def draw_wavy_arrow(ax, start, end, colour=WEAK_LIGHT_COLOUR):
    """Draws a photon: a sine wave from start that ends in a straight arrow head at end.

    The wave holds a whole number of periods, close to WAVE_PERIODS_PER_UNIT per unit of
    length, so that it ends on the line from start to end and the head continues it.

    Args:
        ax: Matplotlib axes.
        start: Tail, data units.
        end: Head, data units.
        colour: Line colour.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.hypot(*(end - start))
    along = (end - start) / length
    normal = np.array([-along[1], along[0]])
    wave_length = length - WAVE_HEAD_LENGTH
    periods = max(1, round(WAVE_PERIODS_PER_UNIT * wave_length))
    s = np.linspace(0.0, wave_length, WAVE_POINTS)
    wave = WAVE_AMPLITUDE * np.sin(TURN * periods * s / wave_length)
    path = start + s[:, None] * along + wave[:, None] * normal
    ax.plot(*path.T, color=colour, lw=ARROW_LW, solid_capstyle="round")
    draw_arrow(ax, path[-1], end, colour)


def draw_level(ax, x_span, y, label=None, colour=LEVEL_COLOUR, ls="-"):
    """Draws an energy level as a horizontal bar, with its label to the right.

    Args:
        ax: Matplotlib axes.
        x_span: (left, right) ends of the bar, data units.
        y: Height, data units.
        label: Text right of the bar, or None.
        colour: Bar colour.
        ls: Line style; "--" for a virtual level.
    """
    ax.plot(
        x_span,
        (y, y),
        color=colour,
        lw=LEVEL_LW if ls == "-" else GUIDE_LW,
        ls=ls,
        solid_capstyle="butt",
    )
    if label is not None:
        ax.text(
            x_span[1] + LABEL_PAD,
            y,
            label,
            va="center",
            fontsize=LABEL_SIZE,
            color=colour,
        )


def draw_gap(ax, x, y_from, y_to, label, colour=GUIDE_COLOUR):
    """Draws a vertical arrow from one height to another, labelled on its right.

    Args:
        ax: Matplotlib axes.
        x: Abscissa, data units.
        y_from: Tail height, data units.
        y_to: Head height, data units.
        label: Text right of the arrow.
        colour: Arrow colour.
    """
    draw_arrow(ax, (x, y_from), (x, y_to), colour, lw=GUIDE_LW)
    ax.text(
        x + LABEL_PAD, np.mean([y_from, y_to]), label, va="center", fontsize=LABEL_SIZE
    )


def draw_beam_side(ax, x_span, y, half_width):
    """Draws a laser beam seen from the side: a light band along x.

    Args:
        ax: Matplotlib axes.
        x_span: (start, end) of the beam, data units.
        y: Beam axis, data units.
        half_width: Half width of the band, data units.
    """
    ax.add_patch(
        Rectangle(
            (x_span[0], y - half_width),
            x_span[1] - x_span[0],
            2 * half_width,
            facecolor=BEAM_FILL,
            edgecolor="none",
            alpha=BEAM_SIDE_ALPHA,
            zorder=BEAM_Z,
        )
    )


def draw_beam_section(ax, waist, extent):
    """Draws a Gaussian beam cross-section centred on 0, with its dashed 1/e^2 circle.

    Args:
        ax: Matplotlib axes.
        waist: 1/e^2 intensity radius w, data units.
        extent: Half width of the square image, data units.
    """
    grid = np.linspace(-extent, extent, BEAM_PIXELS)
    radius = np.hypot(grid[:, None], grid[None, :])
    intensity = np.exp(-GAUSSIAN_EXPONENT * radius**2 / waist**2)
    colours = LinearSegmentedColormap.from_list("beam", [BACKGROUND, BEAM_FILL])
    ax.imshow(
        intensity,
        extent=(-extent, extent, -extent, extent),
        origin="lower",
        cmap=colours,
        zorder=BEAM_Z,
    )
    ax.add_patch(
        Circle(
            (0.0, 0.0),
            waist,
            fill=False,
            ls="--",
            lw=GUIDE_LW,
            edgecolor=GUIDE_COLOUR,
            zorder=GUIDE_Z,
        )
    )


def draw_spin(ax, xy, sign, colour, half_length):
    """Draws a spin as a vertical arrow centred on xy, up for sign > 0 and down otherwise.

    Args:
        ax: Matplotlib axes.
        xy: Centre of the arrow, data units.
        sign: Direction of the spin.
        colour: Arrow colour.
        half_length: Half length of the arrow, data units.
    """
    offset = np.array([0.0, half_length if sign > 0 else -half_length])
    draw_arrow(
        ax, np.asarray(xy) - offset, np.asarray(xy) + offset, colour, zorder=SPIN_Z
    )


def light_figure(rabi_text):
    """Light: an atom moving along the beam sees the laser shifted by kv, red of its line.

    Args:
        rabi_text: Mathtext of the Rabi frequency definition.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=LIGHT_SIZE, layout="constrained")
    new_cartoon(ax, LIGHT_XLIM, LIGHT_YLIM)
    x0, x1, y, half = LIGHT_BEAM
    draw_beam_side(ax, (x0, x1), y, half)
    draw_arrow(ax, (LIGHT_K_ARROW[0], y), (LIGHT_K_ARROW[1], y), LASER_COLOUR)
    ax.text(
        LIGHT_K_ARROW[1],
        y + half + LABEL_PAD,
        r"laser $\omega_L$, $k$",
        ha="right",
        va="bottom",
        fontsize=LABEL_SIZE,
        color=LASER_COLOUR,
    )
    draw_atom(ax, (LIGHT_ATOM_X, y), ATOM_COLOUR)
    draw_arrow(
        ax,
        (LIGHT_ATOM_X + ATOM_RADIUS, y),
        (LIGHT_ATOM_X + LIGHT_VELOCITY, y),
        ATOM_COLOUR,
    )
    ax.text(
        LIGHT_ATOM_X,
        y - half - LABEL_PAD,
        "atom, velocity $v$",
        ha="center",
        va="top",
        fontsize=LABEL_SIZE,
        color=ATOM_COLOUR,
    )
    draw_level(ax, LIGHT_LEVEL_X, LIGHT_GROUND_Y, "$g$")
    draw_level(ax, LIGHT_LEVEL_X, LIGHT_EXCITED_Y, "$e$")
    draw_level(ax, LIGHT_LEVEL_X, LIGHT_VIRTUAL_Y, colour=GUIDE_COLOUR, ls="--")
    draw_arrow(
        ax,
        (LIGHT_DRIVE_X, LIGHT_GROUND_Y),
        (LIGHT_DRIVE_X, LIGHT_VIRTUAL_Y),
        LASER_COLOUR,
    )
    ax.text(
        LIGHT_DRIVE_X - LABEL_PAD,
        np.mean([LIGHT_GROUND_Y, LIGHT_VIRTUAL_Y]),
        r"$\omega_L - kv$" "\n" r"$\Omega$",
        ha="right",
        va="center",
        fontsize=LABEL_SIZE,
        color=LASER_COLOUR,
    )
    draw_gap(ax, LIGHT_GAP_X, LIGHT_EXCITED_Y, LIGHT_VIRTUAL_Y, r"$\Delta - kv < 0$")
    ax.text(
        np.mean(LIGHT_XLIM),
        LIGHT_EQUATION_Y,
        rf"$\Delta = \omega_L - \omega_0$,   {rabi_text}",
        ha="center",
        va="top",
        fontsize=EQUATION_SIZE,
    )
    return fig


def decay_arrows(ax, x, y_top, ends, labels, spread):
    """Draws the decay arrows of one excited level side by side, each labelled on its right.

    Args:
        ax: Matplotlib axes.
        x: Abscissa of the middle of the group.
        y_top: Height of the excited level.
        ends: Height of the ground level each arrow ends on.
        labels: Branching-ratio text of each arrow.
        spread: Half the x distance between the outer arrows.
    """
    offsets = np.linspace(-spread, spread, len(ends)) if len(ends) > 1 else [0.0]
    for dx, y_end, label in zip(offsets, ends, labels, strict=True):
        draw_wavy_arrow(ax, (x + dx, y_top), (x + dx, y_end))
        ax.text(
            x + dx + LABEL_PAD + WAVE_AMPLITUDE,
            y_end + DECAY_LABEL_FRACTION * (y_top - y_end),
            label,
            ha="left",
            va="center",
            fontsize=LABEL_SIZE,
            color=WEAK_LIGHT_COLOUR,
        )


def draw_hyperfine_ladder(ax, laser_label):
    """Draws the D2 hyperfine levels F = 1, 2 and F' = 0 to 3, and labels the laser arrows.

    Args:
        ax: Matplotlib axes.
        laser_label: Text along the leftmost laser arrow, from F = 2 to F' = 3.
    """
    for f, y in DECAY_GROUND_Y.items():
        draw_level(ax, (DECAY_EXCITED_START[3], DECAY_LEVEL_END), y, f"F = {f}")
    for fp, y in DECAY_EXCITED_Y.items():
        colour = GUIDE_COLOUR if fp == DECAY_UNDRIVEN else LEVEL_COLOUR
        draw_level(
            ax,
            (DECAY_EXCITED_START[fp], DECAY_LEVEL_END),
            y,
            f"F{PRIME} = {fp}",
            colour,
        )
    ax.text(
        DECAY_EXCITED_START[3] + DECAY_LASER_INSET - LABEL_PAD,
        DECAY_GROUND_Y[2] + LABEL_PAD,
        laser_label,
        rotation=VERTICAL,
        ha="right",
        va="bottom",
        fontsize=LABEL_SIZE,
        color=LASER_COLOUR,
    )


def draw_drive(ax, fp, x, spread, branching, lw):
    """Draws the laser arrow from F = 2 to one F' and the decays of that F'.

    Args:
        ax: Matplotlib axes.
        fp: The excited level F'.
        x: Abscissa of the middle of its decays.
        spread: Half the x distance between its two decays.
        branching: (F', F) mapped to the label of the decay F' -> F; F without an
            entry gets no arrow.
        lw: Line width of the laser arrow, pt.
    """
    laser_x = DECAY_EXCITED_START[fp] + DECAY_LASER_INSET
    draw_arrow(
        ax,
        (laser_x, DECAY_GROUND_Y[2]),
        (laser_x, DECAY_EXCITED_Y[fp]),
        LASER_COLOUR,
        lw=lw,
    )
    targets = sorted((f for f in DECAY_GROUND_Y if (fp, f) in branching), reverse=True)
    decay_arrows(
        ax,
        x,
        DECAY_EXCITED_Y[fp],
        [DECAY_GROUND_Y[f] for f in targets],
        [branching[fp, f] for f in targets],
        spread,
    )


def decay_figure(branching, gamma_text):
    """Spontaneous emission: the laser from F = 2 and the decays of the levels it reaches.

    Args:
        branching: (F', F) mapped to the branching-ratio text of the decay F' -> F, for the
            excited levels that the light from F = 2 reaches.
        gamma_text: Mathtext of the natural decay rate.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=DECAY_SIZE, layout="constrained")
    new_cartoon(ax, DECAY_XLIM, DECAY_YLIM)
    draw_hyperfine_ladder(ax, "laser")
    for fp, x in DECAY_COLUMN_X.items():
        draw_drive(ax, fp, x, DECAY_SPREAD, branching, ARROW_LW)
    ax.text(
        DECAY_TEXT_X,
        DECAY_TEXT_Y[0],
        r"${\sum}_q L_q^\dagger L_q = P_e$",
        fontsize=EQUATION_SIZE,
        va="center",
    )
    ax.text(
        DECAY_TEXT_X, DECAY_TEXT_Y[1], gamma_text, fontsize=EQUATION_SIZE, va="center"
    )
    return fig


def sketch_coherence(times):
    """Sketched Re rho_ge of one atom: a cosine whose phase jumps at SELF_COLLISIONS.

    Args:
        times: Times, in TIME_SPAN.

    Returns:
        The sketched coherence at times.
    """
    phase = np.zeros_like(times)
    for at, jump in zip(SELF_COLLISIONS, SELF_PHASES, strict=True):
        phase += np.where(times >= at, jump, 0.0)
    return np.cos(2 * np.pi * SELF_PERIODS * times + phase)


def self_broadening_figure(rate_text):
    """Self-broadening: resonant collisions interrupt the phase of the optical coherence.

    Args:
        rate_text: Mathtext of the self-broadening rate.

    Returns:
        The figure.
    """
    fig, (ax_pair, ax_phase) = plt.subplots(
        1, 2, figsize=SELF_SIZE, width_ratios=TWO_PANELS, layout="constrained"
    )
    new_cartoon(ax_pair, SELF_XLIM, SELF_YLIM)
    for (x, y), colour, name in zip(
        SELF_ATOMS,
        (ATOM_COLOUR, SECOND_ATOM_COLOUR),
        ("excited", "ground"),
        strict=True,
    ):
        draw_atom(ax_pair, (x, y), colour)
        ax_pair.text(
            x,
            y - ATOM_RADIUS - LABEL_PAD,
            name,
            ha="center",
            va="top",
            fontsize=LABEL_SIZE,
        )
    (xe, ye), (xg, yg) = SELF_ATOMS
    draw_arrow(
        ax_pair,
        (xe + ATOM_RADIUS, ye),
        (xg - ATOM_RADIUS, yg),
        COLLISION_COLOUR,
        style="<|-|>",
    )
    ax_pair.text(
        np.mean([xe, xg]),
        ye + LABEL_PAD,
        r"$\propto 1/r^3$",
        ha="center",
        va="bottom",
        fontsize=LABEL_SIZE,
        color=COLLISION_COLOUR,
    )
    ax_pair.set_title(rate_text, fontsize=EQUATION_SIZE)
    times = np.linspace(0.0, TIME_SPAN, SELF_SAMPLES)
    carrier = 2 * np.pi * SELF_PERIODS * times
    ax_phase.plot(
        times, sketch_coherence(times), color=ATOM_COLOUR, lw=GUIDE_LW, label="one atom"
    )
    ax_phase.plot(
        times,
        np.exp(-SELF_DECAY * times) * np.cos(carrier),
        color=LEVEL_COLOUR,
        lw=ARROW_LW,
        label="average over atoms",
    )
    for at in SELF_COLLISIONS:
        ax_phase.axvline(at, color=COLLISION_COLOUR, lw=GUIDE_LW, ls=":")
    ax_phase.set(
        xticks=[],
        yticks=[],
        ylim=(-SELF_COHERENCE_LIMIT, SELF_COHERENCE_LIMIT),
        xlabel="time: collisions dotted",
        ylabel=r"Re $\rho_{ge}$",
    )
    ax_phase.legend(fontsize="small", loc="upper right", ncols=SELF_LEGEND_COLUMNS)
    ax_phase.set_title(
        r"$\dot\rho_{ge} = -(\Gamma_\mathrm{self}/2)\,\rho_{ge}$",
        fontsize=EQUATION_SIZE,
    )
    return fig


def transit_figure(times, populations, speeds, thermal, transit_factor, half_length):
    """Transit: two atoms cross the beam on straight paths, and their F = 2 populations.

    Args:
        times: Time of each sample, µs, one array per atom; 0 on the beam axis.
        populations: F = 2 population at each sample, one array per atom.
        speeds: Speed of each atom across the beam, in units of u.
        thermal: Thermal F = 2 population.
        transit_factor: Coefficient c of Gamma_t = c u / w.
        half_length: Each path starts and ends this far from the beam axis, in w.

    Returns:
        The figure.
    """
    fig, (ax_beam, ax_pop) = plt.subplots(
        1, 2, figsize=TRANSIT_SIZE, layout="constrained"
    )
    new_cartoon(ax_beam, (-half_length, half_length), (-half_length, half_length))
    draw_beam_section(ax_beam, UNIT_WAIST, half_length)
    draw_arrow(ax_beam, (0.0, 0.0), (0.0, UNIT_WAIST), GUIDE_COLOUR, lw=GUIDE_LW)
    ax_beam.text(
        LABEL_PAD,
        UNIT_WAIST / 2,
        "$w$",
        fontsize=LABEL_SIZE,
        va="center",
        color=GUIDE_COLOUR,
    )
    colours = (ATOM_COLOUR, SECOND_ATOM_COLOUR)
    for index, (angle, speed, colour) in enumerate(
        zip(TRANSIT_ANGLES, speeds, colours, strict=True)
    ):
        direction = np.array([np.cos(angle), np.sin(angle)])
        start = -half_length * direction
        ax_beam.plot(*np.array([start, -start]).T, color=colour, ls="--", lw=GUIDE_LW)
        entry = start + ATOM_RADIUS * direction
        draw_atom(ax_beam, entry, colour)
        tail = entry + ATOM_RADIUS * direction
        draw_arrow(
            ax_beam, tail, tail + VELOCITY_ARROW_PER_U * speed * direction, colour
        )
        ax_beam.text(
            entry[0],
            entry[1] + np.sign(angle) * (ATOM_RADIUS + LABEL_PAD),
            f"$v_{index + 1}$",
            ha="center",
            va="bottom" if angle > 0 else "top",
            color=colour,
            fontsize=LABEL_SIZE,
        )
    ax_beam.set_title(
        rf"$\Gamma_t = {transit_factor:.3f}\,u/w$", fontsize=EQUATION_SIZE
    )
    for index, (t, p, speed, colour) in enumerate(
        zip(times, populations, speeds, colours, strict=True)
    ):
        ax_pop.plot(t, p, color=colour, label=rf"$v_{index + 1} = {speed:g}\,u$")
    ax_pop.axhline(
        thermal, **TRANSIT_THERMAL_STYLE, label=r"thermal, $\rho_\mathrm{th}$"
    )
    ax_pop.set(xlabel="time (µs)", ylabel="population of F = 2")
    ax_pop.set_title("while crossing the beam", fontsize=LABEL_SIZE)
    ax_pop.legend(fontsize="small", loc="lower left")
    return fig


def draw_spin_atom(ax, nucleus, electron_sign):
    """Draws an atom as a nucleus with its spin up and an electron with spin up or down.

    Args:
        ax: Matplotlib axes.
        nucleus: Centre of the nucleus, data units.
        electron_sign: Direction of the electron spin.
    """
    electron = np.asarray(nucleus) + ELECTRON_OFFSET
    draw_atom(ax, nucleus, NUCLEUS_COLOUR, NUCLEUS_RADIUS)
    draw_spin(ax, nucleus, 1, LEVEL_COLOUR, NUCLEAR_ARROW)
    draw_atom(ax, electron, ATOM_COLOUR, ELECTRON_RADIUS)
    draw_spin(ax, electron, electron_sign, ATOM_COLOUR, ELECTRON_ARROW)


def draw_spin_collision(ax):
    """Draws two atoms before (top row) and after (bottom row) a spin-exchange collision."""
    new_cartoon(ax, SPIN_PAIR_XLIM, SPIN_PAIR_YLIM)
    for y, signs in zip(
        (SPIN_ROW_GAP, 0.0), (SPIN_ELECTRONS_BEFORE, SPIN_ELECTRONS_AFTER), strict=True
    ):
        for (x, y0), sign in zip(SPIN_NUCLEI, signs, strict=True):
            draw_spin_atom(ax, (x, y0 + y), sign)
    middle = np.mean([x for x, _ in SPIN_NUCLEI]) + ELECTRON_OFFSET[0] / 2
    top, bottom = SPIN_ROW_GAP - NUCLEUS_RADIUS - LABEL_PAD, NUCLEUS_RADIUS + LABEL_PAD
    draw_arrow(ax, (middle, top), (middle, bottom), COLLISION_COLOUR)
    ax.text(
        middle + LABEL_PAD,
        np.mean([top, bottom]),
        "collision",
        va="center",
        fontsize=LABEL_SIZE,
        color=COLLISION_COLOUR,
    )
    ax.set_title(r"$m_I$ kept, $\mathbf{S}$ exchanged", fontsize=EQUATION_SIZE)


def draw_zeeman_ladder(ax, levels, width):
    """Draws Zeeman sublevels, one bar per m at x = m, each level labelled F on the right.

    Args:
        ax: Matplotlib axes.
        levels: F mapped to the height of its sublevels, data units.
        width: Bar length of a sublevel, data units.
    """
    for f, y in levels.items():
        for m in range(-f, f + 1):
            draw_level(ax, (m - width / 2, m + width / 2), y)
        ax.text(f + width, y, f"F = {f}", va="center", fontsize=LABEL_SIZE)
    top = max(levels)
    for m in range(-top, top + 1):
        ax.text(
            m,
            SPIN_M_LABEL_Y,
            f"{m:+d}" if m else "0",
            ha="center",
            va="center",
            fontsize=LABEL_SIZE,
            color=GUIDE_COLOUR,
        )
    ax.text(
        -top - width,
        SPIN_M_LABEL_Y,
        "$m$",
        ha="right",
        va="center",
        fontsize=LABEL_SIZE,
        color=GUIDE_COLOUR,
    )


def spin_exchange_figure(rates, rate_text):
    """Spin exchange: electrons swap spins, nuclei keep theirs; the rates out of F = 2, m = 2.

    Args:
        rates: (F, m) mapped to the rate text of the transfer from F = 2, m = 2 to (F, m).
        rate_text: Mathtext of the spin-exchange rate.

    Returns:
        The figure.
    """
    fig, (ax_pair, ax_ladder) = plt.subplots(
        1, 2, figsize=SPIN_SIZE, width_ratios=TWO_PANELS, layout="constrained"
    )
    draw_spin_collision(ax_pair)
    new_cartoon(ax_ladder, SPIN_LADDER_XLIM, SPIN_LADDER_YLIM)
    draw_zeeman_ladder(ax_ladder, SPIN_LADDER_Y, SPIN_SUBLEVEL_WIDTH)
    top = max(SPIN_LADDER_Y)
    source = np.array([top, SPIN_LADDER_Y[top]])
    draw_atom(ax_ladder, source, ATOM_COLOUR)
    for (f, m), text in rates.items():
        end = np.array([m, SPIN_LADDER_Y[f]])
        mid = np.mean([source, end], axis=0)
        if (
            f == top
        ):  # neighbour of the same F: an arc above the bars, labelled above it
            draw_arrow(
                ax_ladder,
                source - [ATOM_RADIUS, 0.0],
                end,
                COLLISION_COLOUR,
                bend=SPIN_SAME_F_BEND,
            )
            ax_ladder.text(
                mid[0],
                mid[1] + SPIN_SAME_F_BEND / 2,
                text,
                ha="center",
                va="bottom",
                fontsize=LABEL_SIZE,
                color=COLLISION_COLOUR,
            )
        else:  # other F: a straight arrow, labelled right of its lower half
            draw_arrow(ax_ladder, source - [ATOM_RADIUS, 0.0], end, COLLISION_COLOUR)
            ax_ladder.text(
                mid[0] + LABEL_PAD,
                mid[1],
                text,
                ha="left",
                va="top",
                fontsize=LABEL_SIZE,
                color=COLLISION_COLOUR,
            )
    ax_ladder.set_title(rate_text, fontsize=EQUATION_SIZE)
    return fig


def trapping_figure(closure_text, light_text):
    """Radiation trapping: fluorescence is absorbed again and re-emitted from atom to atom.

    Args:
        closure_text: Mathtext of the self-consistent trapping rate.
        light_text: What the trapped light is, one short line.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=TRAP_SIZE, layout="constrained")
    new_cartoon(
        ax, (-TRAP_EXTENT, TRAP_EXTENT + TRAP_TEXT_X), (-TRAP_EXTENT, TRAP_EXTENT)
    )
    draw_beam_section(ax, UNIT_WAIST, TRAP_EXTENT)
    for start, end in itertools.pairwise(TRAP_CHAIN):
        start, end = np.asarray(start), np.asarray(end)
        gap = (ATOM_RADIUS + LABEL_PAD) * (end - start) / np.hypot(*(end - start))
        draw_wavy_arrow(ax, start + gap, end - gap)
    for atom in TRAP_CHAIN:
        draw_atom(ax, atom, ATOM_COLOUR)
    ax.text(
        TRAP_EXTENT + LABEL_PAD,
        TRAP_TEXT_Y[0],
        closure_text,
        fontsize=EQUATION_SIZE,
        va="center",
    )
    ax.text(
        TRAP_EXTENT + LABEL_PAD,
        TRAP_TEXT_Y[1],
        light_text,
        fontsize=LABEL_SIZE,
        va="center",
    )
    return fig


def reciprocal(x):
    """1/x, inf at 0 without a warning: the forward and inverse map of a rate-to-time axis."""
    with np.errstate(divide="ignore"):
        return 1.0 / np.asarray(x, dtype=float)


def draw_scale_stems(ax, values):
    """Draws each value as a stem on a logarithmic axis, labels alternating in height and side.

    Args:
        ax: Matplotlib axes, log x.
        values: Mathtext label of each quantity mapped to its value, in increasing order.
    """
    for index, (label, value) in enumerate(values.items()):
        height = SCALE_LABEL_HEIGHTS[index % len(SCALE_LABEL_HEIGHTS)]
        ax.plot([value, value], [0.0, height], color=LEVEL_COLOUR, lw=GUIDE_LW)
        ax.plot(
            value, 0.0, "o", color=LEVEL_COLOUR, ms=SCALE_MARKER_SIZE, clip_on=False
        )
        ax.text(
            value,
            height,
            label,
            ha=SCALE_LABEL_SIDES[index % len(SCALE_LABEL_SIDES)],
            va="bottom",
            fontsize=LABEL_SIZE,
        )


def draw_scale_groups(ax, values, groups):
    """Shades each group of values with a light band, named at the top.

    Args:
        ax: Matplotlib axes, log x.
        values: Mathtext label of each quantity mapped to its value.
        groups: Name of each group mapped to the labels of its values, in increasing order.
    """
    for (name, members), shade in zip(groups.items(), itertools.cycle(BAND_COLOURS)):
        low, high = (
            values[members[0]] / SCALE_GROUP_WIDTH,
            values[members[-1]] * SCALE_GROUP_WIDTH,
        )
        ax.axvspan(low, high, color=shade, zorder=BEAM_Z)
        ax.text(
            np.sqrt(low * high),
            SCALE_GROUP_Y,
            name,
            ha="center",
            va="top",
            fontsize=LABEL_SIZE,
        )


def draw_scale_ratio(ax, low, high):
    """Draws a double arrow from low to high on a logarithmic axis, labelled with high / low.

    Args:
        ax: Matplotlib axes, log x.
        low: Smaller value.
        high: Larger value.
    """
    draw_arrow(
        ax,
        (low, SCALE_RATIO_Y),
        (high, SCALE_RATIO_Y),
        GUIDE_COLOUR,
        style="<|-|>",
        lw=GUIDE_LW,
    )
    ax.text(
        np.sqrt(low * high),
        SCALE_RATIO_Y + LABEL_PAD,
        rf"$\times\,{high / low:.0f}$",
        ha="center",
        va="bottom",
        fontsize=LABEL_SIZE,
    )


def scales_figure(values, groups, limits, xlabel):
    """Scales: values on one logarithmic axis, grouped, with the ratio of the first two groups.

    An arrow from the largest value of the first group to the smallest of the second is
    labelled with their ratio.

    Args:
        values: Mathtext label of each quantity mapped to its value, in increasing order.
        groups: Name of each group mapped to the labels of its values, in increasing order.
        limits: (left, right) of the axis.
        xlabel: Axis label, with the unit.

    Returns:
        The figure and its axes.
    """
    fig, ax = plt.subplots(figsize=SCALE_SIZE, layout="constrained")
    draw_scale_stems(ax, values)
    draw_scale_groups(ax, values, groups)
    members = list(groups.values())
    draw_scale_ratio(ax, values[members[0][-1]], values[members[1][0]])
    ax.set(xscale="log", xlim=limits, ylim=(0.0, 1.0), yticks=[], xlabel=xlabel)
    for side in ("left", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def rate_scales_figure(rates, groups):
    """Rate scales: the rates on one logarithmic axis, grouped, with the times 1/rate on top.

    An arrow from the fastest rate of the first group to the slowest of the second is
    labelled with their ratio.

    Args:
        rates: Mathtext label of each process mapped to its rate, s^-1, in increasing order.
        groups: Name of each group mapped to the labels of its rates, in increasing order.

    Returns:
        The figure.
    """
    fig, ax = scales_figure(rates, groups, SCALE_LIMITS, "rate (s⁻¹)")
    top = ax.secondary_xaxis("top", functions=(reciprocal, reciprocal))
    top.set_xlabel("time 1/rate (s)")
    return fig


def length_scales_figure(lengths, groups, title):
    """Length scales: the lengths on one logarithmic axis, grouped, with a ratio arrow.

    Args:
        lengths: Mathtext label of each length mapped to its value, m, in increasing order.
        groups: Name of each group mapped to the labels of its lengths, in increasing order;
            the arrow runs from the longest of the first group to the shortest of the second.
        title: Mathtext above the axis.

    Returns:
        The figure.
    """
    fig, ax = scales_figure(lengths, groups, LENGTH_LIMITS, "length (m)")
    ax.set_title(title, fontsize=EQUATION_SIZE)
    return fig


def draw_wall(ax, radius):
    """Draws the cell wall in a cross-section, a black circle centred on 0.

    Args:
        ax: Matplotlib axes.
        radius: Inner cell radius, data units.

    Returns:
        The circle, to clip paths to the cell.
    """
    wall = Circle((0.0, 0.0), radius, fill=False, lw=LEVEL_LW, edgecolor=LEVEL_COLOUR)
    ax.add_patch(wall)
    return wall


def draw_scale_bar(ax, start, length, label, pad, style="|-|"):
    """Draws a horizontal scale bar from start, labelled on its right.

    Args:
        ax: Matplotlib axes.
        start: Left end, data units.
        length: Bar length, data units.
        label: Text right of the bar.
        pad: Gap between the bar and its label, data units.
        style: Matplotlib arrow style of the bar and its end caps.
    """
    x, y = start
    draw_arrow(ax, (x, y), (x + length, y), LEVEL_COLOUR, style=style, lw=GUIDE_LW)
    ax.text(x + length + pad, y, label, va="center", fontsize=LABEL_SIZE)


def zoom_window(path, free_path):
    """Square window around the first ZOOM_COLLISIONS collisions of path, with a margin of ell.

    Args:
        path: Positions of the atom at its start, its collisions and the wall, mm, shape (n, 2).
        free_path: Mean free path ell, mm.

    Returns:
        (centre, half side) of the window, mm.
    """
    head = path[: ZOOM_COLLISIONS + 1]
    low, high = head.min(axis=0), head.max(axis=0)
    return (low + high) / 2, ((high - low).max() + 2 * free_path) / 2


def draw_zoom_window(ax, window, zorder, colour, lw, ls="-"):
    """Draws the square zoom window.

    Args:
        ax: Matplotlib axes.
        window: (centre, half side) of the window, mm.
        zorder: Drawing order.
        colour: Edge colour.
        lw: Edge width, pt.
        ls: Line style.
    """
    centre, half = window
    ax.add_patch(
        Rectangle(
            centre - half,
            2 * half,
            2 * half,
            fill=False,
            ls=ls,
            lw=lw,
            edgecolor=colour,
            zorder=zorder,
        )
    )


def draw_zoom_connectors(fig, ax_cell, ax_zoom, window):
    """Draws two thin lines from the right corners of the window to the left corners of the zoom panel.

    Args:
        fig: Matplotlib figure.
        ax_cell: Axes holding the window, data coordinates.
        ax_zoom: Axes showing the window.
        window: (centre, half side) of the window, mm.
    """
    centre, half = window
    for sign in (-1, 1):
        fig.add_artist(
            ConnectionPatch(
                (centre[0] + half, centre[1] + sign * half),
                (0.0, 1.0 if sign > 0 else 0.0),
                "data",
                "axes fraction",
                axesA=ax_cell,
                axesB=ax_zoom,
                color=WINDOW_COLOUR,
                lw=GUIDE_LW,
            )
        )


def draw_transport_cell(ax, path, waist, cell_radius, window):
    """Whole cell: beam, wall, the full path without dots, the wall hit and the zoom window.

    Args:
        ax: Matplotlib axes.
        path: Positions of the atom at its start, its collisions and the wall, mm, shape (n, 2).
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.
        window: (centre, half side) of the zoom window, mm.
    """
    extent = TRANSPORT_MARGIN * cell_radius
    new_cartoon(ax, (-extent, extent), (-extent, extent))
    draw_beam_section(ax, waist, cell_radius)
    draw_wall(ax, cell_radius)
    ax.plot(*path.T, color=ATOM_COLOUR, lw=GUIDE_LW)
    ax.plot(
        *path[-1],
        "x",
        color=COLLISION_COLOUR,
        ms=WALL_MARKER_SIZE,
        mew=ARROW_LW,
        zorder=ATOM_Z,
    )
    draw_atom(ax, path[0], ATOM_COLOUR, TRANSPORT_ATOM_RADIUS * cell_radius)
    draw_zoom_window(ax, window, SPIN_Z, WINDOW_COLOUR, WINDOW_LW)


def draw_transport_zoom(ax, path, waist, cell_radius, free_path, window):
    """Zoom: the first ZOOM_COLLISIONS collisions with their dots, the beam and the ell scale bar.

    Args:
        ax: Matplotlib axes.
        path: Positions of the atom at its start, its collisions and the wall, mm, shape (n, 2).
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.
        free_path: Mean free path ell, mm.
        window: (centre, half side) of the zoom window, mm.
    """
    centre, half = window
    new_cartoon(
        ax, centre[0] + half * np.array([-1, 1]), centre[1] + half * np.array([-1, 1])
    )
    draw_beam_section(ax, waist, cell_radius)
    head = path[: ZOOM_COLLISIONS + 1]
    ax.plot(*head.T, color=ATOM_COLOUR, lw=ARROW_LW)
    ax.plot(*head[1:].T, "o", color=COLLISION_COLOUR, ms=MARKER_SIZE, zorder=ATOM_Z)
    draw_atom(ax, path[0], ATOM_COLOUR, 2 * half * ZOOM_ATOM_RADIUS)
    draw_zoom_window(ax, window, GUIDE_Z, GUIDE_COLOUR, GUIDE_LW, "--")
    draw_scale_bar(
        ax,
        (
            centre[0] - half + ZOOM_BAR_X * free_path,
            centre[1] - half + ZOOM_BAR_Y * free_path,
        ),
        free_path,
        rf"$\ell$ = {free_path:.2f} mm",
        LABEL_PAD * 2 * half,
    )


def draw_transport_text(ax, waist, cell_radius, rate_text):
    """Text lines below the zoom panel, in axes coordinates.

    Args:
        ax: Matplotlib axes, blank.
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.
        rate_text: Mathtext of the mean free path and the collision rate.
    """
    ax.axis("off")
    lines = (
        rate_text,
        f"beam: $w$ = {waist:.2f} mm",
        f"wall: $R$ = {cell_radius:.1f} mm, thermal again",
        "collisions: dots",
    )
    for index, (y, line) in enumerate(zip(TRANSPORT_TEXT_Y, lines, strict=True)):
        ax.text(
            TRANSPORT_TEXT_X,
            y,
            line,
            va="center",
            transform=ax.transAxes,
            fontsize=EQUATION_SIZE if index == 0 else LABEL_SIZE,
        )


def transport_figure(path, waist, cell_radius, free_path, rate_text):
    """Transport: an atom pumped in the beam flies out of it, colliding every ~ell, to the wall.

    Left, the whole path to the wall; right, its first ZOOM_COLLISIONS collisions to scale.

    Args:
        path: Positions of the atom at its start, its collisions and the wall, mm, shape (n, 2).
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.
        free_path: Mean free path ell = u / gamma_c, mm.
        rate_text: Mathtext of the mean free path and the collision rate.

    Returns:
        The figure.
    """
    fig, axes = plt.subplot_mosaic(
        [["cell", "zoom"], ["cell", "text"]],
        figsize=TRANSPORT_SIZE,
        layout="constrained",
        width_ratios=TRANSPORT_WIDTHS,
        height_ratios=TRANSPORT_HEIGHTS,
    )
    window = zoom_window(path, free_path)
    draw_transport_cell(axes["cell"], path, waist, cell_radius, window)
    draw_transport_zoom(axes["zoom"], path, waist, cell_radius, free_path, window)
    draw_zoom_connectors(fig, axes["cell"], axes["zoom"], window)
    draw_transport_text(axes["text"], waist, cell_radius, rate_text)
    return fig


def draw_optic(ax, xy, slope):
    """Draws a mirror or a beam splitter seen from above, as a short bar at 45 degrees.

    Args:
        ax: Matplotlib axes.
        xy: Centre, data units.
        slope: RISING for a bar rising to the right, FALLING for one falling.
    """
    half = np.array([SETUP_OPTIC_HALF, slope * SETUP_OPTIC_HALF])
    ax.plot(
        *np.array([np.subtract(xy, half), np.add(xy, half)]).T,
        color=LEVEL_COLOUR,
        lw=LEVEL_LW,
    )


def draw_ray(ax, points, colour, lw):
    """Draws a laser beam along a broken line, with a head halfway along each segment.

    Args:
        ax: Matplotlib axes.
        points: Corners of the beam, in the order the light runs, data units.
        colour: Matplotlib colour of the beam.
        lw: Line width, pt.
    """
    for start, end in itertools.pairwise(points):
        ax.plot(*np.array([start, end]).T, color=colour, lw=lw, zorder=GUIDE_Z)
        draw_arrow(ax, start, np.mean([start, end], axis=0), colour, lw=lw)


def draw_label(ax, xy, text, colour=LEVEL_COLOUR, va="center"):
    """Writes a centred label.

    Args:
        ax: Matplotlib axes.
        xy: Anchor, data units.
        text: The label.
        colour: Text colour.
        va: Vertical alignment of the text on its anchor.
    """
    ax.text(*xy, text, ha="center", va=va, fontsize=LABEL_SIZE, color=colour)


def setup_hardware(ax):
    """Draws the laser, the splitter, the mirrors, the cell and the photodiode of the SAS setup.

    Args:
        ax: Matplotlib axes.
    """
    x0, x1, y, half = SETUP_LASER
    ax.add_patch(Rectangle((x0, y - half), x1 - x0, 2 * half, color=LEVEL_COLOUR))
    draw_label(ax, (np.mean([x0, x1]), y - half - LABEL_PAD), r"laser, $\nu$", va="top")
    draw_optic(ax, (SETUP_SPLITTER_X, y), RISING)
    draw_optic(ax, (SETUP_SPLITTER_X, SETUP_PROBE_Y), RISING)
    draw_optic(ax, (SETUP_MIRROR_X, y), RISING)
    draw_optic(ax, (SETUP_MIRROR_X, SETUP_PUMP_Y), FALLING)
    left, right, bottom, top = SETUP_CELL
    ax.add_patch(
        Rectangle(
            (left, bottom),
            right - left,
            top - bottom,
            fill=False,
            lw=ARROW_LW,
            edgecolor=LEVEL_COLOUR,
        )
    )
    draw_label(
        ax, (np.mean([left, right]), top + LABEL_PAD), "cell (Rb vapour)", va="bottom"
    )
    corner_x, corner_y, width, height = SETUP_DIODE
    ax.add_patch(Rectangle((corner_x, corner_y), width, height, color=LEVEL_COLOUR))
    draw_label(ax, (corner_x + width / 2, corner_y - LABEL_PAD), "photodiode", va="top")


def setup_figure(equation):
    """SAS setup: a strong pump and a weak probe cross the cell in opposite directions.

    Args:
        equation: Mathtext of the frequencies of the two beams in the frame of the atom.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=SETUP_SIZE, layout="constrained")
    new_cartoon(ax, SETUP_XLIM, SETUP_YLIM)
    setup_hardware(ax)
    laser_end, axis = SETUP_LASER[1], SETUP_LASER[2]
    pump = [
        (laser_end, axis),
        (SETUP_MIRROR_X, axis),
        (SETUP_MIRROR_X, SETUP_PUMP_Y),
        (SETUP_PUMP_END, SETUP_PUMP_Y),
    ]
    draw_ray(ax, pump, LASER_COLOUR, PUMP_LW)
    probe = [
        (SETUP_SPLITTER_X, axis),
        (SETUP_SPLITTER_X, SETUP_PROBE_Y),
        (SETUP_DIODE[0], SETUP_PROBE_Y),
    ]
    draw_ray(ax, probe, WEAK_LIGHT_COLOUR, PROBE_LW)
    draw_label(
        ax,
        (np.mean([SETUP_CELL[1], SETUP_MIRROR_X]), SETUP_PUMP_Y + LABEL_PAD),
        "pump",
        LASER_COLOUR,
        "bottom",
    )
    draw_label(
        ax,
        (np.mean([SETUP_SPLITTER_X, SETUP_CELL[0]]), SETUP_PROBE_Y - LABEL_PAD),
        "probe",
        WEAK_LIGHT_COLOUR,
        "top",
    )
    draw_atom(ax, SETUP_ATOM, ATOM_COLOUR, SETUP_ATOM_RADIUS)
    tip = (SETUP_ATOM[0] + SETUP_VELOCITY, SETUP_ATOM[1])
    draw_arrow(ax, (SETUP_ATOM[0] + SETUP_ATOM_RADIUS, SETUP_ATOM[1]), tip, ATOM_COLOUR)
    ax.text(
        tip[0] + LABEL_PAD,
        tip[1],
        "$v$",
        va="center",
        fontsize=LABEL_SIZE,
        color=ATOM_COLOUR,
    )
    draw_label(ax, (np.mean(SETUP_XLIM), SETUP_EQUATION_Y), equation)
    return fig


def draw_class(ax, x, frequency, shift, label):
    """Draws the pump and probe arrows of one velocity class, and names the class below.

    Args:
        ax: Matplotlib axes.
        x: Abscissa of the pump arrow; the probe arrow is CLASSES_PAIR_GAP to its right.
        frequency: Laser frequency nu, as a height.
        shift: Doppler shift v / lambda of the class, as a height.
        label: Name of the class.
    """
    draw_arrow(
        ax, (x, CLASSES_GROUND_Y), (x, frequency + shift), LASER_COLOUR, lw=PUMP_LW
    )
    probe_x = x + CLASSES_PAIR_GAP
    draw_arrow(
        ax,
        (probe_x, CLASSES_GROUND_Y),
        (probe_x, frequency - shift),
        WEAK_LIGHT_COLOUR,
        lw=PROBE_LW,
    )
    draw_label(
        ax,
        (x + CLASSES_PAIR_GAP / 2, CLASSES_GROUND_Y - LABEL_PAD),
        label,
        ATOM_COLOUR,
        "top",
    )


def class_levels(ax, title):
    """Draws the ground level and the two excited levels of a velocity-class panel.

    Args:
        ax: Matplotlib axes.
        title: Panel title.
    """
    new_cartoon(ax, CLASSES_XLIM, CLASSES_YLIM)
    draw_level(ax, CLASSES_LEVEL_X, CLASSES_GROUND_Y, "$F$")
    for index, y in enumerate(CLASSES_EXCITED_Y, start=1):
        draw_level(ax, CLASSES_LEVEL_X, y, f"$F'_{index}$")
    ax.set_title(title, fontsize=LABEL_SIZE)


def classes_figure(equations):
    """Velocity classes: the Lamb dip at v = 0 and the crossover halfway between two lines.

    Args:
        equations: Mathtext of the resonance conditions of the probe and the pump.

    Returns:
        The figure.
    """
    fig, (ax_dip, ax_cross) = plt.subplots(
        1, 2, figsize=CLASSES_SIZE, layout="constrained"
    )
    low, high = CLASSES_EXCITED_Y
    class_levels(ax_dip, r"Lamb dip, $\nu = \nu_1$")
    draw_class(ax_dip, CLASSES_DIP_X, low, 0.0, "$v = 0$")
    class_levels(ax_cross, r"crossover, $\nu = (\nu_1 + \nu_2)/2$")
    middle, shift = np.mean(CLASSES_EXCITED_Y), (high - low) / 2
    draw_level(ax_cross, CLASSES_LEVEL_X, middle, r"$\nu$", GUIDE_COLOUR, "--")
    for x, sign, label in zip(CLASSES_CROSS_X, (1, -1), ("$+v$", "$-v$"), strict=True):
        draw_class(ax_cross, x, middle, sign * shift, label)
    beams = ((LASER_COLOUR, PUMP_LW), (WEAK_LIGHT_COLOUR, PROBE_LW))
    handles = [Line2D([], [], color=colour, lw=lw) for colour, lw in beams]
    fig.legend(
        handles,
        ["pump", "probe"],
        loc="outside upper center",
        ncols=len(handles),
        frameon=False,
    )
    fig.supxlabel(equations, fontsize=EQUATION_SIZE)
    return fig


def pumping_figure(branching, notes, equations):
    """Hyperfine pumping: the pump on F' = 2 empties F = 2 into the dark F = 1; transit refills.

    Args:
        branching: (F', F) mapped to the label of the decay F' -> F, for F' = 3 and 2.
        notes: Text lines right of the ladder.
        equations: Mathtext lines under the ladder.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=PUMPING_SIZE, layout="constrained")
    new_cartoon(ax, DECAY_XLIM, PUMPING_YLIM)
    draw_hyperfine_ladder(ax, "pump")
    for fp, x in PUMPING_COLUMN_X.items():
        draw_drive(ax, fp, x, PUMPING_SPREAD, branching, PUMP_LW)
    dark_y = DECAY_GROUND_Y[1] + ATOM_RADIUS
    for x in PUMPING_DARK_X:
        draw_atom(ax, (x, dark_y), ATOM_COLOUR)
    draw_label(
        ax,
        (np.mean(PUMPING_DARK_X), DECAY_GROUND_Y[1] - LABEL_PAD),
        "dark to the pump",
        ATOM_COLOUR,
        "top",
    )
    ground = sorted(DECAY_GROUND_Y.values())
    draw_arrow(
        ax,
        (PUMPING_BRACKET_X, ground[0]),
        (PUMPING_BRACKET_X, ground[-1]),
        GUIDE_COLOUR,
        "|-|",
        GUIDE_LW,
    )
    middle = np.mean(ground)
    draw_arrow(
        ax,
        (PUMPING_BRACKET_X, middle),
        (PUMPING_THERMAL_X, middle),
        ATOM_COLOUR,
        "<|-|>",
    )
    draw_label(
        ax,
        (np.mean([PUMPING_BRACKET_X, PUMPING_THERMAL_X]), middle + LABEL_PAD),
        r"$\Gamma_t$",
        ATOM_COLOUR,
        "bottom",
    )
    ax.text(
        PUMPING_THERMAL_X + LABEL_PAD,
        middle,
        "thermal\nvapour",
        va="center",
        fontsize=LABEL_SIZE,
        color=ATOM_COLOUR,
    )
    for y, line in zip(DECAY_TEXT_Y, notes, strict=True):
        ax.text(DECAY_TEXT_X, y, line, va="center", fontsize=EQUATION_SIZE)
    for y, line in zip(PUMPING_EQUATION_Y, equations, strict=True):
        draw_label(ax, (np.mean(DECAY_XLIM), y), line)
    return fig


def draw_wave(ax, x_span, y, amplitude):
    """Draws light as a sine of unit period along x, in the laser colour.

    Args:
        ax: Matplotlib axes.
        x_span: (start, end) of the wave, data units.
        y: Axis of the wave, data units.
        amplitude: Half height, data units.
    """
    x = np.linspace(*x_span, DENSE_WAVE_POINTS)
    ax.plot(x, y + amplitude * np.sin(TURN * x), color=LASER_COLOUR, lw=ARROW_LW)


def dense_atoms_figure(atoms, near_field, bars, lines):
    """Dense vapour: the atoms of a thin slice of the gas against the wavelength, to scale.

    Lengths are in units of the wavelength lambda: the wave above the slice has period 1.

    Args:
        atoms: Atom positions in the slice, (n, 2), within [0, DENSE_SPAN] on both axes.
        near_field: Radius 1/k of the circle around the atom nearest the middle, in lambda.
        bars: Label of each scale bar under the slice mapped to its length, in lambda.
        lines: Text lines right of the slice.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=DENSE_SIZE, layout="constrained")
    new_cartoon(ax, DENSE_XLIM, DENSE_YLIM)
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            DENSE_SPAN,
            DENSE_SPAN,
            fill=False,
            lw=GUIDE_LW,
            edgecolor=GUIDE_COLOUR,
        )
    )
    for xy in atoms:
        draw_atom(ax, xy, ATOM_COLOUR, DENSE_ATOM_RADIUS)
    middle = atoms[np.argmin(np.hypot(*(atoms - DENSE_SPAN / 2).T))]
    ax.add_patch(
        Circle(
            middle,
            near_field,
            fill=False,
            ls="--",
            lw=GUIDE_LW,
            edgecolor=GUIDE_COLOUR,
            zorder=GUIDE_Z,
        )
    )
    draw_wave(ax, (0.0, DENSE_SPAN), DENSE_WAVE_Y, DENSE_WAVE_AMPLITUDE)
    ax.text(
        DENSE_SPAN + LABEL_PAD,
        DENSE_WAVE_Y,
        r"light, $\lambda$",
        va="center",
        fontsize=LABEL_SIZE,
        color=LASER_COLOUR,
    )
    for y, (label, length) in zip(DENSE_BAR_Y, bars.items(), strict=True):
        draw_scale_bar(ax, (0.0, y), length, label, LABEL_PAD, DENSE_BAR_STYLE)
    for y, line in zip(DENSE_TEXT_Y, lines, strict=True):
        ax.text(DENSE_TEXT_X, y, line, va="center", fontsize=EQUATION_SIZE)
    return fig


def wing_figure(detuning, absorption, natural, laser, impact_edge, share_text):
    """Self-broadened wing: the absorption near the laser, with and without self-broadening.

    Args:
        detuning: Detunings, GHz, increasing.
        absorption: Absorption coefficient of the model at each detuning, m^-1.
        natural: The same without self-broadening, m^-1.
        laser: Laser detuning, GHz.
        impact_edge: Detuning below which the impact regime ends, GHz.
        share_text: Label of the self-broadened share of the absorption at the laser.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=WING_SIZE, layout="constrained")
    ax.axvspan(detuning[0], impact_edge, color=WING_BAND, zorder=BEAM_Z)
    ax.text(
        np.mean([detuning[0], impact_edge]),
        WING_BAND_LABEL_Y,
        "outside the\nimpact regime",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=LABEL_SIZE,
    )
    ax.semilogy(
        detuning,
        absorption,
        color=ATOM_COLOUR,
        lw=ARROW_LW,
        label=r"model, $\Gamma + \Gamma_\mathrm{self}$",
    )
    ax.semilogy(
        detuning, natural, **WING_NATURAL_STYLE, label=r"natural wing only, $\Gamma$"
    )
    ax.axvline(laser, color=LASER_COLOUR, lw=ARROW_LW, label="laser")
    low, high = (
        np.interp(laser, detuning, natural),
        np.interp(laser, detuning, absorption),
    )
    draw_arrow(ax, (laser, low), (laser, high), COLLISION_COLOUR, style="<|-|>")
    ax.text(
        laser + LABEL_PAD,
        low,
        share_text,
        va="top",
        fontsize=LABEL_SIZE,
        color=COLLISION_COLOUR,
    )
    ax.set(
        xlim=(detuning[0], detuning[-1]),
        xlabel=f"detuning from F = 2 → F{PRIME} = 3 (GHz)",
        ylabel=r"$\alpha$ (m⁻¹)",
    )
    ax.legend(fontsize="small", loc="lower right")
    return fig


def draw_photon(ax, x, y_from, y_to, colour, label):
    """Draws a vertical photon from one height to another, labelled on its right.

    Args:
        ax: Matplotlib axes.
        x: Abscissa, data units.
        y_from: Tail height, data units.
        y_to: Head height, data units.
        colour: Colour of the photon and its label.
        label: Text right of the photon.
    """
    draw_wavy_arrow(ax, (x, y_from), (x, y_to), colour)
    ax.text(
        x + LABEL_PAD + WAVE_AMPLITUDE,
        np.mean([y_from, y_to]),
        label,
        va="center",
        fontsize=LABEL_SIZE,
        color=colour,
    )


def source_figure(rayleigh_text, line_text, equation):
    """Trapping source: a laser excitation is scattered at the laser or moved onto the line.

    The laser, its virtual level, its detuning and the Rayleigh photon are in the laser
    colour; the collision is the only grey arrow and the photon on the line the only blue.

    Args:
        rayleigh_text: Label of the Rayleigh photon, re-emitted at the laser frequency.
        line_text: Label of the photon emitted on the line after a collision.
        equation: Two lines of mathtext right of the levels.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=SOURCE_SIZE, layout="constrained")
    new_cartoon(ax, SOURCE_XLIM, SOURCE_YLIM)
    draw_level(ax, SOURCE_LEVEL_X, SOURCE_GROUND_Y, "$g$")
    draw_level(ax, SOURCE_LEVEL_X, SOURCE_EXCITED_Y, "$e$")
    draw_level(ax, SOURCE_LEVEL_X, SOURCE_VIRTUAL_Y, colour=LASER_COLOUR, ls="--")
    draw_arrow(
        ax,
        (SOURCE_LASER_X, SOURCE_GROUND_Y),
        (SOURCE_LASER_X, SOURCE_VIRTUAL_Y),
        LASER_COLOUR,
    )
    ax.text(
        SOURCE_LASER_X - LABEL_PAD,
        np.mean([SOURCE_GROUND_Y, SOURCE_VIRTUAL_Y]),
        r"laser $\omega_L$",
        rotation=VERTICAL,
        ha="right",
        va="center",
        fontsize=LABEL_SIZE,
        color=LASER_COLOUR,
    )
    draw_gap(
        ax, SOURCE_GAP_X, SOURCE_EXCITED_Y, SOURCE_VIRTUAL_Y, r"$\Delta$", LASER_COLOUR
    )
    draw_photon(
        ax,
        SOURCE_RAYLEIGH_X,
        SOURCE_VIRTUAL_Y,
        SOURCE_GROUND_Y,
        LASER_COLOUR,
        rayleigh_text,
    )
    draw_arrow(
        ax,
        (SOURCE_COLLISION_X, SOURCE_VIRTUAL_Y),
        (SOURCE_COLLISION_X, SOURCE_EXCITED_Y),
        COLLISION_COLOUR,
    )
    ax.text(
        SOURCE_COLLISION_X - LABEL_PAD,
        np.mean([SOURCE_VIRTUAL_Y, SOURCE_EXCITED_Y]),
        "collision",
        ha="right",
        va="center",
        fontsize=LABEL_SIZE,
        color=COLLISION_COLOUR,
    )
    draw_photon(
        ax,
        SOURCE_COLLISION_X + SOURCE_PHOTON_DX,
        SOURCE_EXCITED_Y,
        SOURCE_GROUND_Y,
        WEAK_LIGHT_COLOUR,
        line_text,
    )
    for y, line in zip(SOURCE_TEXT_Y, equation, strict=True):
        ax.text(SOURCE_TEXT_X, y, line, va="center", fontsize=EQUATION_SIZE)
    return fig


def draw_walk(ax, path, waist, cell_radius, title):
    """Draws one photon path in the cell section over the beam, clipped at the wall.

    Args:
        ax: Matplotlib axes.
        path: Emitter, then each point of absorption, then the end of the escaping
            flight, mm, shape (n, 2).
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.
        title: Panel title.
    """
    extent = WALK_MARGIN * cell_radius
    new_cartoon(ax, (-extent, extent), (-extent, extent))
    draw_beam_section(ax, waist, cell_radius)
    wall = draw_wall(ax, cell_radius)
    (line,) = ax.plot(*path.T, color=WEAK_LIGHT_COLOUR, lw=WALK_PATH_LW, zorder=ARROW_Z)
    line.set_clip_path(wall)
    draw_atom(ax, path[0], ATOM_COLOUR, WALK_ATOM_RADIUS * cell_radius)
    ax.set_title(title, fontsize=LABEL_SIZE)


def walk_figure(paths, waist, cell_radius):
    """Photon walk: resonance photons carry an excitation from the axis to the wall.

    Args:
        paths: Title of each panel mapped to its path, mm, shape (n, 2); see draw_walk.
        waist: Beam waist w, mm.
        cell_radius: Inner cell radius R, mm.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(
        1, len(paths), figsize=WALK_SIZE, layout="constrained", squeeze=False
    )
    for ax, (title, path) in zip(axes.ravel(), paths.items(), strict=True):
        draw_walk(ax, path, waist, cell_radius, title)
    return fig


def polar(radius, angle):
    """The point at a radius and a direction from the origin.

    Args:
        radius: Distance from the origin, data units.
        angle: Direction from the x axis, rad.

    Returns:
        The point, (2,).
    """
    return radius * np.array([np.cos(angle), np.sin(angle)])


def draw_arc(ax, radius, angles, colour, lw, ls="-"):
    """Draws an arc of a circle centred on 0 between two directions.

    Args:
        ax: Matplotlib axes.
        radius: Radius, data units.
        angles: (start, end) directions of the arc, deg.
        colour: Line colour.
        lw: Line width, pt.
        ls: Line style.
    """
    diameter = DIAMETER_PER_RADIUS * radius
    ax.add_patch(
        Arc(
            (0.0, 0.0),
            diameter,
            diameter,
            theta1=angles[0],
            theta2=angles[1],
            edgecolor=colour,
            lw=lw,
            ls=ls,
            zorder=GUIDE_Z,
        )
    )


def draw_rings(ax, bounds, shades):
    """Draws the rings of a quarter section: shaded bands, dashed boundaries, edges and wall.

    Args:
        ax: Matplotlib axes.
        bounds: Ring boundaries from 0 to the wall, increasing, data units.
        shades: Index of each shaded ring mapped to its fill colour.
    """
    start, end = OPERATOR_QUARTER
    for index, shade in shades.items():
        outer = bounds[index + 1]
        ax.add_patch(
            Wedge(
                (0.0, 0.0),
                outer,
                start,
                end,
                width=outer - bounds[index],
                color=shade,
                zorder=BEAM_Z,
            )
        )
    for radius in bounds[1:-1]:
        draw_arc(ax, radius, OPERATOR_QUARTER, GUIDE_COLOUR, GUIDE_LW, "--")
    for angle in np.deg2rad(OPERATOR_QUARTER):
        ax.plot(
            *np.array([(0.0, 0.0), polar(bounds[-1], angle)]).T,
            color=GUIDE_COLOUR,
            lw=GUIDE_LW,
            zorder=GUIDE_Z,
        )
    draw_arc(ax, bounds[-1], OPERATOR_QUARTER, LEVEL_COLOUR, LEVEL_LW)


def draw_flight(ax, start, end, gap_start, gap_end):
    """Draws a straight photon flight between two points, clear of the atoms at its ends.

    Args:
        ax: Matplotlib axes.
        start: Emitting atom, data units.
        end: Point of absorption, data units.
        gap_start: Length left free at the start, data units.
        gap_end: Length left free at the end, data units.
    """
    along = (end - start) / np.hypot(*(end - start))
    draw_arrow(ax, start + gap_start * along, end - gap_end * along, WEAK_LIGHT_COLOUR)


def label_flight(ax, start, end, text):
    """Writes a label beside a flight, on its left, OPERATOR_FLIGHT_LABEL_AT along it.

    Args:
        ax: Matplotlib axes.
        start: Start of the flight, data units.
        end: End of the flight, data units.
        text: The label.
    """
    along = (end - start) / np.hypot(*(end - start))
    normal = np.array([-along[1], along[0]])
    anchor = start + OPERATOR_FLIGHT_LABEL_AT * (end - start)
    ax.text(
        *(anchor + OPERATOR_LABEL_PAD * normal),
        text,
        ha="right" if normal[0] < 0 else "left",
        va="center",
        fontsize=LABEL_SIZE,
        color=WEAK_LIGHT_COLOUR,
    )


def draw_flights(ax, source, targets, wall, flight_names):
    """Draws an emitting atom, two flights absorbed by atoms and one that reaches the wall.

    Args:
        ax: Matplotlib axes.
        source: Emitting atom, data units.
        targets: Absorbing atoms, the first in ring b, data units.
        wall: Radius of the wall, data units.
        flight_names: Labels of the flight to targets[0] and of the flight to the wall.
    """
    for target in targets:
        draw_flight(ax, source, target, OPERATOR_ATOM_RADIUS, OPERATOR_ATOM_RADIUS)
        draw_atom(ax, target, ATOM_COLOUR, OPERATOR_ATOM_RADIUS)
    label_flight(ax, source, targets[0], flight_names[0])
    draw_flight(
        ax, source, polar(wall, OPERATOR_ESCAPE_ANGLE), OPERATOR_ATOM_RADIUS, 0.0
    )
    ax.text(
        *polar(wall + OPERATOR_LABEL_PAD, OPERATOR_ESCAPE_ANGLE),
        flight_names[1],
        va="center",
        fontsize=LABEL_SIZE,
        color=WEAK_LIGHT_COLOUR,
    )
    draw_atom(ax, source, ATOM_COLOUR, OPERATOR_ATOM_RADIUS)


def operator_figure(bounds, nodes, pair, ring_names, flight_names):
    """Cylinder operator: an atom of ring a emits; a photon is absorbed in ring b or escapes.

    Lengths are in units of the cell radius R. The quarter of the section has the axis in its
    lower left corner and the wall as its arc.

    Args:
        bounds: Ring boundaries from 0 to the wall at 1, increasing.
        nodes: Node radii, one per ring.
        pair: (a, b), the indices of the emitting and of the absorbing ring.
        ring_names: Labels of rings a and b.
        flight_names: Labels of the flight absorbed in ring b and of the flight that
            reaches the wall.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=OPERATOR_SIZE, layout="constrained")
    new_cartoon(ax, OPERATOR_XLIM, OPERATOR_YLIM)
    emitter, absorber = pair
    draw_rings(ax, bounds, {emitter: BAND_COLOURS[0], absorber: BAND_COLOURS[2]})
    ax.plot(
        nodes,
        np.zeros_like(nodes),
        "o",
        color=LEVEL_COLOUR,
        ms=OPERATOR_NODE_SIZE,
        zorder=ATOM_Z,
    )
    for index, name in zip(pair, ring_names, strict=True):
        draw_label(
            ax,
            polar(np.mean(bounds[index : index + 2]), OPERATOR_RING_LABEL_ANGLE),
            name,
        )
    draw_flights(
        ax,
        polar(nodes[emitter], OPERATOR_EMITTER_ANGLE),
        (
            polar(nodes[absorber], OPERATOR_ABSORBER_ANGLE),
            polar(nodes[emitter], OPERATOR_NEAR_ANGLE),
        ),
        bounds[-1],
        flight_names,
    )
    return fig


def draw_tier_text(ax, title, lines):
    """Writes a tier's name above its section and its ingredients below.

    Args:
        ax: Matplotlib axes of one tier.
        title: Panel title.
        lines: Text under the section, one string (may hold newlines).
    """
    ax.set_title(title, fontsize=LABEL_SIZE)
    ax.text(0.0, TIERS_TEXT_Y, lines, ha="center", va="top", fontsize=TIERS_TEXT_SIZE)


def draw_local_atoms(ax):
    """Tier 1: atoms that each answer to the intensity where they sit."""
    for atom in TIERS_LOCAL_ATOMS:
        draw_atom(ax, atom, ATOM_COLOUR)


def draw_population_flow(ax):
    """Tier 2: pumped ground populations flowing out of the beam."""
    for angle in TIERS_FLOW_ANGLES:
        start, end = (polar(radius, angle) for radius in TIERS_FLOW_SPAN)
        draw_arrow(ax, start, end, ATOM_COLOUR)


def draw_test_atoms(ax):
    """Tier 3: test atoms on free flights broken by collisions."""
    for path in TIERS_PATHS:
        corners = np.asarray(path)
        ax.plot(*corners.T, color=ATOM_COLOUR, ls="--", lw=GUIDE_LW, zorder=GUIDE_Z)
        ax.plot(
            *corners[1:-1].T,
            "o",
            color=COLLISION_COLOUR,
            ms=MARKER_SIZE,
            zorder=ARROW_Z,
        )
        draw_atom(ax, corners[-1], ATOM_COLOUR)


def tiers_figure(panels):
    """The tiers: what each medium model puts in a beam cross-section.

    Args:
        panels: (title, text) of tiers 0 to 3, the text under each section.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=TIERS_SIZE, layout="constrained")
    drawers = (None, draw_local_atoms, draw_population_flow, draw_test_atoms)
    for ax, (title, text), drawer in zip(axes, panels, drawers, strict=True):
        new_cartoon(
            ax,
            (-TIERS_EXTENT, TIERS_EXTENT),
            (TIERS_TEXT_Y - TIERS_TEXT_ROOM, TIERS_EXTENT),
        )
        draw_beam_section(ax, UNIT_WAIST, TIERS_EXTENT)
        draw_tier_text(ax, title, text)
        if drawer is not None:  # tier 0 is the beam alone: its medium is three numbers
            drawer(ax)
    return fig
