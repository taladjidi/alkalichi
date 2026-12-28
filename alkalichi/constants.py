"""Physical constants and Rb85/Rb87 D1 and D2 line data, with their sources."""

import math
from dataclasses import dataclass
from fractions import Fraction

# General constants (Steck Rb87 Table 1; eps0 kept as Steck's value, not CODATA 2018).
SPEED_OF_LIGHT = 2.99792458e8  # m/s; exact
VACUUM_PERMITTIVITY = 8.854187817e-12  # F/m; Steck Rb87 Table 1
HBAR = 1.054571817e-34  # J s; Steck Rb87 Table 1
BOLTZMANN = 1.380649e-23  # J/K; Steck Rb87 Table 1
TORR = 101325.0 / 760.0  # Pa per torr
MHZ = 2.0 * math.pi * 1e6  # rad/s per MHz
HZ_PER_MHZ = 1e6  # Hz per MHz
GROUND_J = Fraction(1, 2)  # ground-state electronic angular momentum


@dataclass(frozen=True)
class LineData:
    """Data for one D line of an alkali isotope.

    Attributes:
        excited_j: Excited-state electronic angular momentum J'.
        frequency: Line centroid, Hz.
        decay_rate: Natural decay rate Gamma, rad/s.
        reduced_dipole: Reduced dipole <J||er||J'>, C m.
        excited_shift: Excited F' mapped to its shift in MHz from the excited centroid.
    """

    excited_j: Fraction
    frequency: float
    decay_rate: float
    reduced_dipole: float
    excited_shift: dict[int, float]


@dataclass(frozen=True)
class IsotopeData:
    """Mass, nuclear spin and line data of one alkali isotope.

    Attributes:
        mass: Atomic mass, kg.
        nuclear_spin: Nuclear spin I.
        abundance: Relative natural abundance, fraction of Rb atoms (dimensionless).
        ground_shift: Ground F mapped to its shift in MHz from the ground centroid.
        lines: Line name (e.g. "D2") mapped to its LineData.
    """

    mass: float
    nuclear_spin: Fraction
    abundance: float
    ground_shift: dict[int, float]
    lines: dict[str, LineData]


# Rb87 (source: Steck Rb87 rev 2.3.4 Tables 2, 3, 4 and Figs. 2, 3).
RB87 = IsotopeData(
    mass=1.44316089500e-25,
    nuclear_spin=Fraction(3, 2),
    abundance=0.2783,  # dimensionless; 27.83(2) %, Steck Rb87 Table 2
    ground_shift={1: -4271.676631815181, 2: 2563.005979089109},
    lines={
        "D1": LineData(
            Fraction(1, 2),
            377.107463380e12,
            5.7500 * MHZ,
            2.5377e-29,
            {1: -509.06, 2: 305.44},
        ),
        "D2": LineData(
            Fraction(3, 2),
            384.2304844685e12,
            6.0666 * MHZ,
            3.58424e-29,
            {0: -302.0738, 1: -229.8518, 2: -72.9112, 3: 193.7407},
        ),
    },
)

# Rb85 (source: Steck Rb85 rev 2.3.4 Tables 2, 3, 4 and Figs. 2, 3).
RB85 = IsotopeData(
    mass=1.40999344065e-25,
    nuclear_spin=Fraction(5, 2),
    abundance=0.7217,  # dimensionless; 72.17(2) %, Steck Rb85 Table 2
    ground_shift={2: -1770.8439228, 3: 1264.8885163},
    lines={
        "D1": LineData(
            Fraction(1, 2),
            377.107385690e12,
            5.7500 * MHZ,
            2.5377e-29,
            {2: -210.923, 3: 150.659},
        ),
        "D2": LineData(
            Fraction(3, 2),
            384.230406373e12,
            6.0666 * MHZ,
            3.58425e-29,
            {1: -113.307, 2: -83.955, 3: -20.503, 4: 100.357},
        ),
    },
)

ISOTOPES = {"Rb85": RB85, "Rb87": RB87}


def transition_frequency(isotope: IsotopeData, line: str, f: int, fp: int) -> float:
    """Absolute frequency of the hyperfine transition F -> F' of a D line.

    Args:
        isotope: Isotope data.
        line: "D1" or "D2".
        f: Ground total angular momentum F.
        fp: Excited total angular momentum F'.

    Returns:
        Frequency, Hz.
    """
    data = isotope.lines[line]
    return data.frequency + HZ_PER_MHZ * (
        data.excited_shift[fp] - isotope.ground_shift[f]
    )


# Vapour pressure (Steck 2.3.4 eq. 1).
VAPOUR_A_TORR = 2.881  # dimensionless, log10 of P in torr; Steck 2.3.4 eq. 1
VAPOUR_LIQUID_A = 4.312  # dimensionless, log10 of P in torr; Steck 2.3.4 eq. 1
VAPOUR_SOLID_A = 4.857  # dimensionless, log10 of P in torr; Steck 2.3.4 eq. 1
VAPOUR_LIQUID_B = 4040.0  # K; Steck 2.3.4 eq. 1
VAPOUR_SOLID_B = 4215.0  # K; Steck 2.3.4 eq. 1
MELTING_POINT = 312.45  # K (39.30 C); Steck Rb87 Table 2

# Collision constants.
SELF_BROADENING_PREFACTOR = {"D1": 1.0, "D2": math.sqrt(2.0)}  # Weller 2011 eqs. 2, 3
SAGLE_TRANSIT_FACTOR = math.sqrt(
    2.0 / (math.pi * math.log(2.0))
)  # dimensionless; Sagle 1996, 0.95836
SPIN_EXCHANGE_CROSS_SECTION = (
    2.05e-18  # m^2 (2.05e-14 cm^2); Shuker arXiv:0807.3110 sec. IV.A
)
# Velocity-changing collisions keep the internal state and redraw the velocity; they set
# ballistic vs diffusive transport (tier 2 gamma_c, tier 3 sigma_vc). No thermal Rb-Rb value of
# their own is measured. The default is the BGK rate gamma_c = N sigma_vc v_rel that reproduces
# Rb self-diffusion, sigma_vc = (2/3) sigma_D = 0.86e-18 m^2 at 150 C, rounded up; bracket
# 0.8-3.6e-18 m^2 (the top adds spin-exchange label transport). sigma_D from the Rb2 potentials
# of Strauss et al., PRA 82, 052514 (2010), Tables I-II (https://arxiv.org/pdf/1009.2075);
# calculation: https://github.com/taladjidi/alkalichi/blob/main/docs/research/checks/sigma_vc_transport.py
# The 2.5e-17 m^2 of Skupin et al., PRL 98, 263902 (2007), p. 2
# (https://arxiv.org/pdf/physics/0612200v1#page=2), the default from 2026-12-04 to 2026-12-16,
# is a total cross-section: an upper bound on any collision rate, not a transport one.
VELOCITY_CHANGING_CROSS_SECTION = (
    1.0e-18  # m^2; Rb self-diffusion, sigma_vc_transport.py
)
# Fine-structure mixing 5P3/2 -> 5P1/2 in Rb*-Rb collisions (the excitation hops between the two
# D lines). Rae & Krause, Can. J. Phys. 43, 1574 (1965), https://doi.org/10.1139/p65-149,
# Table IV p. 1587 (measured below 1e-5 torr, without trapping): Q(3/2 -> 1/2) =
# 68 +- 9 A^2 at 87 C, 72 +- 11 A^2 at 107 C (the value closest to 150 C), Z = Q N v_r with
# v_r = sqrt(16 k T / (pi M)) (p. 1581); the reverse Q(1/2 -> 3/2) follows by detailed
# balance, which their Table III (p. 1586) confirms within error.
FINE_STRUCTURE_CROSS_SECTION = (
    7.2e-19  # m^2 (72 A^2); Rae & Krause 1965 Table IV, 107 C
)
# Energy pooling Rb(5P3/2) + Rb(5P3/2) -> Rb(5D) + Rb(5S), d[5D]/dt = k [5P3/2]^2 with
# k = 1.5(6)e-9 cm^3/s at 450 K: Barbier & Cheret, J. Phys. B 16, 3213 (1983), eq. 10 p. 3219,
# https://hal.science/hal-04684233 (measured at [5P3/2] of 1e10 to 1e11 cm^-3).
ENERGY_POOLING_RATE = 1.5e-15  # m^3/s
# Penning ionisation Rb(5D) + Rb(5P3/2) -> Rb+ + e- + Rb(5S) at 450 K, 3.5e-8 cm^3/s: the same paper,
# reaction (e) p. 3220, no error bar. A fit over 7P, 5D and 6P gives 5.6e-14 m^3/s: Cheret et
# al., J. Phys. B 15, 3463 (1982), p. 3474, https://cea.hal.science/cea-01498986.
PENNING_RATE = 3.5e-14  # m^3/s
# 5D5/2 lifetime: Sheng, Perez Galvan & Orozco, https://arxiv.org/abs/0811.4010.
LIFETIME_5D = 238.5e-9  # s
# Share of the radiative decays of a pooled 5D atom that return a 5P3/2 atom,
# (0.67 + 0.33 x 0.76) x 0.65. 5D5/2 decays to 5P3/2 (0.67) or to 6P3/2 (0.33), which reaches
# 5S directly with 0.24 (420 nm) and a 5P level otherwise: Safronova, Williams & Clark, PRA 69,
# 022509 (2004), https://arxiv.org/abs/physics/0307057, Tables I, II, IV. 0.35 of the returned
# atoms land in 5P1/2 (0.30 to 0.40: the same tables with the 5D5/2 : 5D3/2 pooling split
# 1.32 : 1.18 of Mu et al. 2006, https://pubmed.ncbi.nlm.nih.gov/17112020/, abstract only,
# unverified).
POOLING_RETURN = 0.5985  # dimensionless

# Resonant excitation transfer Rb* + Rb -> Rb + Rb* on the 87Rb D2 line, and every other effect of
# the same resonant (C3 / R^3) collisions on the two atoms: the full F-resolved collision kernel of
# the impact limit (Carrington, Stacey & Cooper, J. Phys. B 6, 417 (1973)), with the ground
# hyperfine splitting of the partner kept, computed by the hyperfine engine of
# https://github.com/taladjidi/alkalichi/blob/main/docs/research/checks/excitation_transfer
# (kernel.py, then kernel_analyse.py fit, which writes TRANSFER_KERNEL_FILE). Unchecked against a
# measurement: its k = 1 transfer rate agrees with Gallagher & Lewis, PRA 10, 231 (1974) within
# 20 %. Other isotopes and lines: no kernel (rates.transfer_rates gives 0 there).
TRANSFER_ISOTOPE = "Rb87"  # the only isotope with a kernel
TRANSFER_LINE = "D2"  # the only line with a kernel
TRANSFER_KERNEL_FILE = (
    "rb87_d2_transfer_kernel.npz"  # in alkalichi/data; liouvillian.load_transfer_kernel
)
# K; the kernel is c_0 + x c_1 + x^2 c_2 with x = ln(T / TRANSFER_REFERENCE_TEMPERATURE), fitted on
# 21 temperatures over TRANSFER_TEMPERATURE_RANGE to 1.2e-4 of the largest coefficient (kernel_analyse.py fit)
TRANSFER_REFERENCE_TEMPERATURE = 423.15
TRANSFER_TEMPERATURE_RANGE = (
    300.0,
    500.0,
)  # K; the fit's range: from 60 C (333 K) with margin

# Cell geometry.
CELL_RADIUS = 12.7e-3  # m; inner radius of a 1-inch (25.4 mm) cell, owner input 2026-12-01 (a modelling choice, not measured)


@dataclass(frozen=True)
class DetuningReference:
    """Absolute laser frequency a lab detuning is measured from.

    Attributes:
        line: The D line it sits on, "D1" or "D2".
        frequency: Absolute frequency, Hz.
    """

    line: str
    frequency: float


# Detuning references (owner decisions: D2 2026-12-01, D1 2026-12-04).
DETUNING_REFERENCES = {
    # Hz; Rb87 F=2 -> F'=3, Steck Rb87 Table 3 and Fig. 2
    "F2_F3p": DetuningReference("D2", transition_frequency(RB87, "D2", 2, 3)),
    # Hz; Steck Rb87 Table 3
    "D2_centroid": DetuningReference("D2", RB87.lines["D2"].frequency),
    # Hz; Rb85 F=3 -> F'=2/3 crossover (mean of the two transitions), Steck Rb85 Table 3 and Fig. 2
    "Rb85_co": DetuningReference(
        "D2",
        0.5
        * (
            transition_frequency(RB85, "D2", 3, 2)
            + transition_frequency(RB85, "D2", 3, 3)
        ),
    ),
    # Hz; Rb87 D1 F=2 -> F'=2, Steck Rb87 Table 4 and Fig. 3; the D1 reference (owner 2026-12-04)
    "D1_F2_F2p": DetuningReference("D1", transition_frequency(RB87, "D1", 2, 2)),
    # Hz; Rb87 D1 line centroid, Steck Rb87 Table 4
    "D1_centroid": DetuningReference("D1", RB87.lines["D1"].frequency),
}
DEFAULT_DETUNING_REFERENCE = "F2_F3p"  # owner 2026-12-01
TWO_BEAM_REFERENCES = {
    "D2": "F2_F3p",
    "D1": "D1_F2_F2p",
}  # detuning reference of each line of the two-beam table and of the trapped light's spectra; owner 2026-12-04
