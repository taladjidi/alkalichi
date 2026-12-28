"""Structured elimination of the fast OBE block: reflection split and optical Schur complement.

pumping._eliminate factors the whole fast block D of L = [[A, B], [C, D]] at every node. Two
exact structures make most of that work redundant
(benchmarks/profiles/2026-12-05-pumping-table.md):

- Optical parity. The fast coordinates split into the optical coherences O and the rest E
  (excited populations and coherences, ground hyperfine coherences). A Rabi term couples O
  with E and the slow block only; every other term has no O-E or O-slow block. So A, B_E,
  C_E, D_EE and D_OO depend on the Doppler class (its detunings) alone, and a node enters only
  through Omega_l R^l.
- Reflection. In a basis with magnetic sublevels, m -> -m with level signs (-1)^F c_manifold
  commutes with every term for one choice of the signs c of the excited manifolds (it depends
  on the polarisations). In its +-1 eigenbases L is block diagonal, and each block is
  eliminated alone. When the -1 block carries no row and no thermal part, a symmetric state
  never enters it: fast_split(reduce=True) drops it, and the table keeps one representative
  slow coordinate per mirror pair (Split.orbit maps them back).

Per block, with D_EE factored once per class, a node factors only the optical Schur complement
S_O = D_OO - sum_ab Omega_a Omega_b R^a_OE D_EE^-1 R^b_EO; D^-1 C, B D^-1 and the rows follow
from it and from per-class products. node_pumping returns what pumping._eliminate returns, to
rounding; native_nodes runs the per-item stage in the CPU library (native/cpu/pumping.cpp), which
also returns each item's growth rate and computes the plain Schur complement (K = 1) on request.

A Counters row r that feeds an extra slow coordinate, dn/dt = r x, comes out of the same
elimination: with that coordinate S K^-1 becomes [[S K^-1, 0], [(r_s + r_f Y) K^-1, 0]] (K = 1
likewise), so its generator row is the row r acting on sigma, at the cost of one more
right-hand side instead of another elimination.
"""

import dataclasses
import functools
import itertools
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import scipy.sparse as sparse
from jax import Array

from alkalichi import native
from alkalichi.basis import Basis
from alkalichi.liouvillian import SuperOperators, polarisation_sector
from alkalichi.steady import Drive, assemble_drives

REFLECTION_SIGNS = (
    1.0,
    -1.0,
)  # candidate sign c of each excited manifold; the ground has c = +1, as u (x) u ignores a global sign
MIRROR_WEIGHT = np.sqrt(
    0.5
)  # entries of a normalised mirror-pair eigenvector (e_i +- e_j) / sqrt(2)
PACKED_CLASSES = 512  # classes factored at once by packed_class_factors: a power of two, the count all_class_factors compiles for; their unpacked factors take 1 GB


class Blocks(NamedTuple):
    """Superoperators projected on one reflection block, split into slow (s), E and O.

    Omega-free terms are stacked as [rest, Delta_1, ..., Delta_n, extra_1, ...] (rest: every
    term without Delta or Omega; then each line's detuning term per rad/s, then the extra terms
    of fast_split, n_extra of them); Rabi terms as [R_1, ..., R_n] per rad/s of Omega. Rows are
    the readout of each line, then the trace row.

    Attributes:
        embed: The block's slow coordinates into the table's kept slow coordinates, (n_out, k).
        project: The table's kept slow coordinates onto the block's, (k, n_out): a generator g
            of the block enters the table as embed g project, rows r as r project. A lone block
            is on the table's coordinates: both are the identity.
        a: Omega-free slow-slow terms, (1 + n_lines + n_extra, k, k).
        b_e: Omega-free slow-E terms, (1 + n_lines + n_extra, k, n_e).
        c_e: Omega-free E-slow terms, (1 + n_lines + n_extra, n_e, k).
        d_ee: Omega-free E-E terms, (1 + n_lines + n_extra, n_e, n_e).
        d_oo: Omega-free O-O terms, (1 + n_lines + n_extra, n_o, n_o).
        r_oe: Rabi O-E terms, (n_lines, n_o, n_e).
        r_eo: Rabi E-O terms, (n_lines, n_e, n_o).
        r_os: Rabi O-slow terms, (n_lines, n_o, k).
        r_so: Rabi slow-O terms, (n_lines, k, n_o).
        rows_s: Rows on the slow coordinates, complex (n_lines + 1, k).
        rows_e: Rows on E, complex (n_lines + 1, n_e).
        rows_o: Rows on O, complex (n_lines + 1, n_o).
    """

    embed: Array
    project: Array
    a: Array
    b_e: Array
    c_e: Array
    d_ee: Array
    d_oo: Array
    r_oe: Array
    r_eo: Array
    r_os: Array
    r_so: Array
    rows_s: Array
    rows_e: Array
    rows_o: Array


class Counters(NamedTuple):
    """Rows that each feed an extra slow coordinate: dn/dt = (rate + sum_l Omega_l rabi_l) x.

    Attributes:
        rate: Rows on x without Omega; none on the optical coherences. (n_counters, n_x).
        rabi: Rows on x per rad/s of each line's Omega, on the optical coherences alone,
            (n_lines, n_counters, n_x).
    """

    rate: np.ndarray
    rabi: np.ndarray


class Split(NamedTuple):
    """fast_split: the blocks and the table's kept slow coordinates.

    The counters of fast_split are its last slow coordinates, each its own representative.

    Attributes:
        blocks: One Blocks per eliminated reflection block.
        reps: Indices among the slow coordinates of the kept ones, (n_out,).
        orbit: (n_s, n_out) map from the kept coordinates to every slow coordinate: the
            identity, or native.orbit_basis of the reflection when the -1 block is dropped
            (a kept coordinate holds its representative's value; the generator, rows and
            thermal state act on the slow vector orbit @ kept).
    """

    blocks: tuple[Blocks, ...]
    reps: np.ndarray
    orbit: np.ndarray


class ClassFactors(NamedTuple):
    """Omega-free products of one block and one class (u = D_EE^-1 C_E, X_l = D_EE^-1 R^l_EO).

    Attributes:
        d_oo: D_OO, (n_o, n_o).
        n: N_ab + N_ba (N_aa when a = b) per pair a <= b (_pairs), N_ab = R^a_OE X_b;
            (n_pairs, n_o, n_o).
        q: The same for Q_ab = Z_a X_b, Z_a = R^a_OE D_EE^-1; (n_pairs, n_o, n_o).
        g: R^l_OS - R^l_OE u, (n_lines, n_o, k).
        h: R^l_SO - B_E X_l, (n_lines, k, n_o).
        a_bu: A - B_E u, (k, k).
        vu: V u, V = B_E D_EE^-1; (k, k).
        vx: V X_l, (n_lines, k, n_o).
        zu: Z_l u, (n_lines, n_o, k).
        rows_s: Rows on the slow coordinates minus rows_E u, complex (n_lines + 1, k).
        rex: rows_E X_l, complex (n_lines + 1, n_lines, n_o).
    """

    d_oo: Array
    n: Array
    q: Array
    g: Array
    h: Array
    a_bu: Array
    vu: Array
    vx: Array
    zu: Array
    rows_s: Array
    rex: Array


def sector(basis: Basis, sup: SuperOperators) -> np.ndarray:
    """Indices among the n^2 real coordinates of the coordinates x of sup: all, or its polarisation_sector."""
    n = basis.energy.size
    if sup.thermal.size == n * n:
        return np.arange(n * n)
    else:
        return polarisation_sector(basis, dict(sup.axes))


def _coordinate_table(n: int) -> np.ndarray:
    """(n, n) index among the n^2 real coordinates of rho_ij: its population, or Re rho of the pair (Im next)."""
    table = np.diag(np.arange(n))
    # row-major pairs, the order of x (liouvillian.hermitian_maps)
    i, j = np.triu_indices(n, 1)
    table[i, j] = table[j, i] = n + native.COMPLEX_PARTS * np.arange(i.size)
    return table


def _optical(basis: Basis, keep: np.ndarray) -> np.ndarray:
    """True on the kept coordinates that are Re or Im of a ground-excited coherence."""
    n = basis.energy.size
    ground = np.isin(np.arange(n), basis.ground)
    i, j = np.triu_indices(n, 1)
    index = _coordinate_table(n)[i, j][ground[i] != ground[j]]
    optical = np.zeros(n * n, dtype=bool)
    optical[np.concatenate([index, index + 1])] = True
    return optical[keep]


def _signed_reflection(mirror: np.ndarray, signs: np.ndarray) -> sparse.csr_array:
    """(n^2, n^2) action of rho -> u rho u^T on the real coordinates, u[mirror[a], a] = signs[a]."""
    n = mirror.size
    table = _coordinate_table(n)
    i, j = np.triu_indices(n, 1)
    source = table[i, j]
    target = table[mirror[i], mirror[j]]
    sign = signs[i] * signs[j]
    swapped = np.where(
        mirror[i] > mirror[j], -sign, sign
    )  # Im rho flips when the pair swaps
    rows = np.concatenate([mirror, target, target + 1])
    columns = np.concatenate([np.arange(n), source, source + 1])
    values = np.concatenate([np.ones(n), sign, swapped])
    return sparse.csr_array((values, (rows, columns)), shape=(n * n, n * n))


def _commutes(p: sparse.csr_array, terms: Sequence[np.ndarray]) -> bool:
    """True if p commutes with every term within native.REFLECTION_RTOL of its largest entry."""
    return all(native.within_reflection_rtol(p @ t - (p.T @ t.T).T, t) for t in terms)


def _reflection(
    basis: Basis, keep: np.ndarray, terms: Sequence[np.ndarray]
) -> sparse.csr_array | None:
    """Signed permutation m -> -m on the coordinates keep that commutes with every term; None if none does.

    The level signs are (-1)^F c_manifold, c = +1 on the ground and one of REFLECTION_SIGNS on
    each excited manifold: the first choice that maps keep onto itself and commutes with the
    terms is returned. Coordinates of the terms after those of keep (the counters) map to
    themselves.
    """
    labels = basis.labels
    if any(level.m is None for level in labels):
        return None
    else:
        mirror = np.array([labels.index(native._mirrored(level)) for level in labels])
        other = np.setdiff1d(np.arange(len(labels) ** 2), keep)
        counters = sparse.eye_array(terms[0].shape[0] - keep.size)
        for choice in itertools.product(REFLECTION_SIGNS, repeat=len(basis.lines)):
            c = {"ground": 1.0, **dict(zip(basis.lines, choice, strict=True))}
            signs = np.array(
                [(-1.0) ** level.f * c[level.manifold] for level in labels]
            )
            full = _signed_reflection(mirror, signs)
            p = sparse.block_diag([full[keep][:, keep], counters], format="csr")
            if full[other][:, keep].count_nonzero() == 0 and _commutes(p, terms):
                return p
            else:
                continue  # the next choice of signs
        return None


def _eigenbases(
    p: sparse.csr_array, index: np.ndarray
) -> tuple[sparse.csc_array, sparse.csc_array]:
    """Orthonormal +1 and -1 eigenvectors of the signed permutation p on its invariant set index, (n_x, k)."""
    image = p.tocsc()
    plus: list[tuple[list[int], list[float]]] = []
    minus: list[tuple[list[int], list[float]]] = []
    done = set()
    for i in index.tolist():
        j = int(image.indices[image.indptr[i]])
        sign = float(image.data[image.indptr[i]])
        if i in done:
            continue
        elif j == i:
            (plus if sign > 0 else minus).append(([i], [1.0]))
        else:
            plus.append(([i, j], [MIRROR_WEIGHT, sign * MIRROR_WEIGHT]))
            minus.append(([i, j], [MIRROR_WEIGHT, -sign * MIRROR_WEIGHT]))
        done.update((i, j))
    return _columns(plus, p.shape[0]), _columns(minus, p.shape[0])


def _columns(vectors: list[tuple[list[int], list[float]]], n: int) -> sparse.csc_array:
    """(n, len(vectors)) sparse matrix whose column k has the entries vectors[k] = (rows, values)."""
    rows = [r for entries, _ in vectors for r in entries]
    values = [v for _, vals in vectors for v in vals]
    columns = [k for k, (entries, _) in enumerate(vectors) for _ in entries]
    return sparse.csc_array((values, (rows, columns)), shape=(n, len(vectors)))


def _reflection_blocks(
    p: sparse.csr_array, slow: np.ndarray, even: np.ndarray, odd: np.ndarray
) -> tuple[tuple[sparse.csc_array, ...], tuple[sparse.csc_array, ...]]:
    """Columns (slow, E, O) on x of the +1 and of the -1 block of the reflection p."""
    bases = [_eigenbases(p, index) for index in (slow, even, odd)]
    return tuple(plus for plus, _ in bases), tuple(minus for _, minus in bases)


def _is_dark(
    transform: tuple[sparse.csc_array, ...], vectors: Sequence[np.ndarray]
) -> bool:
    """True if every vector (rows, thermal state) has no component on the block's columns."""
    columns = sparse.hstack(transform)
    return all(native.within_reflection_rtol(columns.T @ v, v) for v in vectors)


def _kept_blocks(
    p: sparse.csr_array | None,
    n: int,
    slow: np.ndarray,
    even: np.ndarray,
    odd: np.ndarray,
    reduce: bool,
    vectors: Sequence[np.ndarray],
) -> tuple[list[tuple[sparse.csc_array, ...]], np.ndarray, np.ndarray]:
    """Columns (slow, E, O) of the eliminated blocks, and the kept slow coordinates and orbit.

    Args:
        p: Reflection on x, or None.
        n: Size of x.
        slow: Indices of the slow coordinates in x.
        even: Indices of E in x.
        odd: Indices of O in x.
        reduce: Whether to drop the -1 block when it is dark.
        vectors: The rows and the thermal state on x: the -1 block is dark when none of them
            has a component on it.

    Returns:
        One block without p; the +1 block alone, with the representatives and
        native.orbit_basis of p on the slow coordinates, when reduce and the -1 block is dark;
        else both blocks with slow coordinates, every slow coordinate kept.
    """
    reps, orbit = np.arange(slow.size), np.eye(slow.size)
    if p is None:
        eye = sparse.eye_array(n, format="csc")
        return [(eye[:, slow], eye[:, even], eye[:, odd])], reps, orbit
    else:
        plus, minus = _reflection_blocks(p, slow, even, odd)
        if reduce and _is_dark(minus, vectors):
            reps, orbit = native.orbit_basis(p[slow][:, slow].toarray())
            return [plus], reps, orbit
        else:
            return [t for t in (plus, minus) if t[0].shape[1] > 0], reps, orbit


def _stack(
    terms: Sequence[np.ndarray], left: sparse.csc_array, right: sparse.csc_array
) -> Array:
    """left^T t right for every term, stacked."""
    return jnp.asarray(np.stack([(left.T @ (right.T @ t.T).T) for t in terms]))


def _project(
    transform: tuple[sparse.csc_array, ...],
    slow: np.ndarray,
    kept: tuple[np.ndarray, np.ndarray],
    free: Sequence[np.ndarray],
    rabi: Sequence[np.ndarray],
    rows: Sequence[np.ndarray],
    *,
    alone: bool,
) -> Blocks:
    """Blocks of one transform (columns on x) from the kept (reps, orbit), the terms and the rows; alone: the split's only block."""
    t_s, t_e, t_o = transform
    reps, orbit = kept
    on_slow = t_s[slow].toarray()
    embed, project = on_slow[reps], on_slow.T @ orbit
    if alone:  # the table's coordinates: their dual basis on the left, their basis on the right
        left, right = t_s @ sparse.csc_array(embed.T), t_s @ sparse.csc_array(project)
        embed = project = np.eye(len(reps))
    else:
        left = right = t_s
    return Blocks(
        embed=jnp.asarray(embed),
        project=jnp.asarray(project),
        a=_stack(free, left, right),
        b_e=_stack(free, left, t_e),
        c_e=_stack(free, t_e, right),
        d_ee=_stack(free, t_e, t_e),
        d_oo=_stack(free, t_o, t_o),
        r_oe=_stack(rabi, t_o, t_e),
        r_eo=_stack(rabi, t_e, t_o),
        r_os=_stack(rabi, t_o, right),
        r_so=_stack(rabi, left, t_o),
        rows_s=jnp.asarray(np.stack([right.T @ r for r in rows])),
        rows_e=jnp.asarray(np.stack([t_e.T @ r for r in rows])),
        rows_o=jnp.asarray(np.stack([t_o.T @ r for r in rows])),
    )


def _is_split(
    free: Sequence[np.ndarray],
    rabi: Sequence[np.ndarray],
    even: np.ndarray,
    odd: np.ndarray,
) -> bool:
    """True if no Omega-free term couples even and odd, and no Rabi term couples even with even or odd with odd."""
    cross = (t[np.ix_(even, odd)].any() or t[np.ix_(odd, even)].any() for t in free)
    within = (t[np.ix_(even, even)].any() or t[np.ix_(odd, odd)].any() for t in rabi)
    return not any(cross) and not any(within)


def _feed(terms: Sequence[np.ndarray], rows: np.ndarray) -> None:
    """Set in place the rows (n_terms, n, n_x) that feed the last n coordinates of each term (n_x + n, n_x + n)."""
    n_x = rows.shape[-1]
    for term, fed in zip(terms, rows, strict=True):
        term[n_x:, :n_x] = fed


def _by_line(odd: np.ndarray, detuning: Sequence[np.ndarray]) -> np.ndarray:
    """odd, the coherences of each line together: whole blocks of S_O's terms are then zero, which the native kernel skips."""
    owned = [t[odd].any(axis=1) for t in detuning]
    return odd[np.argsort(np.argmax(owned, axis=0), kind="stable")]


def fast_split(
    basis: Basis,
    sup: SuperOperators,
    slow: np.ndarray,
    fast: np.ndarray,
    drives: Sequence[Drive],
    transit,
    ground_relaxation,
    *,
    reduce: bool,
    extra: Sequence[np.ndarray] = (),
    counters: Counters | None = None,
) -> Split | None:
    """Blocks of the structured elimination for these drives, or None if L lacks the optical split.

    Args:
        basis: Level basis of sup.
        sup: Superoperators.
        slow: Indices of the slow coordinates in x; none of them optical.
        fast: Indices of the other coordinates in x.
        drives: One Drive per driven line; only line, self_broadening and trapping are read.
        transit: Gamma_t, rad/s.
        ground_relaxation: R_SE, rad/s.
        reduce: Drop the -1 block of the reflection when no row and no thermal part lies on
            it, keeping one slow coordinate per mirror pair (_kept_blocks).
        extra: More Omega-free superoperators (n_x, n_x), whose coefficients all_class_factors
            takes per class, after the detunings.
        counters: Rows to eliminate with the generator, as slow coordinates after those of
            slow (Counters); None: none.

    Returns:
        The Split: one Blocks per eliminated reflection block (one block when no reflection
        commutes with L), or None when a slow coordinate is optical or a term breaks the
        optical split: pumping._eliminate then applies.
    """
    lines = [drive.line for drive in drives]
    still = [dataclasses.replace(drive, detuning=0.0, rabi=0.0) for drive in drives]
    rest = np.asarray(assemble_drives(sup, still, transit, ground_relaxation))
    free = [rest, *(np.asarray(sup.detuning[line]) for line in lines), *extra]
    rabi = [np.asarray(sup.rabi[line]) for line in lines]
    rows = [
        *(np.asarray(sup.readout[line]) for line in lines),
        np.asarray(sup.trace_row),
    ]
    thermal = np.asarray(sup.thermal)
    optical = _optical(basis, sector(basis, sup))
    if counters is not None:
        fed = (0, counters.rate.shape[0])
        slow = np.append(slow, thermal.size + np.arange(fed[1]))
        free, rabi, rows, (thermal, optical) = (
            [np.pad(m, fed) for m in group]
            for group in (free, rabi, rows, (thermal, optical))
        )
        _feed(free[:1], counters.rate[None])
        _feed(rabi, counters.rabi)
    even = fast[~optical[fast]]
    odd = _by_line(fast[optical[fast]], free[1 : 1 + len(lines)])
    if optical[slow].any() or not _is_split(
        free, rabi, np.concatenate([slow, even]), odd
    ):
        return None
    else:
        p = _reflection(basis, sector(basis, sup), [*free, *rabi])
        transforms, reps, orbit = _kept_blocks(
            p, thermal.size, slow, even, odd, reduce, [*rows, thermal]
        )
        blocks = (
            _project(
                t, slow, (reps, orbit), free, rabi, rows, alone=len(transforms) == 1
            )
            for t in transforms
        )
        return Split(tuple(blocks), reps, orbit)


def _pairs(n_lines: int) -> list[tuple[int, int]]:
    """Line pairs a <= b of the quadratic terms of S_O."""
    return [(a, b) for a in range(n_lines) for b in range(a, n_lines)]


def _symmetrised(left: Array, right: Array, pairs: list[tuple[int, int]]) -> Array:
    """left_a right_b + left_b right_a per pair (left_a right_a when a = b), stacked."""
    return jnp.stack(
        [
            left[a] @ right[a] if a == b else left[a] @ right[b] + left[b] @ right[a]
            for a, b in pairs
        ]
    )


def _class_factors(blocks: Blocks, detuning: Array) -> ClassFactors:
    """ClassFactors of one block at the class detunings (n_lines,), rad/s, then the coefficients of the extra terms."""
    weights = jnp.concatenate([jnp.ones(1), detuning])
    a, b_e, c_e, d_ee, d_oo = (
        jnp.tensordot(weights, m, 1)
        for m in (blocks.a, blocks.b_e, blocks.c_e, blocks.d_ee, blocks.d_oo)
    )
    lu = jsl.lu_factor(d_ee)
    x = jnp.stack([jsl.lu_solve(lu, r) for r in blocks.r_eo])
    z = jnp.stack([jsl.lu_solve(lu, r.T, trans=1).T for r in blocks.r_oe])
    u = jsl.lu_solve(lu, c_e)
    v = jsl.lu_solve(lu, b_e.T, trans=1).T
    pairs = _pairs(x.shape[0])
    return ClassFactors(
        d_oo=d_oo,
        n=_symmetrised(blocks.r_oe, x, pairs),
        q=_symmetrised(z, x, pairs),
        g=blocks.r_os - blocks.r_oe @ u,
        h=blocks.r_so - b_e @ x,
        a_bu=a - b_e @ u,
        vu=v @ u,
        vx=v @ x,
        zu=z @ u,
        rows_s=blocks.rows_s - blocks.rows_e @ u,
        rex=jnp.einsum("re,leo->rlo", blocks.rows_e, x),
    )


@jax.jit
def _all_class_factors(
    split: tuple[Blocks, ...], detunings
) -> tuple[ClassFactors, ...]:
    """_class_factors of every block and class, for class detunings (n_velocity, n_lines), rad/s."""
    return tuple(
        jax.vmap(_class_factors, in_axes=(None, 0))(b, detunings) for b in split
    )


def all_class_factors(split: tuple[Blocks, ...], detunings) -> tuple[ClassFactors, ...]:
    """_class_factors of every block and class, for class detunings (n_velocity, n_lines), rad/s.

    With extra terms in the split (fast_split) their coefficients follow the detunings:
    (n_velocity, n_lines + n_extra).

    The class axis is padded (edge values) to the next power of two before the jitted
    computation and cut back after, so one compile serves every class count up to that power
    of two: a table at a new point compiles nothing.

    Returns:
        The factors of the n_velocity classes; the leaves are numpy arrays.
    """
    detunings = np.asarray(detunings)
    n = detunings.shape[0]
    size = 1 << (n - 1).bit_length()
    padded = np.pad(
        detunings, [(0, size - n)] + [(0, 0)] * (detunings.ndim - 1), mode="edge"
    )
    factors = _all_class_factors(split, padded)
    return jax.tree.map(lambda a: np.asarray(a)[:n], factors)


def _quadratic(rabi, pairs: list[tuple[int, int]]) -> Array:
    """Omega_a Omega_b per pair."""
    return jnp.stack([rabi[a] * rabi[b] for a, b in pairs])


def _quadratic_slope(rabi, pairs: list[tuple[int, int]], line: int) -> Array:
    """d(Omega_a Omega_b) / d Omega_line per pair."""
    return jnp.stack([(a == line) * rabi[b] + (b == line) * rabi[a] for a, b in pairs])


def _k_transposed(rabi, quad, factors: ClassFactors, y_o, w_o) -> Array:
    """K^T, K = 1 + B D^-2 C = 1 + (B D^-1)(D^-1 C), from the O parts y_o of D^-1 C and w_o of B D^-1."""
    wy = (
        factors.vu
        - jnp.tensordot(rabi, factors.vx, 1) @ y_o
        - w_o @ jnp.tensordot(rabi, factors.zu, 1)
        + w_o @ (jnp.tensordot(quad, factors.q, 1) @ y_o)
        + w_o @ y_o
    )
    return (jnp.eye(wy.shape[0]) + wy).T


def _readout_slope(
    line: int, rabi, lu, factors: ClassFactors, rows_o, y_o, k_t
) -> Array:
    """Slope d readout_line / d Omega_line where Omega_line = 0, the same LU of S_O reused.

    There the readout q K^-1 of the line vanishes (no field drives its coherences), so its
    derivative is dq K^-1: dK drops out.
    """
    pairs = _pairs(rabi.shape[0])
    d_s = jnp.tensordot(_quadratic_slope(rabi, pairs, line), factors.n, 1)
    d_y = jsl.lu_solve(lu, factors.g[line] + d_s @ y_o)
    d_q = factors.rex[line, line] @ y_o - rows_o[line] @ d_y
    return jnp.linalg.solve(k_t, d_q)


def _block_pumping(
    rabi, factors: ClassFactors, rows_o, edge: bool, slaving_correction: bool
) -> tuple[Array, Array]:
    """Generator (k, k) and rows (n_lines + 1, k) of one block; each readout per unit Omega of its line.

    With edge, a line with Omega = 0 takes the slope d readout / d Omega there instead.
    With slaving_correction False, K = 1 (the plain Schur complement A + BY).
    """
    quad = _quadratic(rabi, _pairs(rabi.shape[0]))
    lu = jsl.lu_factor(factors.d_oo - jnp.tensordot(quad, factors.n, 1))
    y_o = jsl.lu_solve(lu, jnp.tensordot(rabi, factors.g, 1))
    h = jnp.tensordot(rabi, factors.h, 1)
    w_o = jsl.lu_solve(lu, h.T, trans=1).T
    if slaving_correction:
        k_t = _k_transposed(rabi, quad, factors, y_o, w_o)
    else:
        k_t = jnp.eye(factors.a_bu.shape[0])
    generator = jnp.linalg.solve(k_t, (factors.a_bu - h @ y_o).T).T
    rows_o = rows_o - jnp.einsum("l,rlo->ro", rabi, factors.rex)
    rows = jnp.linalg.solve(k_t, (factors.rows_s - rows_o @ y_o).T).T
    positive = rabi > 0
    readouts = rows[:-1] / jnp.where(positive, rabi, 1.0)[:, None]
    # interior nodes: every Omega > 0
    if edge:
        slopes = jnp.stack(
            [
                _readout_slope(line, rabi, lu, factors, rows_o, y_o, k_t)
                for line in range(rabi.shape[0])
            ]
        )
        readouts = jnp.where(positive[:, None], readouts, slopes)
    return generator, jnp.concatenate([readouts, rows[-1:]])


def node_pumping(
    rabi,
    factors: Sequence[ClassFactors],
    split: Sequence[Blocks],
    edge: bool,
    slaving_correction: bool = True,
) -> tuple[Array, Array]:
    """Generator (n_out, n_out) and rows (n_lines + 1, n_out) of one class at Rabi frequencies (n_lines,), rad/s.

    On the kept slow coordinates of the split (Split.orbit). The rows are the readout of each
    line per unit Omega of that line (with edge, its slope where its Omega = 0), then the trace
    row; they act on sigma as in pumping._eliminate.
    slaving_correction False: K = 1, the plain Schur complement A + BY (pumping._split_nodes
    uses it where (A + BY)K^-1 grows, without the library; with it, the kernel's plain mode).
    """
    blocks = [
        (b, *_block_pumping(rabi, f, b.rows_o, edge, slaving_correction))
        for f, b in zip(factors, split, strict=True)
    ]
    generator = sum(
        (b.embed @ g @ b.project for b, g, _ in blocks), start=jnp.zeros(())
    )
    rows = sum((r @ b.project for b, _, r in blocks), start=jnp.zeros(()))
    return generator, rows


def _node_classes(
    rabi, *, factors, split, edge: bool, slaving_correction: bool = True
) -> tuple[Array, Array]:
    """node_pumping of every class (factors with a leading class axis) at one node."""
    return jax.vmap(lambda f: node_pumping(rabi, f, split, edge, slaving_correction))(
        factors
    )


@functools.partial(jax.jit, static_argnames=("edge", "slaving_correction"))
def node_map(
    rabi, *, factors, split, edge: bool, slaving_correction: bool = True
) -> tuple[Array, Array]:
    """_node_classes at each node, rabi (n_nodes, n_lines); compiled once per shape.

    Args:
        rabi: Rabi frequencies per node and line, rad/s.
        factors: all_class_factors of split.
        split: Split.blocks of fast_split.
        edge: Whether a node may have a line at Omega = 0 (node_pumping).
        slaving_correction: False: K = 1, the plain Schur complement A + BY
            (pumping._split_nodes uses it where (A + BY)K^-1 grows, without the library; with
            it, the kernel's plain mode).

    Returns:
        Generator (n_nodes, n_velocity, n_out, n_out) and rows (n_nodes, n_velocity,
        n_lines + 1, n_out).
    """
    node = functools.partial(
        _node_classes,
        factors=factors,
        split=split,
        edge=edge,
        slaving_correction=slaving_correction,
    )
    return jax.lax.map(node, rabi)


def _column_major(m: np.ndarray) -> np.ndarray:
    """The matrices of m (..., rows, columns), each flattened column-major, the leading axes kept."""
    return np.swapaxes(m, -1, -2).reshape(*m.shape[:-2], -1)


def _real_rows(rows: np.ndarray, axis: int) -> np.ndarray:
    """Complex rows as real ones along axis: Re of every row, then Im."""
    return np.concatenate([rows.real, rows.imag], axis=axis)


def _packed_factors(factors: ClassFactors) -> np.ndarray:
    """ClassFactors with a leading class axis as the kernel's [V, F] (native/cpu/pumping.h)."""
    f = jax.tree.map(np.asarray, factors)
    n_velocity = f.d_oo.shape[0]
    rex = np.swapaxes(
        _real_rows(f.rex, axis=1), 1, 2
    )  # (V, n_lines, 2 (n_lines + 1), n_o)
    fields = (
        f.d_oo,
        f.n,
        f.q,
        f.g,
        f.h,
        f.a_bu,
        f.vu,
        f.vx,
        f.zu,
        _real_rows(f.rows_s, axis=1),
        rex,
    )
    ends = np.cumsum([m[0].size for m in fields])
    packed = np.empty((n_velocity, ends[-1]))
    for m, end in zip(fields, ends, strict=True):  # one field's copy at a time
        packed[:, end - m[0].size : end] = _column_major(m).reshape(n_velocity, -1)
    return packed


def packed_class_factors(
    split: tuple[Blocks, ...], detunings
) -> tuple[np.ndarray, ...]:
    """all_class_factors in the kernel's layout, for several native_nodes calls: the unpacked ones are freed, PACKED_CLASSES at a time."""
    parts = [
        [_packed_factors(f) for f in all_class_factors(split, batch)]
        for batch in np.split(
            np.asarray(detunings), range(PACKED_CLASSES, len(detunings), PACKED_CLASSES)
        )
    ]
    return tuple(np.concatenate(blocks) for blocks in zip(*parts, strict=True))


def _modes(plain, shape: tuple[int, int]) -> np.ndarray:
    """native.PumpingMode per node and class: corrected everywhere, or plain where plain is True and skipped elsewhere."""
    if plain is None:
        return np.full(shape, native.PumpingMode.CORRECTED, dtype=np.int32)
    else:
        return np.where(
            plain, native.PumpingMode.PLAIN, native.PumpingMode.SKIP
        ).astype(np.int32)


def native_nodes(
    rabi,
    factors: Sequence[ClassFactors | np.ndarray],
    split: Sequence[Blocks],
    plain=None,
    growth_limit: float = np.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """node_map through native.pumping_nodes: a line whose Omega is exactly 0 takes its slope.

    Args:
        rabi: Rabi frequencies per node and line, rad/s, (n_nodes, n_lines).
        factors: all_class_factors or packed_class_factors of split.
        split: Split.blocks of fast_split.
        plain: None, or bool (n_nodes, n_velocity): the items computed with K = 1, the others
            skipped (zeros, growth -inf).
        growth_limit: Growth of a block's generator, s^-1, above which the block is computed with
            K = 1. Only for a lone block: two blocks of an item take the same K.

    Returns:
        Numpy arrays, those of the kernel (read-only) for a lone block: generator (n_nodes,
        n_velocity, n_out, n_out), complex rows (n_nodes, n_velocity, n_lines + 1, n_out), as
        node_map, and growth (n_nodes, n_velocity), the largest real part of the generator's
        eigenvalues over the blocks, s^-1.
    """
    rabi = np.asarray(rabi, dtype=float)
    nodes = []
    for f, b in zip(factors, split, strict=True):
        k = b.a.shape[-1]
        rows_o = np.ascontiguousarray(_real_rows(np.asarray(b.rows_o), axis=0).T)
        packed = f if isinstance(f, np.ndarray) else _packed_factors(f)
        mode = _modes(plain, (rabi.shape[0], packed.shape[0]))
        nodes.append(native.pumping_nodes(packed, rows_o, rabi, k, mode, growth_limit))
    if len(split) == 1:
        return nodes[0]
    else:
        embed, project = (
            [np.asarray(m) for m in side]
            for side in zip(*((b.embed, b.project) for b in split), strict=True)
        )
        generators, rows, growth = zip(*nodes, strict=True)
        return (
            sum(e @ g @ p for e, g, p in zip(embed, generators, project, strict=True)),
            sum(r @ p for r, p in zip(rows, project, strict=True)),
            np.maximum.reduce(growth),
        )
