"""The sets of limits ridden at once: the C tables that list them, and the sizes of their systems."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.kernels.riding_parts import TapeCosts, riding_hamiltonian

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.system import PontryaginSystem


@dataclass(frozen=True)
class RidingShape:
    """The sizes the riding's C is written for."""

    #: The functions' prefix.
    p: str
    #: States, controls, and states with costates.
    n: int
    m: int
    nz: int
    #: Parameters, at least one for an array's length, and with the time after them.
    np: int
    np1: int
    nq: int
    #: Roots, limits, sets of limits, and the largest set.
    nr: int
    nc: int
    nsets: int
    mset: int
    #: The largest riding system: the controls, the multipliers and the held bounds' own.
    dim: int
    #: Whether ``d2H/du2`` is diagonal (Lemma KD).
    diagonal: bool


def limit_sets(pmp: "PontryaginSystem") -> list[tuple[int, ...]]:
    """Every set of limits with an arc: each alone, then those ridden at once.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.

    Returns
    -------
    list of tuple of int
        The limits of each set, in the order of the arcs' ids.
    """
    return [(c,) for c in range(len(pmp.path_constraints))] + [idx for idx, _ in pmp.boundary_sets]


def riding_shape(pmp: "PontryaginSystem", p: str) -> RidingShape:
    """The sizes of a system's riding kernels.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    p : str
        The functions' prefix.

    Returns
    -------
    RidingShape
        The sizes.
    """
    assert pmp.riding is not None, "riding kernels for a system with a riding"
    u, h, sets = pmp.controls, riding_hamiltonian(pmp), limit_sets(pmp)
    n, m, np = len(pmp.states), len(u), len(pmp.params)
    mset = max(len(s) for s in sets)
    # Lemma KD: with d2H/du2 diagonal, the riding system is solved by eliminating the
    # free controls (an s x s system for the multipliers) instead of a dense LU.
    diagonal = m > 0 and all(sp.simplify(sp.diff(h, a, b)) == 0
                             for i, a in enumerate(u) for b in u[i + 1:])
    return RidingShape(
        p=p, n=n, m=m, nz=2 * n, np=np, np1=max(np, 1), nq=np + 1, nr=len(pmp.riding.roots),
        nc=len(pmp.path_constraints), nsets=len(sets), mset=mset,
        dim=m + mset + (m if pmp.problem.control_sets else 0), diagonal=diagonal)


def set_tables(pmp: "PontryaginSystem", shape: RidingShape, costs: TapeCosts) -> str:
    """The C tables of the sets, and the functions that gather a set's rows and gradients.

    A set's riding needs only its own roots' rows and gradients (``mu_k = 0`` off the set):
    it uses their own functions where the tape says they are cheaper than the whole (the
    roots share the arm's recursion; Lemma SP2).

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    shape : RidingShape
        Its sizes.
    costs : TapeCosts
        What each part of the tape takes (:func:`~auto_optimal_control.kernels.riding_parts.tape_parts`).

    Returns
    -------
    str
        The C text.
    """
    system = pmp.riding
    assert system is not None, "riding kernels for a system with a riding"
    p, n, nr, nc, mset = shape.p, shape.n, shape.nr, shape.nc, shape.mset
    sets = limit_sets(pmp)
    table = ",\n    ".join("{" + ", ".join(str(i) for i in (*s, *([-1] * (mset - len(s))))) + "}"
                           for s in sets)
    sizes = ", ".join(str(len(s)) for s in sets)
    roots = ", ".join(str(r) for r in system.root_of)
    signs = ", ".join(str(float(s)) for s in system.sign_of)
    def roots_of(s: Sequence[int]) -> list[int]:
        return sorted({system.root_of[c] for c in s})

    def local(s: Sequence[int], steps: Sequence[int], whole: int) -> int:
        return int(sum(steps[k] for k in roots_of(s)) < 0.8 * whole)

    local_lim = ", ".join(str(local(s, costs.limits, costs.all_limits)) for s in sets)
    local_lx = ", ".join(str(local(s, costs.gradients, costs.lagrangian_x)) for s in sets)
    local_gx = ", ".join(str(local(s, costs.gradients, costs.all_gradients)) for s in sets)
    lim_fns = ", ".join(f"{p}r_limits_root{k}" for k in range(nr))
    grad_fns = ", ".join(f"{p}r_grad_root{k}" for k in range(nr))

    return f"""
static const signed char {p}r_set[{shape.nsets}][{mset}] = {{
    {table}
}};
static const signed char {p}r_size[{shape.nsets}] = {{{sizes}}};
static const signed char {p}r_root[{nc}] = {{{roots}}};
static const double {p}r_sign[{nc}] = {{{signs}}};

/* Lemma SP2: per set, whether its rows, its Lx and its gradients come from its own roots'
   functions (1) or from the whole (0), by the tape's count of steps. */
static const signed char {p}r_local_lim[{shape.nsets}] = {{{local_lim}}};
static const signed char {p}r_local_lx[{shape.nsets}] = {{{local_lx}}};
static const signed char {p}r_local_gx[{shape.nsets}] = {{{local_gx}}};
typedef void (*{p}r_part_fn)(double, const double*, const double*, const double*, const double*,
                            double* restrict);
static const {p}r_part_fn {p}r_lim_fn[{nr}] = {{{lim_fns}}};
static const {p}r_part_fn {p}r_grad_fn[{nr}] = {{{grad_fns}}};

/* The limits' rows (A, b) of set id: those of its roots, or every root's. */
static void {p}r_limits_of(int id, double t, const double* z, const double* p, double* limits) {{
    if (!{p}r_local_lim[id]) {{ {p}r_limits(t, z, p, 0, 0, limits); return; }}
    for (int i = 0; i < {p}r_size[id]; ++i)
        {p}r_lim_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, 0, 0, limits);
}}

/* The gradients of the rates of set id's roots (rows root * n of Gx; others unset). */
static void {p}r_gx_of(int id, double t, const double* z, const double* p, const double* u,
                       const double* mr, double* Gx) {{
    if (!{p}r_local_gx[id]) {{ {p}r_rate_grad(t, z, p, u, mr, Gx); return; }}
    for (int i = 0; i < {p}r_size[id]; ++i)
        {p}r_grad_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, u, mr, Gx);
}}

/* Lx = grad_x sum_k mu_k g_k^(q_k): from set id's roots' gradients (Gx, if computed),
   or by the whole tape's reverse pass. */
static void {p}r_lx_of(int id, double t, const double* z, const double* p, const double* u,
                       const double* mr, double* Lx, double* Gx, int have_gx) {{
    if (!{p}r_local_lx[id]) {{ {p}r_lagrangian_x(t, z, p, u, mr, Lx); return; }}
    if (!have_gx)
        for (int i = 0; i < {p}r_size[id]; ++i)
            {p}r_grad_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, u, mr, Gx);
    for (int i = 0; i < {n}; ++i) Lx[i] = 0.0;
    for (int q = 0; q < {p}r_size[id]; ++q) {{
        const int k = {p}r_root[{p}r_set[id][q]];
        for (int i = 0; i < {n}; ++i) Lx[i] += mr[k] * Gx[k * {n} + i];
    }}
}}

"""
