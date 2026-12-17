"""The quantities in a junction's rows: rates, multipliers and Hamiltonians on each side."""

from collections.abc import Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import KernelsAt, ShootingError
from auto_optimal_control.arcs.segments import free_arc

if TYPE_CHECKING:
    from auto_optimal_control.kernels.library import Kernels


class RowRules(KernelsAt, Protocol):
    """Which rows the junctions of order-1 and order-2 limits take (rules R7 and R43)."""

    #: ``"auto"``, or ``"hamiltonian"`` to keep ``H`` continuity everywhere.
    junctions: str
    rate_junctions: bool
    junction_rows: str
    order2_rows: bool
    tangent_junctions: bool


def free_hamiltonian(
    shoot: "KernelsAt", t: float, z: NDArray[np.float64], flags: Mapping[int, int], grad: bool = True,
) -> tuple[float, float, NDArray[np.float64]]:
    """``(H, dH/dt, dH/dz)`` on a free arc, with the held controls at their bounds
    (without ``grad``, zero derivatives: not computed).

    ``H`` is linear in a bang-bang control ``u`` with coefficient ``S``,
    so ``H(u_held) = H(u*) + S (u_held - u*)``, and the law ``u*`` and
    the bounds are piecewise constant in ``z``.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.
    grad : bool, default True
        Compute the derivatives.

    Returns
    -------
    tuple[float, float, NDArray[np.float64]]
        The Hamiltonian and its derivatives.
    """
    k, p = shoot.kernels, shoot.params
    ham = k.hamiltonian(t, z, p)
    h_t, h_z = k.hamiltonian_gradient(t, z, p) if grad else (0.0, np.zeros(k.N_Z))
    if not flags:
        return ham, h_t, h_z
    s = k.switching(t, z, p)
    if grad:
        st, sz, _ = k.switching_gradient(t, z, p)
    else:
        st, sz = np.zeros(k.N_SWITCHING), np.zeros((k.N_SWITCHING, k.N_Z))
    u = k.control(t, z, p)
    lo, hi = k.control_bounds(t, z, p)
    controls = list(k.system.controls)
    for c, flag in flags.items():
        j = controls.index(k.system.switching_functions[c].control)
        du = (hi[j] if flag else lo[j]) - u[j]
        if du:
            ham = ham + s[c] * du
            if grad:
                h_t = h_t + st[c] * du
                h_z = h_z + sz[c] * du
    return ham, h_t, h_z


def rate_row_here(
    shoot: "RowRules", kind: str, q: int, ride_id: int | None, c: int, t: float, z: NDArray[np.float64],
) -> bool:
    """Rule R7: whether a junction of order-1 limit ``c`` takes the rate row
    ``dg/dt = 0`` under the control off the arc. Lemma J makes that row necessary at
    every such junction, but under a free law clipped at a bound it is flat in the
    costates, so Newton cannot use it. It is used where it is needed and well
    posed: where the riding control (of arc ``ride_id``) is at the corner of the box
    for ``c``, every control that moves ``dg/dt`` at a bound (Lemma K). Elsewhere
    the regular rows (``mu = 0``, or ``H`` continuity) are kept.

    Parameters
    ----------
    shoot : RowRules
        The kernels, and which rows the junctions take.
    kind : str
        The arc's kind.
    q : int
        The limit's order.
    ride_id : int | None
        The arc whose control rides the limit.
    c : int
        Index of the limit.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.

    Returns
    -------
    bool
        Whether the rate row is used.
    """
    if not (shoot.rate_junctions and kind == "boundary" and q == 1
            and shoot.junctions == "auto" and not shoot.kernels.N_SWITCHING
            and shoot.kernels.system.problem.control_sets and ride_id is not None):
        return False
    if shoot.junction_rows == "rate":
        return True
    g = control_matrix(shoot)
    if g is None:
        return False
    # In C: a = G^T dN_c/dx moves dg/dt; every such control must hold a bound.
    return shoot.kernels.rate_corner(ride_id, c, t, z, shoot.params, g)


def multiplier_row_here(shoot: "RowRules", kind: str, q: int) -> bool:
    """Rule R7, off the corner: whether an order-1 junction takes a multiplier row
    (``mu = 0`` at an exit, ``mu = pi`` at an entry) in place of ``H`` continuity.
    Under C2 these hold at every junction where the riding control is not at the
    corner (Lemma J); the caller has already checked for the corner.

    Rule R43: an order-2 arc's junctions take the multiplier rows of Lemma H2,
    ``mu(t_out-) = 0`` at the exit and ``mu(t_in+) = pi_2`` at the entry (``pi_2`` the
    jump's coefficient of the gradient of dg/dt), in place of ``H`` continuity. With
    the control continuous at a junction (Lemma J), ``H`` continuity is quadratic in
    the control's mismatch there, a double root on which Newton converges only
    linearly; the multiplier rows are simple roots.

    Parameters
    ----------
    shoot : RowRules
        The kernels, and which rows the junctions take.
    kind : str
        The arc's kind.
    q : int
        The limit's order.

    Returns
    -------
    bool
        Whether the multiplier row is used.
    """
    if not (shoot.rate_junctions and shoot.junction_rows == "lemma J"
            and kind == "boundary" and shoot.junctions == "auto"
            and not shoot.kernels.N_SWITCHING
            and shoot.kernels.system.problem.control_sets
            and control_matrix(shoot) is not None):
        return False
    return q == 1 or (q == 2 and shoot.order2_rows)

def control_matrix(shoot: "KernelsAt") -> NDArray[np.float64] | None:
    """``df/du``, constant by certificate C1, or None if it is not.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.

    Returns
    -------
    NDArray[np.float64] | None
        The matrix, or ``None``.
    """
    return _control_matrix_at(shoot.kernels, shoot.params.tobytes())


@lru_cache(maxsize=64)
def _control_matrix_at(kernels: "Kernels", params: bytes) -> NDArray[np.float64] | None:
    """:func:`control_matrix` at the parameters' bytes: every junction of every evaluation asks for it."""
    found = kernels.constant_control_matrix
    if found is None:
        return None
    fn, shape = found
    out = np.ascontiguousarray(np.array(fn(*np.frombuffer(params)), dtype=float).reshape(shape))
    out.setflags(write=False)
    return out


def regular_junction(
    shoot: "RowRules", kind: str, q: int, side: int | None, t: float, z: NDArray[np.float64],
) -> bool:
    """Whether a boundary arc's junction drops ``H`` continuity: an order-1
    limit when ``H`` is regular (strictly convex, or convex with clipped
    controls: no bang-bang) and the controls on the free side, ``side`` (its arc id),
    are strictly inside their bounds at ``(t, z)``. There the control and
    the costates are continuous (Jacobson, Lele & Speyer 1971): the state
    arrives tangentially, so ``dg/dt = 0`` at the entry, and ``mu``
    vanishes at the exit. Both have simple roots, where ``H`` continuity
    and ``g = 0`` alone have double ones (Newton then converges only
    linearly). A control still at its bound at the junction jumps there
    instead, and ``H`` continuity is kept. ``junctions="hamiltonian"``
    keeps it everywhere.

    Parameters
    ----------
    shoot : RowRules
        The kernels, and which rows the junctions take.
    kind : str
        The arc's kind.
    q : int
        The limit's order.
    side : int | None
        Id of the arc on the free side, or ``None``.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.

    Returns
    -------
    bool
        Whether ``H`` continuity is dropped.
    """
    if not (kind == "boundary" and q == 1 and shoot.junctions == "auto"
            and not shoot.kernels.N_SWITCHING):
        return False
    k, p = shoot.kernels, shoot.params
    if not k.system.problem.control_sets or shoot.tangent_junctions:
        return True
    return k.interior_controls(side, t, z, p)


def rate_of(
    shoot: "KernelsAt", c: int, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
    grad: bool = True,
) -> tuple[float, float, NDArray[np.float64]]:
    """``(dg_c/dt, its t-derivative, its z-gradient)`` along the free arc
    (``arc_id`` None) or a boundary arc, for a time-invariant limit. Without
    ``grad`` (a residual alone) the derivatives are zero (not computed).

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    c : int
        Index of the limit.
    arc_id : int | None
        The boundary arc ridden, or ``None`` for the free arc.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.
    grad : bool, default True
        Compute the derivatives.

    Returns
    -------
    tuple[float, float, NDArray[np.float64]]
        The rate and its derivatives.
    """
    k, p = shoot.kernels, shoot.params
    n = k.N_STATES
    if arc_id is None:
        f = k.rhs_arc(t, z, p, free_arc(shoot, t, z, flags)) if k.N_MODES else k.rhs(t, z, p)
    else:
        f = k.boundary_rhs(arc_id, t, z, p)
    if not grad:
        _, n_x = k.tangency_first(c, t, z, p)
        return float(n_x[0] @ f[:n]), 0.0, np.zeros(k.N_Z)
    _, n_x, n_xx, n_xt = k.tangency_gradient(c, t, z, p)
    if arc_id is None:
        a = (k.jacobian(t, z, p, arc=free_arc(shoot, t, z, flags)) if k.N_MODES
             else k.jacobian(t, z, p))
    else:
        a = k.boundary_jacobian(arc_id, t, z, p)
    gx = n_x[0]
    val = float(gx @ f[:n])
    gz = gx @ a[:n]
    gz[:n] += n_xx[0] @ f[:n]
    # The t-derivative at fixed z, exact: N_xt F + N_x F_t, with F_t generated (zero
    # for an autonomous problem, as N_xt is for a time-invariant limit).
    if arc_id is None:
        ft = k.dfdt(t, z, p, free_arc(shoot, t, z, flags) if k.N_MODES else None)
    else:
        ft = k.boundary_dfdt(arc_id, t, z, p)
    gt = float(np.asarray(n_xt, dtype=float)[0] @ f[:n] + gx @ np.asarray(ft, dtype=float)[:n])
    return val, gt, gz


def multiplier_of(
    shoot: "KernelsAt", arc_id: int, c: int, t: float, z: NDArray[np.float64], grad: bool = True,
) -> tuple[float, float, NDArray[np.float64]]:
    """``(mu_c, dmu_c/dt, dmu_c/dz)`` of constraint ``c`` on arc ``arc_id``; without
    ``grad`` the derivatives (a riding sensitivity solve) are zero (not computed).

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    arc_id : int
        The boundary arc.
    c : int
        Index of the limit.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    grad : bool, default True
        Compute the derivatives.

    Returns
    -------
    tuple[float, float, NDArray[np.float64]]
        The multiplier and its derivatives.
    """
    k, p = shoot.kernels, shoot.params
    mu = np.atleast_1d(k.boundary_multiplier(arc_id, t, z, p))
    i = list(k.arc_constraints(arc_id)).index(c)
    if not grad:
        return float(mu[i]), 0.0, np.zeros(k.N_Z)
    mt, mz = k.boundary_multiplier_gradient(arc_id, t, z, p)
    return float(mu[i]), float(mt[i]), mz[i]


def rate_p(
    shoot: "KernelsAt", c: int, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
) -> NDArray[np.float64]:
    """``d/dp`` of ``dg_c/dt = N_x F`` at fixed ``(t, z)`` along the free arc (``arc_id``
    None) or a boundary arc: ``N_xp^T F + N_x F_p`` (NP,), from the generated kernels.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    c : int
        Index of the limit.
    arc_id : int | None
        The boundary arc ridden, or ``None`` for the free arc.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.

    Returns
    -------
    NDArray[np.float64]
        The derivatives, one per parameter.
    """
    k, p = shoot.kernels, shoot.params
    n = k.N_STATES
    _, n_x = k.tangency_first(c, t, z, p)
    _, n_xp = k.tangency_pgradient(c, t, z, p)
    if arc_id is None:
        arc = free_arc(shoot, t, z, flags)
        f = k.rhs_arc(t, z, p, arc) if k.N_MODES else k.rhs(t, z, p)
        fp = k.dfdp(t, z, p, arc)
    else:
        f, fp = k.boundary_rhs(arc_id, t, z, p), k.boundary_dfdp(arc_id, t, z, p)
    f, fp = np.asarray(f, dtype=float), np.asarray(fp, dtype=float)
    return n_xp[0].T @ f[:n] + np.asarray(n_x, dtype=float)[0] @ fp[:n]


def multiplier_p(
    shoot: "KernelsAt", arc_id: int, c: int, t: float, z: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dmu_c/dp`` (NP,) on boundary arc ``arc_id`` at fixed ``(t, z)``.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    arc_id : int
        The boundary arc.
    c : int
        Index of the limit.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.

    Returns
    -------
    NDArray[np.float64]
        The derivatives, one per parameter.
    """
    k = shoot.kernels
    i = list(k.arc_constraints(arc_id)).index(c)
    return k.boundary_multiplier_pgradient(arc_id, t, z, shoot.params)[i]


def hamiltonian_p(
    shoot: "KernelsAt", arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
) -> NDArray[np.float64]:
    """``dH/dp`` (NP,) at fixed ``(t, z)`` on the free arc (``arc_id`` None) or a boundary
    arc, as :func:`junctions.set_hamiltonian` writes ``H``.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    arc_id : int | None
        The boundary arc ridden, or ``None`` for the free arc.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.

    Returns
    -------
    NDArray[np.float64]
        The derivatives, one per parameter.
    """
    k = shoot.kernels
    if arc_id is None:
        if flags:
            raise ShootingError("no parameter Jacobian with held bang-bang controls",
                                "other")
        return k.hamiltonian_pgradient(t, z, shoot.params)
    return k.hamiltonian_pgradient(t, z, shoot.params, boundary=arc_id)


def set_hamiltonian(
    shoot: "KernelsAt", arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
    grad: bool = True,
) -> tuple[float, float, NDArray[np.float64]]:
    """``(H, dH/dt, dH/dz)`` on the free arc (``arc_id`` None) or a boundary arc;
    without ``grad`` the derivatives are zero (not computed).

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    arc_id : int | None
        The boundary arc ridden, or ``None`` for the free arc.
    t : float
        Time of the junction.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.
    grad : bool, default True
        Compute the derivatives.

    Returns
    -------
    tuple[float, float, NDArray[np.float64]]
        The Hamiltonian and its derivatives.
    """
    k, p = shoot.kernels, shoot.params
    if arc_id is None:
        return free_hamiltonian(shoot, t, z, flags, grad)
    if not grad:
        return k.boundary_hamiltonian(arc_id, t, z, p), 0.0, np.zeros(k.N_Z)
    h_t, h_z = k.hamiltonian_gradient(t, z, p, boundary=arc_id)
    return k.boundary_hamiltonian(arc_id, t, z, p), h_t, h_z
