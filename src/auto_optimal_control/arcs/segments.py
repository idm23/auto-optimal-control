"""Propagating one segment of a structure: free, on a limit, or singular."""

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import Columns, Integrator, KernelsAt, RidingFailedError, ShootingError
from auto_optimal_control.kernels.kernel_types import ArcFailure, ArcPropagation, PropagationSuccess

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName, OdeSystem, RhsFunction

    from auto_optimal_control.kernels.closed_form import IntegratorChains
    from auto_optimal_control.kernels.library import Kernels


def sample_segment(
    dynamics: "OdeSystem | RhsFunction",
    ta: float,
    tb: float,
    za: ArrayLike,
    m: int,
    sampler: Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    *,
    method: "MethodName" = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(t, z)``: the flow of ``dynamics`` from ``(ta, za)`` sampled between ``ta`` and ``tb``.

    A segment narrower than ``m`` distinct floats (two junctions at one instant, to
    rounding) is sampled at its two ends, and at zero width it is the one point: an
    integrator takes only strictly monotone times.

    Parameters
    ----------
    dynamics : OdeSystem | RhsFunction
        The dynamics.
    ta : float
        Start time.
    tb : float
        End time, on either side of ``ta``.
    za : ArrayLike
        States and costates at ``ta``.
    m : int
        Number of samples.
    sampler : Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]] | None, default None
        Integrates in place of FNI's ``solve_ivp``, given the times.
    method : MethodName, default 'DOP853'
        Integration method.
    rtol : float, default 1e-10
        Relative tolerance.
    atol : float, default 1e-12
        Absolute tolerance.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The times and the samples, a row each.
    """
    te = np.linspace(ta, tb, m)
    steps = np.diff(te)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        if ta == tb:
            return np.array([float(ta)]), np.asarray(za, dtype=float)[None, :].copy()
        te = np.array([ta, tb], dtype=float)
    if sampler is not None:
        return sampler(te)
    from fast_numerical_integration.integrators import solve_ivp

    sol = solve_ivp(dynamics, (ta, tb), za, t_eval=te, method=method, rtol=rtol, atol=atol)
    return sol.t, sol.y.T


def free_arc(
    shoot: "KernelsAt", t: float, z: NDArray[np.float64], flags: Mapping[int, int],
) -> NDArray[np.intc] | None:
    """The mode flags at the start of a free arc: from the signs of the
    mode functions, with the controls that have singular arcs at ``flags``.

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    t : float
        Start time.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int]
        The bound each held control is at, by control.

    Returns
    -------
    NDArray[np.intc] | None
        The flags, or ``None``.
    """
    k = shoot.kernels
    if not k.N_MODES:
        return None
    arc = np.array(k.initial_arc(t, z, shoot.params), dtype=np.intc)
    for c, flag in flags.items():
        arc[c] = flag
    return arc


class SegmentRules(KernelsAt, Protocol):
    """How a shooting has its segments propagated."""

    options: Integrator
    #: Rule R23: free arcs of integrator chains in closed form (None: integrated).
    chains: "IntegratorChains | None"
    #: Rule R60: so are the boundary arcs whose limits each bound one chain state.
    pinned_riding: bool
    max_nfev: int
    boundary_max_nfev: int | None
    boundary_stm_max_nfev: int | None
    jacobian_rtol: float | None
    tangent_rtol: float | None
    held_events: bool
    held_interior: int
    backward_segments: bool
    backward_fallback: bool


@dataclass(frozen=True, slots=True, eq=False)
class Front:
    """Where a propagation is: the time and the state, and their derivatives in the columns carried."""

    t: float
    dt: NDArray[np.float64]
    #: States and costates.
    z: NDArray[np.float64]
    d: NDArray[np.float64]


def active_arc(kernels: "Kernels", active: AbstractSet[int]) -> int | None:
    """The kernels' arc id for a set of limits ridden at once (None: free).

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    active : AbstractSet[int]
        The limits ridden.

    Returns
    -------
    int | None
        The id, or ``None``.
    """
    if not active:
        return None
    if len(active) == 1:
        return next(iter(active))
    return kernels.boundary_set(sorted(active))


def pins_of(shoot: SegmentRules, c: int) -> tuple[int, ...] | None:
    """The chains pinned by riding arc ``c`` (Lemma T''), or None if the arc is not
    of that kind or R60 is off.

    Parameters
    ----------
    shoot : SegmentRules
        How the segments are propagated.
    c : int
        The arc's id.

    Returns
    -------
    tuple[int, ...] | None
        The chains, or ``None``.
    """
    if not shoot.pinned_riding or shoot.chains is None or not shoot.chains.pinned_of:
        return None
    pins = [shoot.chains.pinned_of[cc] for cc in shoot.kernels.arc_constraints(c)]
    known = {j for j in pins if j is not None}
    return None if None in pins else tuple(sorted(known))


def propagate_segment(
    shoot: SegmentRules,
    kind: str | None,
    c: int | None,
    start: Front,
    tb: float,
    dtb: NDArray[np.float64],
    columns: Columns | None = None,
    *,
    cost: bool = False,
    held: Mapping[int, int] | None = None,
) -> tuple[ArcPropagation, Front]:
    """Propagate a free (``kind is None``), boundary or singular arc; chain ``D = dz/dv``.

    Parameters
    ----------
    shoot : SegmentRules
        How the segments are propagated.
    kind : str | None
        The arc's kind, ``None`` for a free arc.
    c : int | None
        Its id.
    start : Front
        Where it starts.
    tb : float
        End time.
    dtb : NDArray[np.float64]
        Its derivatives.
    columns : Columns | None, default None
        The derivatives carried along, ``None`` for none.
    cost : bool, default False
        Integrate the running cost too.
    held : Mapping[int, int] | None, default None
        On a free arc, the bound each held control is at, by control.

    Returns
    -------
    tuple[ArcPropagation, Front]
        The propagation, and where it ends.
    """
    k, p = shoot.kernels, shoot.params
    ta, dta, z, d = start.t, start.dt, start.z, start.d
    held, jac = held or {}, columns is not None
    if tb == ta:
        # Two events at one instant (touches seeded at one sample, as by symmetry):
        # the flow over no time is the identity, and its derivatives in the end
        # times are +-F there, the limit of the positive widths.
        if kind is None:
            f = (shoot.chains.rhs(z, p) if shoot.chains is not None and not held
                 else k.rhs_arc(ta, z, p, free_arc(shoot, ta, z, held)
                                if k.N_MODES else None))
        else:
            assert c is not None, "a boundary or singular arc names its limit or switch"
            f = k.boundary_rhs(c, ta, z, p) if kind == "boundary" else k.singular_rhs(c, ta, z, p)
        r = PropagationSuccess(t=ta, z=np.array(z, dtype=float), stm=np.eye(len(z)) if jac else None,
                               cost=0.0 if cost else None, dz_dp=None, dz_dt1=f, nfev=0)
        if jac:
            d = d + np.outer(f, dtb - dta)
        return r, Front(tb, dtb, r.z, d)
    if not tb > ta and not (shoot.backward_segments and tb < ta):
        raise ShootingError(f"arc times out of order: {ta} then {tb}", "negative_width")
    with_p = columns is not None and columns.n_params > 0
    if with_p and kind not in (None, "boundary"):
        raise ShootingError("no parameter sensitivities on a singular arc", "other")
    stm_rtol = shoot.jacobian_rtol if jac else None
    pins = pins_of(shoot, c) if kind == "boundary" and c is not None and not with_p else None
    try:
        if kind is None and shoot.chains is not None and not held and not with_p:
            r = shoot.chains.propagate(ta, z, tb, p, stm=jac, cost=cost)
            fa = shoot.chains.rhs(z, p)
        elif kind is None:
            arc = free_arc(shoot, ta, z, held)
            o = shoot.options
            r = k.propagate(ta, z, tb, p, stm=jac, cost=cost, arc=arc, frozen=sorted(held),
                            max_nfev=shoot.max_nfev, stm_rtol=stm_rtol, param_sensitivity=with_p,
                            method=o.method, rtol=o.rtol, atol=o.atol,
                            constraint_events=False)         # the arcs are given
            fa = k.rhs_arc(ta, z, p, r.arc0 if k.N_MODES else None)
        elif pins is not None and shoot.chains is not None:
            # Rule R60 (Lemma T''): every limit ridden bounds one chain state, so the
            # arc is the closed-form free flow with those chains' controls at 0.
            r = shoot.chains.propagate(ta, z, tb, p, stm=jac, cost=cost, pinned=pins)
            fa = shoot.chains.rhs(z, p, pins)
        elif kind == "boundary":
            assert c is not None, "a boundary arc names its limit set"
            cap = ((shoot.boundary_stm_max_nfev if jac else None) or shoot.boundary_max_nfev
                   or shoot.max_nfev)
            o = shoot.options
            r = k.propagate_boundary(
                c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=cap, held_events=shoot.held_events,
                stm_rtol=stm_rtol, param_sensitivity=with_p,
                tangent_rtol=shoot.tangent_rtol if jac and not with_p else None,
                held_interior=int(shoot.held_interior) if shoot.held_events and shoot.held_interior else 0,
                method=o.method, rtol=o.rtol, atol=o.atol)
            fa = k.boundary_rhs(c, ta, z, p)
        else:
            assert c is not None, "a singular arc names its switch"
            o = shoot.options
            r = k.propagate_singular(c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=shoot.max_nfev,
                                     method=o.method, rtol=o.rtol, atol=o.atol)
            fa = k.singular_rhs(c, ta, z, p)
    except RuntimeError as exc:
        if kind == "boundary" and tb < ta and shoot.backward_fallback:
            # Rule R10b: a negative-width arc is no answer, so its residual only has
            # to be continuous for Newton to step back. Riding backward is the
            # smooth extension (Lemma E) where riding exists; where it does not,
            # the free law from the same state agrees with it at zero width.
            return propagate_segment(shoot, None, None, start, tb, dtb, columns, cost=cost, held=held)
        failure = {None: "free_failed", "boundary": "riding_failed"}.get(kind, "singular_failed")
        if tb < ta:
            failure += " backward"
        message = f"propagation failed on [{ta}, {tb}]: {exc}"
        if kind == "boundary" and c is not None:
            raise RidingFailedError(message, failure, c, ta, z, tb) from exc
        raise ShootingError(message, failure) from exc
    if isinstance(r, ArcFailure):
        raise ShootingError(f"propagation failed with status {int(r.reason)}",
                            {None: "free_failed", "boundary": "riding_failed"}.get(
                                kind, "singular_failed"))
    if columns is not None:
        phi = r.stm
        assert phi is not None, "an STM is asked for with jac"
        d = phi @ d + np.outer(r.dz_dt1, dtb) - np.outer(phi @ fa, dta)
        if with_p:
            # Lemma RP (and Psi on a free arc): the parameters' own part of the flow.
            d[:, columns.first_param:] += np.asarray(r.dz_dp, dtype=float)
    return r, Front(tb, dtb, r.z, d)
