"""Propagating one segment of a structure: free, on a limit, or singular."""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import EdgeReachedError, ShootingError
from auto_optimal_control.kernels.kernel_types import ArcFailure, ArcPropagation, PropagationSuccess

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName, OdeSystem, RhsFunction

    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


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
    self: "MultiArcShooting", t: float, z: NDArray[np.float64], flags: Mapping[int, int],
) -> NDArray[np.intc] | None:
    """The mode flags at the start of a free arc: from the signs of the
    mode functions, with the controls that have singular arcs at ``flags``.

    Parameters
    ----------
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
    k = self.kernels
    if not k.N_MODES:
        return None
    arc = np.array(k.initial_arc(t, z, self.params), dtype=np.intc)
    for c, flag in flags.items():
        arc[c] = flag
    return arc


def pins_of(self: "MultiArcShooting", c: int) -> tuple[int, ...] | None:
    """The chains pinned by riding arc ``c`` (Lemma T''), or None if the arc is not
    of that kind or R60 is off.

    Parameters
    ----------
    c : int
        The arc's id.

    Returns
    -------
    tuple[int, ...] | None
        The chains, or ``None``.
    """
    if not self.pinned_riding or self._chains is None or not self._chains.pinned_of:
        return None
    cache = self.__dict__.setdefault("_pins_cache", {})
    if c not in cache:
        of = self._chains.pinned_of
        pins = [of[cc] for cc in self.kernels.arc_constraints(c)]
        known = [j for j in pins if j is not None]
        cache[c] = None if len(known) != len(pins) else tuple(sorted(set(known)))
    return cache[c]


def propagate_segment(
    self: "MultiArcShooting",
    kind: str | None,
    c: int | None,
    ta: float,
    dta: NDArray[np.float64],
    z: NDArray[np.float64],
    d: NDArray[np.float64],
    tb: float,
    dtb: NDArray[np.float64],
    jac: bool,
    cost: bool = False,
    flags: Mapping[int, int] | None = None,
) -> "tuple[ArcPropagation, NDArray[np.float64]]":
    """Propagate a free (``kind is None``), boundary or singular arc; chain ``D = dz/dv``.

    Parameters
    ----------
    kind : str | None
        The arc's kind, ``None`` for a free arc.
    c : int | None
        Its id.
    ta : float
        Start time.
    dta : NDArray[np.float64]
        Its derivatives in the unknowns.
    z : NDArray[np.float64]
        States and costates at the start.
    d : NDArray[np.float64]
        Their derivatives in the unknowns.
    tb : float
        End time.
    dtb : NDArray[np.float64]
        Its derivatives in the unknowns.
    jac : bool
        Carry the derivatives along.
    cost : bool, default False
        Integrate the running cost too.
    flags : Mapping[int, int] | None, default None
        The bound each held control is at, by control.

    Returns
    -------
    tuple[ArcPropagation, NDArray[np.float64]]
        The propagation, and the end's derivatives in the unknowns.
    """
    k, p = self.kernels, self.params
    if tb == ta:
        # Two events at one instant (touches seeded at one sample, as by symmetry):
        # the flow over no time is the identity, and its derivatives in the end
        # times are +-F there, the limit of the positive widths.
        if kind is None:
            f = (self._chains.rhs(z, p) if self._chains is not None and not flags
                 else k.rhs_arc(ta, z, p, self._free_arc(ta, z, flags or {})
                                if k.N_MODES else None))
        else:
            assert c is not None, "a boundary or singular arc names its limit or switch"
            f = k.boundary_rhs(c, ta, z, p) if kind == "boundary" else k.singular_rhs(c, ta, z, p)
        r = PropagationSuccess(t=ta, z=np.array(z, dtype=float), stm=np.eye(len(z)) if jac else None,
                               cost=0.0 if cost else None, dz_dp=None, dz_dt1=f, nfev=0)
        if jac:
            d = d + np.outer(f, dtb - dta)
        return r, d
    if not tb > ta and not (self.backward_segments and tb < ta):
        raise ShootingError(f"arc times out of order: {ta} then {tb}", "negative_width")
    with_p = bool(jac and self.param_columns)
    if with_p and kind not in (None, "boundary"):
        raise ShootingError("no parameter sensitivities on a singular arc", "other")
    stm_rtol = self.jacobian_rtol if jac else None
    pins = self._pins_of(c) if kind == "boundary" and c is not None and not with_p else None
    try:
        if kind is None and self._chains is not None and not flags and not with_p:
            r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost)
            fa = self._chains.rhs(z, p)
        elif kind is None:
            arc = self._free_arc(ta, z, flags or {})
            o = self.options
            r = k.propagate(ta, z, tb, p, stm=jac, cost=cost, arc=arc, frozen=sorted(flags or {}),
                            max_nfev=self.max_nfev, stm_rtol=stm_rtol, param_sensitivity=with_p,
                            method=o.method, rtol=o.rtol, atol=o.atol,
                            constraint_events=False)         # the arcs are given
            fa = k.rhs_arc(ta, z, p, r.arc0 if k.N_MODES else None)
        elif pins is not None and self._chains is not None:
            # Rule R60 (Lemma T''): every limit ridden bounds one chain state, so the
            # arc is the closed-form free flow with those chains' controls at 0.
            r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost, pinned=pins)
            fa = self._chains.rhs(z, p, pins)
        elif kind == "boundary":
            assert c is not None, "a boundary arc names its limit set"
            cap = ((self.boundary_stm_max_nfev if jac else None) or self.boundary_max_nfev
                   or self.max_nfev)
            o = self.options
            r = k.propagate_boundary(
                c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=cap, held_events=self.held_events,
                stm_rtol=stm_rtol, param_sensitivity=with_p,
                tangent_rtol=self.tangent_rtol if jac and not with_p else None,
                held_interior=int(self.held_interior) if self.held_events and self.held_interior else 0,
                method=o.method, rtol=o.rtol, atol=o.atol)
            fa = k.boundary_rhs(c, ta, z, p)
        else:
            assert c is not None, "a singular arc names its switch"
            o = self.options
            r = k.propagate_singular(c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=self.max_nfev,
                                     method=o.method, rtol=o.rtol, atol=o.atol)
            fa = k.singular_rhs(c, ta, z, p)
    except RuntimeError as exc:
        if kind == "boundary" and c is not None and self._find_edges:
            edge = self._riding_edge(c, ta, z, tb)
            if edge is not None:
                raise EdgeReachedError(f"riding failed past {edge} on [{ta}, {tb}]: {exc}",
                                       edge, ta, tb) from exc
        if kind == "boundary" and tb < ta and self.backward_fallback:
            # Rule R10b: a negative-width arc is no answer, so its residual only has
            # to be continuous for Newton to step back. Riding backward is the
            # smooth extension (Lemma E) where riding exists; where it does not,
            # the free law from the same state agrees with it at zero width.
            return self._segment(None, None, ta, dta, z, d, tb, dtb, jac, cost, flags or {})
        failure = {None: "free_failed", "boundary": "riding_failed"}.get(kind, "singular_failed")
        if tb < ta:
            failure += " backward"
        raise ShootingError(f"propagation failed on [{ta}, {tb}]: {exc}", failure) from exc
    if isinstance(r, ArcFailure):
        raise ShootingError(f"propagation failed with status {int(r.reason)}",
                            {None: "free_failed", "boundary": "riding_failed"}.get(
                                kind, "singular_failed"))
    if jac:
        phi = r.stm
        assert phi is not None, "an STM is asked for with jac"
        d = phi @ d + np.outer(r.dz_dt1, dtb) - np.outer(phi @ fa, dta)
        if with_p:
            # Lemma RP (and Psi on a free arc): the parameters' own part of the flow.
            d[:, self._param_offset:] += np.asarray(r.dz_dp, dtype=float)
    return r, d
