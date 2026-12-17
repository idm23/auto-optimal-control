"""What an extremal's samples say: its trajectory, violations and multiplier signs."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import ArcDiagnostics, ArcTrajectory, arc_values
from auto_optimal_control.arcs.segments import sample_segment

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def trajectory(
    self: "MultiArcShooting", v: NDArray[np.float64], n_points: int | None = None, *,
    rtol: float | None = None, atol: float | None = None,
) -> ArcTrajectory:
    """Every arc of the extremal at ``v``, sampled (401 points by default; see
    :meth:`_sampled`) at the shooting's own tolerances: ``rtol`` and ``atol`` are
    :meth:`SingleShooting.trajectory`'s, and must be None here.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int | None, default None
        Number of samples.
    rtol : float | None, default None
        Must be ``None``.
    atol : float | None, default None
        Must be ``None``.

    Returns
    -------
    ArcTrajectory
        The samples.

    Raises
    ------
    ValueError
        If ``rtol`` or ``atol`` is given.
    """
    if rtol is not None or atol is not None:
        raise ValueError("a multi-arc trajectory is sampled at the shooting's own tolerances")
    return self._sampled(v, 401 if n_points is None else n_points)


def sampled(self: "MultiArcShooting", v: NDArray[np.float64], n_points: int = 401) -> ArcTrajectory:
    """The extremal at ``v``, sampled on every arc (see :meth:`_trajectory`), as
    :meth:`trajectory` gives it. Recent results are reused for the same ``v``,
    parameters and settings.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 401
        Number of samples.

    Returns
    -------
    ArcTrajectory
        The samples.
    """
    return self.memoized("trajectory", self.memo_key(v, n_points), lambda: self._trajectory(v, n_points))


def sample_trajectory(self: "MultiArcShooting", v: NDArray[np.float64], n_points: int = 401) -> ArcTrajectory:
    """The extremal at ``v``, sampled on every arc.

    Returns a dict with ``t``, ``z``, ``u``, ``g`` (every path constraint),
    ``arc`` (on boundary arcs the kernels' arc id: the constraint, or
    ``N_CONSTRAINTS + k`` for set ``k`` of limits ridden at once; else -1),
    ``active`` (len, NC): which limits are ridden at each sample,
    ``singular`` (the switching function on singular arcs, else -1) and
    ``held`` (len, NSW): on free arcs, the bound (1 upper, 0 lower) each
    control with a singular arc holds, else -1. Plus ``junctions`` (the
    arc boundaries).

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 401
        Number of samples.

    Returns
    -------
    ArcTrajectory
        The samples.
    """

    k, p = self.kernels, self.params
    v = np.asarray(v, dtype=float)
    last = self.__dict__.get("_last_segments")
    if last is not None and not self._legacy and last[0] == self.memo_key(v):
        segs = last[1]
    else:
        _, _, segs = self._evaluate(v, jac=False)
    span = segs[-1][3] - self.t0
    ts_, zs_, us_, a, sg, h_d = [], [], [], [], [], []
    for kind, c, ta, tb, za, flags, _ in segs:
        npts = max(int(n_points * (tb - ta) / span), 2)
        te = np.linspace(ta, tb, npts)
        held = np.full(k.N_SWITCHING, -1)
        pins = self._pins_of(c) if kind == "boundary" and c is not None else None
        flags = flags or {}
        chains = self._chains
        if chains is not None and ((kind is None and not flags) or pins is not None):
            # R23 / R60 (Lemmas T, T''): the closed form at the samples.
            ts = te
            zs, us = chains.sample(ta, za, te, p, pinned=pins or ())
        elif kind is None:
            # Bang-bang switches are located as in propagate.
            o = self.options
            sol = k.trajectory(ta, za, tb, p, t_eval=te, arc=self._free_arc(ta, za, flags),
                               frozen=sorted(flags), method=o.method, rtol=o.rtol, atol=o.atol,
                               constraint_events=False)         # the arcs are given
            ts, zs, us = sol.t, sol.z, sol.u
            for cc, flag in flags.items():
                held[cc] = flag
            # The law at a frozen control's S may disagree with the bound held.
            if flags:
                us = np.array(us, dtype=float)
                for cc, flag in flags.items():
                    sw = k.system.switching_functions[cc]
                    j = list(k.system.controls).index(sw.control)
                    lo, hi = k.control_bounds_batch(ts, zs, p)
                    us[:, j] = hi[:, j] if flag else lo[:, j]
        else:
            dyn = k.BoundaryDynamics if kind == "boundary" else k.SingularDynamics
            ctl = k.boundary_control if kind == "boundary" else k.singular_control
            assert c is not None, "a boundary or singular arc names its limit or switch"
            o = self.options
            # A boundary arc's samples in one compiled call (the same steps).
            sampler = ((lambda te, c=c, o=o, ta=ta, tb=tb, za=za:
                        k.sample_boundary(c, ta, tb, za, te, p, method=o.method, rtol=o.rtol, atol=o.atol))
                       if kind == "boundary" else None)
            ts, zs = sample_segment(dyn(c, p), ta, tb, za, npts, sampler=sampler,
                                    method=o.method, rtol=o.rtol, atol=o.atol)
            us = (k.boundary_control_batch(c, ts, zs, p) if kind == "boundary"
                  else [ctl(c, ti, zi, p) for ti, zi in zip(ts, zs, strict=True)])
        npt = len(ts)
        ts_.append(np.asarray(ts, dtype=float).reshape(npt))
        zs_.append(np.asarray(zs, dtype=float).reshape(npt, -1))
        us_.append(np.asarray(us, dtype=float).reshape(npt, -1) if np.size(us)
                   else np.zeros((npt, 0)))
        a.append(np.full(npt, c if kind == "boundary" else -1))
        sg.append(np.full(npt, c if kind == "singular" else -1))
        h_d.append(np.broadcast_to(held, (npt, len(held))))
    ts_, zs_, us_ = np.concatenate(ts_), np.concatenate(zs_), np.concatenate(us_)
    g_mat = k.constraint_batch(ts_, zs_, p).reshape(len(ts_), -1)
    a = np.concatenate(a)
    sg, h_d = np.concatenate(sg), np.concatenate(h_d)
    active = np.zeros((len(ts_), k.N_CONSTRAINTS), dtype=bool)
    for aid in set(a.tolist()) - {-1}:
        active[np.ix_(aid == a, list(k.arc_constraints(aid)))] = True
    return ArcTrajectory(t=ts_, z=zs_, u=us_.reshape(len(ts_), -1), g=g_mat, arc=a,
                         active=active, singular=sg, held=h_d.reshape(len(ts_), k.N_SWITCHING),
                         junctions=np.array([s[2] for s in segs[1:]]))


def constraint_violation(self: "MultiArcShooting", v: NDArray[np.float64], n_points: int = 2001) -> NDArray[np.float64]:
    """Per path constraint, the largest ``max(0, g)`` off its boundary
    arcs, or the largest bound violation of its boundary control on them.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 2001
        Number of samples.

    Returns
    -------
    NDArray[np.float64]
        One value per path constraint.
    """
    tr = self.trajectory(v, n_points)
    return self._violations(tr)[0]


def max_violation(self: "MultiArcShooting", v: NDArray[np.float64], n_points: int = 2001) -> float:
    """The largest violation of a path constraint or of an arc's control bounds.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 2001
        Number of samples.

    Returns
    -------
    float
        Its value.
    """
    tr = self.trajectory(v, n_points)
    per_constraint, _ = self._violations(tr)
    worst = [float(np.max(per_constraint, initial=0.0))]
    worst += self._singular_bound_violation(tr)
    return max(worst)


def bound_violation(
    self: "MultiArcShooting", tr: ArcTrajectory, on: NDArray[np.bool_],
) -> float:
    """How far the controls leave their bounds on some of the samples.

    Parameters
    ----------
    tr : ArcTrajectory
        The sampled extremal.
    on : NDArray[np.bool_]
        Which samples.

    Returns
    -------
    float
        The largest violation, zero when they stay inside.
    """
    k, p = self.kernels, self.params
    idx = np.flatnonzero(on)
    if not len(idx):
        return 0.0
    lo, hi = k.control_bounds_batch(tr.t[idx], tr.z[idx], p)
    u = tr.u[idx]
    return max(float(np.max(np.maximum(lo - u, u - hi), initial=0.0)), 0.0)


def singular_bound_violation(self: "MultiArcShooting", tr: ArcTrajectory) -> list[float]:
    """How far the control of each singular arc leaves its bounds.

    Parameters
    ----------
    tr : ArcTrajectory
        The sampled extremal.

    Returns
    -------
    list[float]
        One value per singular arc.
    """
    return [self._bound_violation(tr, tr.singular == c)
            for kind, c, _ in self.arcs if kind.startswith("singular")]


def violations(
    self: "MultiArcShooting", tr: ArcTrajectory,
) -> tuple[NDArray[np.float64], list[float]]:
    """Per constraint, the largest ``max(0, g)`` where it is not ridden (free
    arcs and other limits' arcs), raised to the bound violation of the
    controls where it is; and per boundary arc that bound violation.

    Parameters
    ----------
    tr : ArcTrajectory
        The sampled extremal.

    Returns
    -------
    tuple[NDArray[np.float64], list[float]]
        The violations per constraint and per boundary arc.
    """
    k = self.kernels
    out = np.zeros(k.N_CONSTRAINTS)
    for c in range(k.N_CONSTRAINTS):
        off = ~tr.active[:, c]
        if off.any():
            out[c] = max(float(tr.g[off, c].max()), 0.0)
    bound = []
    for kind, c, _ in self.arcs:
        if kind != "boundary":
            continue
        worst = self._bound_violation(tr, tr.active[:, c])
        bound.append(worst)
        out[c] = max(out[c], worst)
    return out, bound


def diagnostics(self: "MultiArcShooting", v: NDArray[np.float64], n_points: int = 401) -> ArcDiagnostics:
    """Checks of a solution beyond the residual.

    Returns an :class:`ArcDiagnostics`: ``free_arc_violation`` (per constraint, wherever it
    is not ridden: free arcs and other limits' arcs), ``touch_nu``
    (should be >= 0), ``boundary_pi``, and per boundary arc the range of
    its multiplier ``mu`` (should be >= 0) and of its controls along the
    arc, and ``boundary_bound_violation``: how far those controls leave
    their bounds (0 when they stay inside).

    For singular arcs: per arc the range of the singular control
    (``singular_u``), how far it leaves its bounds
    (``singular_bound_violation``, 0 inside), and the range of the
    Legendre-Clebsch coefficient ``-dS''/du`` (``singular_legendre``,
    should be >= 0). ``held_sign_violation`` is, per switching function
    with a singular arc, the largest ``S`` where the free arcs hold the
    upper bound or ``-S`` where they hold the lower one (should be <= 0:
    the bound held is the one the law would pick).

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 401
        Number of samples.

    Returns
    -------
    ArcDiagnostics
        The checks.
    """
    k, p = self.kernels, self.params
    tr = self.trajectory(v, n_points)
    arcs = self.unpack_arcs(v)
    free = np.zeros(k.N_CONSTRAINTS)
    for c in range(k.N_CONSTRAINTS):
        off = ~tr.active[:, c]
        if off.any():
            free[c] = max(float(tr.g[off, c].max()), 0.0)
    _, bound = self._violations(tr)
    out = ArcDiagnostics(
        free_arc_violation=free,
        boundary_bound_violation=bound,
        touch_nu=[float(arc_values(a)[1]) for (kind, *_), a in zip(self.arcs, arcs, strict=True)
                  if kind == "touch"],
        boundary_pi=[np.asarray(arc_values(a)[2], dtype=float)
                     for (kind, *_), a in zip(self.arcs, arcs, strict=True) if kind == "boundary"],
        boundary_mu=[],
        boundary_mu_rise=[],
        boundary_u=[],
        singular_u=[],
        singular_legendre=[],
        singular_bound_violation=self._singular_bound_violation(tr),
        held_sign_violation={},
    )
    for kind, c, _ in self.arcs:
        if kind == "boundary":
            on = tr.active[:, c]
            mu = []
            for ti, zi, aid in zip(tr.t[on], tr.z[on], tr.arc[on], strict=True):
                m_ = np.atleast_1d(k.boundary_multiplier(aid, ti, zi, p))
                mu.append(float(m_[0] if aid < k.N_CONSTRAINTS
                                else m_[list(k.arc_constraints(aid)).index(c)]))
            out.boundary_mu.append((min(mu), max(mu)))
            # mu(t) = int_t^{t_out} eta with eta >= 0 (order 1): it may not rise along an
            # arc. The largest rise within each stretch of riding c (several arcs of c are
            # separate stretches).
            idx = np.flatnonzero(on)
            rise = 0.0
            for run in np.split(np.arange(len(mu)), np.flatnonzero(np.diff(idx) > 1) + 1):
                m_run = np.asarray(mu, dtype=float)[run]
                if len(m_run):
                    rise = max(rise, float(np.max(m_run - np.minimum.accumulate(m_run))))
            out.boundary_mu_rise.append(rise)
            out.boundary_u.append((tr.u[on].min(axis=0), tr.u[on].max(axis=0)))
        elif kind.startswith("singular"):
            on = tr.singular == c
            lc = [k.singular_legendre(c, ti, zi, p)
                  for ti, zi in zip(tr.t[on], tr.z[on], strict=True)]
            out.singular_legendre.append((min(lc), max(lc)))
            out.singular_u.append((tr.u[on].min(axis=0), tr.u[on].max(axis=0)))
    for c in self.frozen:
        on = np.flatnonzero(tr.held[:, c] >= 0)
        worst = -np.inf
        for i in on:
            s = k.switching(tr.t[i], tr.z[i], p)[c]
            worst = max(worst, s if tr.held[i, c] == 1 else -s)
        out.held_sign_violation[c] = float(worst)
    return out
