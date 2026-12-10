"""Extremals without a boundary-value problem: integrate the canonical system from one end.

A solve fixes both ends of the motion and searches for the costates that join
them. Generation fixes only the start. From ``x0`` and any costates ``lam0``
(on ``H = 0`` when the final time is free) the state and costate equations
integrate to *some* end ``x(T)``, and the extremal found is exact for the
problem from ``x0`` to that end: when both ends are fixed states, the costates
are free at both ends, so nothing else has to hold there. Many extremals, from
any starts to wherever they lead, are the data of
:mod:`~auto_optimal_control.embedding`.

Path constraints are what make this more than one integration. A trajectory
from arbitrary costates either stays inside its limits (then it is a valid
extremal as it stands) or breaks one, and then it is not an extremal of the
constrained problem at all. :class:`ExtremalGenerator` turns each violation
into a boundary arc and moves the unknowns ``(lam0, t_in, t_out, pi)`` by the
smallest step (minimum-norm Newton) that makes every junction condition hold:
the same rows :class:`~auto_optimal_control.shooting.MultiArcShooting`
imposes, tangency (``dg/dt = 0``) at an order-1 entry where ``H`` is regular
and ``H`` continuity where a control may jump, and ``mu = 0`` at an exit. The
end conditions are not among them, so this projection is not a solve: the end
is whatever the extremal reaches. All the junctions are local conditions;
none couples to the far end.

Only order-1 limits are supported, and arcs must lie strictly inside the
motion (a sample whose limit is violated at either end is rejected).
"""

import contextlib
import logging
import time
from collections.abc import Collection, Container, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.build import running_cost
from auto_optimal_control.homotopy import OFF
from auto_optimal_control.kernel_types import PropagationFailure, PropagationSuccess
from auto_optimal_control.shooting import MultiArcShooting, Segment, ShootingError, Tolerances

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.homotopy import Homotopy

logger = logging.getLogger(__name__)

_FAILURES = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


class RejectedError(Exception):
    """A draw that does not give a valid extremal; ``reason`` says why."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Checks:
    """What :meth:`ExtremalGenerator.check` finds of an extremal."""

    violation: float
    multiplier_min: float
    pi_min: float
    bound_violation: float
    hamiltonian: float


@dataclass
class Extremal:
    """One exact extremal from ``x0`` at ``t0`` to ``xf`` at ``tf``.

    ``arcs`` are its :class:`~auto_optimal_control.shooting.MultiArcShooting`
    entries (``("enter", c)`` and ``("exit", c)`` in time order) and ``values``
    per arc, in the order entered, ``(t_in, t_out, pi)``. ``junction_residual``
    is the largest junction condition (and ``H(t0)`` when the final time is
    free) left after the projection, ``cost`` the running cost, and
    ``checks`` what :meth:`ExtremalGenerator.check` found (None when it was stored
    without them), ``anchored`` the limit it was anchored on (None if that arc closed
    or it was not anchored) and ``truncated`` why it was truncated (False if not).
    """

    x0: NDArray[np.float64]
    lam0: NDArray[np.float64]
    t0: float
    tf: float
    xf: NDArray[np.float64]
    lamf: NDArray[np.float64]
    arcs: tuple[tuple[str, int], ...]
    values: tuple[tuple[float, ...], ...]
    cost: float
    junction_residual: float
    checks: Checks | None = None
    anchored: str | None = None
    truncated: str | bool = False

    @property
    def structure(self) -> tuple[tuple[str, int], ...]:
        """The arcs as a hashable tuple of ``(event, constraint)``."""
        return tuple((e, int(c)) for e, c in self.arcs)


#: An arc of a generated structure: ``(limit, t_in, t_out, pi)`` (``t_out`` NaN while open).
Arc = tuple[int, float, float, float]


class GeneratorOptions(TypedDict, total=False):
    """The keyword options of :class:`ExtremalGenerator` (its constructor's)."""

    rtol: float
    atol: float
    n_points: int
    tol: float
    max_rounds: int | None
    max_newton: int
    truncate: bool
    vary_start: str
    start_scale: float


class ExtremalGenerator:
    """Generate exact extremals of one problem by integrating from the start.

    Parameters
    ----------
    kernels, params
        The exact problem's kernels and runtime parameters, as a solve uses
        them (:meth:`from_homotopy` takes both from a
        :class:`~auto_optimal_control.homotopy.Homotopy`). Only the dynamics,
        cost and limits matter here: the problem's end conditions are not used.
    n_points : int
        Samples per motion when looking for violated limits; each local peak
        is then refined to its exact height.
    tol : float
        The junction conditions are met to this (absolute) level.
    """

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike,
        *,
        rtol: float = 1e-12,
        atol: float = 1e-12,
        n_points: int = 1201,
        tol: float = 1e-10,
        max_rounds: int | None = None,
        max_newton: int = 60,
        truncate: bool = True,
        vary_start: str = "none",
        start_scale: float = 1e-2,
    ) -> None:
        self.kernels = k = kernels
        self.params = np.asarray(params, dtype=float)
        self.options = Tolerances(rtol=rtol, atol=atol)
        # Right-hand-side evaluations allowed per integration: past this a stiff or
        # stalled integration fails instead of running on (the shooting has its own).
        self.max_nfev = 200000
        self.n_points = n_points
        self.tol = tol
        self.max_rounds = max_rounds or 4 * max(k.N_CONSTRAINTS, 1) + 8
        self.max_newton = max_newton
        # When an arc cannot be made valid, end the motion just before it instead.
        self.truncate = truncate
        # Which parts of the start the projection may move: "none", "positions" (the
        # first third of the states, for a jerk-controlled chain: rest stays rest) or "all".
        n = k.N_STATES
        self._vary = {"none": np.zeros(0, dtype=int), "positions": np.arange(n // 3),
                      "all": np.arange(n)}[vary_start]
        self.start_scale = start_scale
        self.debug = False
        # The states an anchor may move to reach its limit (None: all). For a torque limit
        # under jerk control the accelerations reach it with the least disturbance.
        self.anchor_states = None
        # Seconds one draw may take before it is rejected (None: no limit).
        self.max_seconds = None
        self._deadline = np.inf
        bad = [k.CONSTRAINT_NAMES[c] for c in range(k.N_CONSTRAINTS)
               if k.CONSTRAINT_ORDERS[c] != 1 or not k.EXACT_ARCS[c]]
        self.unsupported = bad
        # Regular H (no bang-bang control): an order-1 entry is tangential even
        # with a control at its bound, since the clipped law is continuous.
        self.regular = not k.N_SWITCHING
        self.free_time = bool(k.FREE_FINAL_TIME)
        probe = MultiArcShooting(k, self.params)
        self.t0 = probe.t0
        self.fixed_tf = probe.fixed_tf
        # Offsets of the limits (g - off <= 0) among the parameters, when the kernels have
        # them (the regularized kernels a regular problem is solved on): an arc is then born
        # at the peak of its violation, with the limit raised to it, and grown as the offset
        # falls back to zero.
        names = list(k.param_names)
        self._offsets = {c: names.index(OFF + k.CONSTRAINT_NAMES[c])
                         for c in range(k.N_CONSTRAINTS) if OFF + k.CONSTRAINT_NAMES[c] in names}
        self.birth_steps = 200
        # A new arc's length, as a fraction of the motion, is drawn from this range.
        self.arc_fraction = (0.02, 0.3)
        # How far past the drawn duration a motion may be extended to reach a peak.
        self.extend = 3.0

    def _out_of_time(self) -> None:
        if time.perf_counter() > self._deadline:
            raise RejectedError("out of time", f"{self.max_seconds} s")

    @classmethod
    def from_homotopy(
        cls, homotopy: "Homotopy", params: Sequence[float], **kwargs: Unpack[GeneratorOptions],
    ) -> "ExtremalGenerator":
        """The generator of the problem ``homotopy`` solves (its policy applied)."""
        homotopy.params = np.asarray(params, dtype=float)
        return cls(homotopy.exact_kernels, homotopy.exact_params(), **kwargs)

    # -- the shooting of one structure -----------------------------------------

    def _shooting(
        self, x0: NDArray[np.float64], arcs: Sequence[Arc],
    ) -> tuple[MultiArcShooting, list[int]]:
        """``MultiArcShooting`` for arcs ``[(c, t_in, t_out, pi), ...]`` and the order of their events."""
        events = []
        for i, (c, t_in, t_out, _) in enumerate(arcs):
            events.append((t_in, 0, "enter", c, i))
            if not np.isnan(t_out):           # an arc open at the end has no exit
                events.append((t_out, 1, "exit", c, i))
        events.sort(key=lambda e: (e[0], e[1]))
        entries = [(kind, c) for _, _, kind, c, _ in events]
        order = [i for _, _, kind, _, i in events if kind == "enter"]
        shoot = MultiArcShooting(self.kernels, self.params, entries, x0=x0, open_end=True,
                                 rtol=self.options.rtol, atol=self.options.atol)
        if self.regular:
            shoot.tangent_junctions = True
        shoot.max_nfev = 200000
        return shoot, order

    def _pack(
        self,
        shoot: MultiArcShooting,
        order: Sequence[int],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
    ) -> NDArray[np.float64]:
        base = shoot.pack(lam0, None, tf if self.free_time else None)
        values = [(arcs[i][1], arcs[i][2], [arcs[i][3]]) for i in order]
        return shoot.pack_arcs(base, values)

    def _rows(
        self,
        shoot: MultiArcShooting,
        order: Sequence[int],
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        jac: bool = True,
        start: Sequence[int] = (),
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64], list[Segment]]:
        """Junction rows (and ``H(t0)``), and their Jacobian in ``(lam0, per arc t_in, t_out, pi)``,
        then in the start states ``start`` (exact: the STM carries their columns)."""
        k, n = self.kernels, self.kernels.N_STATES
        v = self._pack(shoot, order, lam0, arcs, tf)
        shoot.start_columns = tuple(int(i) for i in start) if jac else ()
        try:
            res, jac_full, segs = shoot._evaluate(v, jac=jac)
        finally:
            shoot.start_columns = ()
        nb = len(shoot._rows)
        rows = list(res[nb:])
        z0 = np.concatenate([x0, lam0])
        cols = shoot.n_free + np.arange(n)
        jac_rows = None
        m = len(arcs)
        if jac_full is not None:
            # Columns: lam0, then the arcs in the caller's order.
            jw = np.zeros((len(res) - nb, n + 3 * m))
            jw[:, :n] = jac_full[nb:, cols]
            for pos, i in enumerate(order):
                jw[:, self._arc_columns(n, i, arcs[i])] = jac_full[nb:, shoot._arc_slices[pos]]
            jac_rows = np.hstack([jw, jac_full[nb:, shoot.n_unknowns:]])
        if self.free_time:
            rows.append(k.hamiltonian(self.t0, z0, self.params))
            if jac_rows is not None:
                _, h_z = k.hamiltonian_gradient(self.t0, z0, self.params)
                extra = np.zeros(jac_rows.shape[1])
                extra[:n] = h_z[n:]
                if len(start):
                    extra[n + 3 * m:] = np.asarray(h_z)[list(start)]
                jac_rows = np.vstack([jac_rows, extra])
        return np.asarray(rows, dtype=float), jac_rows, v, segs

    @staticmethod
    def _arc_columns(n: int, i: int, arc: tuple[int, float, float, float]) -> list[int]:
        """Columns of arc ``i`` among ``(lam0, per arc t_in, t_out, pi)``; no ``t_out`` if open."""
        base = n + 3 * i
        return [base, base + 2] if np.isnan(arc[2]) else [base, base + 1, base + 2]

    def _settle_exits(
        self,
        x: NDArray[np.float64],
        lam: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        skip: Container[int] = (),
    ) -> tuple[list[Arc], set[int]]:
        """Each arc's exit at the first zero of its ``mu``, found along the arc.

        An exit is an event, not an unknown: riding until the multiplier
        reaches zero is a simple root in time, where ``mu(t_out) = 0`` as a
        Newton row jumps whenever the riding control's active bounds change.
        Arcs with another event inside them keep their exit as an unknown.
        Returns ``(arcs, settled)``: the arcs, and the indices whose exit was set."""
        k, p = self.kernels, self.params
        span = tf - self.t0
        arcs = list(arcs)
        settled: set[int] = set()
        for i in sorted(range(len(arcs)), key=lambda j: arcs[j][1]):
            if i in skip:
                continue
            c, t_in, t_out, pi = arcs[i]
            others = [a[1] for j, a in enumerate(arcs) if j != i and a[1] > t_in] \
                + [a[2] for j, a in enumerate(arcs) if j != i and not np.isnan(a[2]) and a[2] > t_in]
            horizon = min([*others, tf])
            if not np.isnan(t_out) and t_out > horizon:
                continue                      # another event inside the arc: Newton keeps t_out
            probe = list(arcs)
            # Only the arc's first moment: its start state after the jump.
            probe[i] = (c, t_in, min(t_in + 1e-6 * span, horizon), pi)
            shoot, order = self._shooting(x, probe)
            _, _, _v, segs = self._rows(shoot, order, x, lam, probe, tf, jac=False)
            seg = next(sg for sg in segs
                       if sg[0] == "boundary" and abs(sg[2] - t_in) < 1e-14 * max(1, abs(t_in)) + 1e-15)
            aid, za = seg[1], seg[4]
            assert aid is not None, "a boundary segment names its arc"
            where = list(k.arc_constraints(aid)).index(c)

            def mu_at(t: float, z: NDArray[np.float64], aid: int = aid, where: int = where) -> float:
                return float(np.atleast_1d(k.boundary_multiplier(aid, t, z, p))[where])

            n_grid = 48
            grid = np.linspace(t_in, horizon, n_grid + 1)
            z, t_prev = za, t_in
            exit_at = None
            riding = True
            for tg in grid[1:]:
                self._out_of_time()
                try:
                    r = k.propagate_boundary(aid, t_prev, z, tg, p,
                                             rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
                    z_next = r.z if isinstance(r, PropagationSuccess) else None
                except RuntimeError:
                    z_next = None
                m = mu_at(tg, z_next) if z_next is not None else np.nan
                if not np.isfinite(m):
                    # The arc cannot be ridden this far (its control would leave its
                    # bounds): how far it can, by bisection, so a short arc survives.
                    # Only needed when the first step fails (else the last good grid
                    # point will do), and only roughly: the arc-length search calls this
                    # many times.
                    riding = False
                    lo, hi = t_prev, tg
                    for _ in range(12 if t_prev == t_in else 0):
                        self._out_of_time()
                        mid = 0.5 * (lo + hi)
                        try:
                            rm = k.propagate_boundary(aid, t_prev, z, mid, p,
                                                      rtol=self.options.rtol, atol=self.options.atol,
                                                      max_nfev=self.max_nfev)
                            ok = isinstance(rm, PropagationSuccess) and np.isfinite(mu_at(mid, rm.z))
                        except RuntimeError:
                            ok = False
                        if ok:
                            lo = mid
                        else:
                            hi = mid
                        if hi - lo < 1e-9 * span:
                            break
                    t_prev = lo
                    break
                if m < 0:
                    lo, hi, zlo = t_prev, tg, z
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        rm = k.propagate_boundary(aid, lo, zlo, mid, p,
                                                  rtol=self.options.rtol, atol=self.options.atol,
                                                  max_nfev=self.max_nfev)
                        if mu_at(mid, rm.z) < 0:
                            hi = mid
                        else:
                            lo, zlo = mid, rm.z
                        if hi - lo < 1e-14 * max(1.0, abs(hi)):
                            break
                    exit_at = 0.5 * (lo + hi)
                    break
                assert z_next is not None, "mu is finite only where the arc was ridden"
                z, t_prev = z_next, tg
            if exit_at is None and not riding:
                # Riding fails before mu reaches zero: leave the exit to Newton, from there.
                # An arc that cannot be ridden at all dies (the caller removes it).
                end = max(t_prev, t_in + 1e-9 * span)
                arcs[i] = (c, t_in, end if np.isnan(t_out) else min(t_out, end), pi)
                continue
            if exit_at is None:
                if horizon < tf:
                    continue                  # mu stays positive up to the next event
                exit_at = np.nan              # it rides to the end
            elif exit_at - t_in < 1e-9 * span:
                exit_at = t_in + 1e-9 * span  # it dies: the caller removes it
            arcs[i] = (c, t_in, exit_at, pi)
            settled.add(i)
        return arcs, settled

    def _project(
        self,
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        touch: Collection[int] = (),
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[tuple[int, float, float, float]], float]:
        """Minimum-norm Newton onto the entry conditions, with the exits settled as events.

        The unknowns are ``lam0``, each arc's ``(t_in, pi)`` (and ``t_out``
        where it cannot be settled) and the components of the start ``x0``
        that :attr:`vary_start` frees. The exits move with them: their
        dependence enters the Jacobian through the exit rows (a Schur
        complement). Arcs in ``touch`` are contacts: zero jump, a fixed tiny
        width, and only their entry rows (the peak of ``g`` at the limit).
        Returns ``(x0, lam0, arcs, residual)``."""
        n = self.kernels.N_STATES
        s_lam = max(float(np.linalg.norm(lam0)) / np.sqrt(n), 1e-12)
        span = tf - self.t0
        vary = self._vary
        nv = len(vary)
        m = len(arcs)

        def unknowns(
            x: NDArray[np.float64], lam: NDArray[np.float64], arcs_: Sequence[Arc],
        ) -> NDArray[np.float64]:
            return np.concatenate([lam] + [[a[1], a[2], a[3]] for a in arcs_] + [x[vary]])

        def split(
            w: NDArray[np.float64], arcs_: Sequence[Arc],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Arc]]:
            lam = w[:n]
            out = [(c, w[n + 3 * i], w[n + 3 * i + 1], w[n + 3 * i + 2])
                   for i, (c, *_) in enumerate(arcs_)]
            x = x0.copy()
            x[vary] = w[len(w) - nv:]
            return x, lam, out

        def check(arcs_: Sequence[Arc]) -> None:
            for c, t_in, t_out, _ in arcs_:
                end = tf if np.isnan(t_out) else t_out
                if not (self.t0 < t_in < end <= tf) or (end == tf and not np.isnan(t_out)):
                    raise ShootingError(f"an arc left the motion or closed: limit {c}, "
                                        f"t_in {t_in:.6g}, t_out {t_out:.6g}, t0 {self.t0:.6g}, tf {tf:.6g}")

        def rows_at(
            x: NDArray[np.float64],
            lam: NDArray[np.float64],
            arcs_: Sequence[Arc],
            jac: bool,
            start: Sequence[int] = (),
        ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, dict[int, int]]:
            check(arcs_)
            shoot, order = self._shooting(x, arcs_)
            r, jac_full, _, _ = self._rows(shoot, order, x, lam, arcs_, tf, jac=jac, start=start)
            # Which row is each arc's exit row (events: an entry has q + 1 rows, an exit one).
            exit_row, row = {}, 0
            for ev, pos in shoot.events:
                if ev == "out":
                    exit_row[order[pos]] = row
                    row += 1
                else:
                    row += shoot.arcs[pos][2] + 1
            return r, jac_full, exit_row

        eps = 1e-7 * span

        def evaluate(
            x: NDArray[np.float64], lam: NDArray[np.float64], arcs_: Sequence[Arc],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int], list[Arc]]:
            arcs_ = [(a[0], a[1], a[1] + eps, 0.0) if i in touch else a for i, a in enumerate(arcs_)]
            arcs_, settled = self._settle_exits(x, lam, arcs_, tf, skip=touch)
            # The start's columns are the STM's (the shooting holds x0 fixed, but its
            # Jacobian carries them). The exits are held; the Schur step below moves
            # them with the start.
            r, jac_full, exit_row = rows_at(x, lam, arcs_, True, start=vary if nv else ())
            assert jac_full is not None, "rows_at with jac=True"
            # Eliminate the settled exits: their rows hold (mu = 0), and t_out moves with
            # the other unknowns through them.
            el = sorted(i for i in settled if i in exit_row)
            e_rows = [exit_row[i] for i in el]
            e_cols = [n + 3 * i + 1 for i in el]
            # A contact's exit follows its entry, and its jump stays zero.
            for i in touch:
                jac_full[:, n + 3 * i] += jac_full[:, n + 3 * i + 1]
            touch_rows = [exit_row[i] for i in touch if i in exit_row]
            keep_rows = [j for j in range(len(r)) if j not in e_rows and j not in touch_rows]
            dropped = set(e_cols) | {n + 3 * i + 1 for i in settled if np.isnan(arcs_[i][2])} \
                | {n + 3 * i + d for i in touch for d in (1, 2)}
            free = [j for j in range(jac_full.shape[1]) if j not in dropped]
            if e_rows:
                jmt = jac_full[np.ix_(e_rows, e_cols)]
                jmf = jac_full[np.ix_(e_rows, free)]
                jkt = jac_full[np.ix_(keep_rows, e_cols)]
                jred = jac_full[np.ix_(keep_rows, free)] - jkt @ np.linalg.lstsq(jmt, jmf, rcond=None)[0]
            else:
                jred = jac_full[np.ix_(keep_rows, free)]
            return r[keep_rows], jred, free, arcs_

        scales = np.concatenate([np.full(n, s_lam)] + [[span, span, s_lam] for _ in range(m)]
                                + [self.start_scale * np.ones(nv)])
        try:
            r, jac_full, free, arcs = evaluate(x0, lam0, arcs)
        except _FAILURES as exc:
            raise RejectedError("propagation failed", str(exc)) from exc
        err = float(np.max(np.abs(r), initial=0.0))
        w = unknowns(x0, lam0, arcs)
        # Levenberg-Marquardt in the scaled unknowns: with a small damping it is the
        # minimum-norm Gauss-Newton step (more unknowns than rows), with a large one a
        # short gradient step, for corrections too large for the linearization.
        damping = 1e-6
        for _ in range(self.max_newton):
            if err < self.tol:
                break
            self._out_of_time()
            sc = scales[free]
            a_mat = np.where(np.isfinite(jac_full), jac_full, 0.0) * sc
            merit = float(r @ r)
            accepted = None
            for _ in range(16):
                if damping < 1e-9:
                    y = np.linalg.lstsq(a_mat, -r, rcond=None)[0]
                else:
                    aug = np.vstack([a_mat, np.sqrt(damping) * np.eye(a_mat.shape[1])])
                    y = np.linalg.lstsq(aug, np.concatenate([-r, np.zeros(a_mat.shape[1])]),
                                        rcond=None)[0]
                wt = w.copy()
                wt[free] += sc * y
                x_t, lam_t, arcs_t = split(wt, arcs)
                try:
                    rt, jt, free_t, arcs_t = evaluate(x_t, lam_t, arcs_t)
                except _FAILURES:
                    damping = max(damping * 10, 1e-6)
                    continue
                if float(rt @ rt) < merit:
                    accepted = (rt, jt, free_t, arcs_t, x_t, lam_t)
                    damping = max(damping / 10, 1e-12)
                    break
                damping = max(damping * 10, 1e-6)
            if self.debug:
                after = float(np.max(np.abs(accepted[0]))) if accepted is not None else float("nan")
                logger.info(f"    LM err {err:.2e} -> {after:.2e} damping {damping:.0e} rows {np.round(r, 6)}")
            if accepted is None:
                raise RejectedError("projection stalled", f"junction residual {err:.1e}")
            r, jac_full, free, arcs, x0, lam0 = accepted
            w = unknowns(x0, lam0, arcs)
            err = float(np.max(np.abs(r), initial=0.0))
        if err >= self.tol:
            raise RejectedError("projection stalled", f"junction residual {err:.1e}")
        return x0, lam0, arcs, err

    # -- violations ------------------------------------------------------------

    def _state_at(self, shoot: MultiArcShooting, seg: Segment, t: float) -> NDArray[np.float64]:
        k, p = self.kernels, self.params
        kind, aid, ta, _tb, za, flags, _ = seg
        if t <= ta:
            return za
        if kind is None:
            held = flags or {}
            arc = shoot._free_arc(ta, za, held)
            r = k.propagate(ta, za, t, p, constraint_events=False, arc=arc,
                            frozen=sorted(held), rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        else:
            assert aid is not None, "a boundary segment names its arc"
            r = k.propagate_boundary(aid, ta, za, t, p,
                                     rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        if isinstance(r, PropagationFailure):
            raise ShootingError(f"propagation failed with status {int(r.reason)}")
        return r.z

    def _violations(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], segs: Sequence[Segment],
    ) -> tuple[int, np.float64, float, float, np.float64] | None:
        """``(c, t_start, t_end, peak)`` of the earliest violated limit off its arcs, or None."""
        k = self.kernels
        tr = shoot.trajectory(v, self.n_points)
        t, g, active = tr.t, tr.g, tr.active
        tol_g = 1e-9 * np.maximum(1.0, np.max(np.abs(g), axis=0))
        found = []
        for c in range(k.N_CONSTRAINTS):
            off = ~active[:, c]
            gc = np.where(off, g[:, c], -np.inf)
            # Local peaks off the arcs, refined to their exact height.
            idx = [i for i in range(1, len(t) - 1)
                   if off[i] and gc[i] >= gc[i - 1] and gc[i] >= gc[i + 1]
                   and gc[i] > -1e-3 * max(1.0, abs(gc[i]))]
            for i in idx:
                peak, tp = self._refine_peak(shoot, segs, c, t[i - 1], t[i + 1], gc[i], t[i])
                if peak > tol_g[c]:
                    lo, hi = i, i
                    while lo > 0 and off[lo - 1] and g[lo - 1, c] > 0:
                        lo -= 1
                    while hi < len(t) - 1 and off[hi + 1] and g[hi + 1, c] > 0:
                        hi += 1
                    a, b = t[max(lo - 1, 0)], t[min(hi + 1, len(t) - 1)]
                    found.append((a, c, a, b, peak, tp))
            if off[0] and g[0, c] > tol_g[c]:
                raise RejectedError("violated at the start", k.CONSTRAINT_NAMES[c])
            if off[-1] and g[-1, c] > tol_g[c]:
                # Still violated at the end: the motion ends on an arc of c.
                lo = len(t) - 1
                while lo > 0 and off[lo - 1] and g[lo - 1, c] > 0:
                    lo -= 1
                found.append((t[max(lo - 1, 0)], c, t[max(lo - 1, 0)], np.nan, g[-1, c], t[-1]))
        if not found:
            return None
        found.sort()
        _, c, a, b, peak, tp = found[0]
        return c, a, b, peak, tp

    def _negative_multiplier(
        self,
        shoot: MultiArcShooting,
        v: NDArray[np.float64],
        arcs: Sequence[Arc],
        order: Sequence[int],
    ) -> tuple[int, np.float64] | None:
        """``(arc index, t)``: the first arc whose ``mu`` falls below zero, and where it
        crosses zero (the arc must end there), or None."""
        k, p = self.kernels, self.params
        tr = shoot.trajectory(v, self.n_points)
        worst = None
        for _pos, i in enumerate(order):
            c = arcs[i][0]
            on = np.flatnonzero(tr.active[:, c])
            if not len(on):
                continue
            ts, mus = [], []
            for j in on:
                aid = tr.arc[j]
                m_ = np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))
                ts.append(tr.t[j])
                mus.append(float(m_[list(k.arc_constraints(aid)).index(c)]))
            ts, mus = np.array(ts), np.array(mus)
            scale = max(1e-12, float(np.max(np.abs(mus))))
            neg = np.flatnonzero(mus < -1e-8 * scale)
            # Only inside the arc: the exit's own mu = 0 is not a break.
            neg = [j for j in neg if ts[j] < (arcs[i][2] if not np.isnan(arcs[i][2]) else np.inf)
                   - 1e-9 * (ts[-1] - ts[0] + 1e-300)]
            if not neg:
                continue
            j = neg[0]
            t_zero = ts[j - 1] + (ts[j] - ts[j - 1]) * mus[j - 1] / (mus[j - 1] - mus[j]) \
                if j > 0 else ts[0]
            if worst is None or t_zero < worst[1]:
                worst = (i, t_zero)
        return worst

    def _refine_peak(
        self,
        shoot: MultiArcShooting,
        segs: Sequence[Segment],
        c: int,
        ta: float,
        tb: float,
        g_mid: float,
        t_mid: float,
    ) -> tuple[float, np.float64]:
        """The largest ``g_c`` on ``[ta, tb]`` by golden section on exact states."""
        k, p = self.kernels, self.params

        def seg_of(tt: float) -> Segment:
            for s in segs:
                if s[2] <= tt <= s[3]:
                    return s
            return segs[-1]

        def g_at(tt: float) -> float:
            s = seg_of(tt)
            return float(k.constraint(tt, self._state_at(shoot, s, tt), p)[c])

        phi = (np.sqrt(5) - 1) / 2
        a, b = ta, tb
        x1, x2 = b - phi * (b - a), a + phi * (b - a)
        f1, f2 = g_at(x1), g_at(x2)
        for _ in range(40):
            if b - a < 1e-12 * max(1.0, abs(b)):
                break
            if f1 > f2:
                b, x2, f2 = x2, x1, f1
                x1 = b - phi * (b - a)
                f1 = g_at(x1)
            else:
                a, x1, f1 = x1, x2, f2
                x2 = a + phi * (b - a)
                f2 = g_at(x2)
        best = max((f1, x1), (f2, x2), (g_mid, t_mid))
        return best

    # -- generation ------------------------------------------------------------

    def on_level_set(self, x0: NDArray[np.float64], lam0: NDArray[np.float64]) -> NDArray[np.float64]:
        """``lam0`` scaled along its ray so that ``H(t0) = 0`` (free final time).

        Along ``s lam0`` the Hamiltonian ``min_u L + s lam0 . f`` is concave
        in ``s`` and starts at ``min_u L``, so there is at most one positive
        root; :class:`RejectedError` when there is none."""
        k, p = self.kernels, self.params
        lam0 = np.asarray(lam0, dtype=float)
        if not self.free_time:
            return lam0

        def ham(s: float) -> float:
            return k.hamiltonian(self.t0, np.concatenate([x0, s * lam0]), p)

        lo, hi = 0.0, 1.0
        if ham(lo) <= 0:
            raise RejectedError("no level set", "H(0) <= 0")
        while ham(hi) > 0:
            hi *= 2
            if hi > 1e8:
                raise RejectedError("no level set", "H stays positive along the ray")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if ham(mid) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-15 * hi:
                break
        return hi * lam0

    def generate(
        self, x0: NDArray[np.float64], lam0: NDArray[np.float64], tf: float | None = None,
        rng: "int | Generator | None" = None,
    ) -> Extremal:
        """The exact extremal from ``x0`` nearest the costates ``lam0``, over ``[t0, tf]``.

        ``tf`` is required when the final time is free (it is then the end of
        the motion generated) and must be omitted otherwise. Raises
        :class:`RejectedError` when the draw gives no valid extremal.
        """
        n = self.kernels.N_STATES
        x0 = np.asarray(x0, dtype=float).reshape(n)
        if self.free_time:
            if tf is None:
                raise ValueError("the final time is free: give tf")
            tf = float(tf)
        else:
            if tf is not None:
                raise ValueError("the final time is fixed by the problem")
            if self.fixed_tf is None:
                raise ValueError("the problem fixes no final time: give tf")
            tf = self.fixed_tf
        self._rng = np.random.default_rng(rng)
        self._deadline = (time.perf_counter() + self.max_seconds if self.max_seconds
                          else np.inf)
        lam0 = self.on_level_set(x0, lam0)
        return self._grow(x0, lam0, [], tf)

    def _grow(
        self,
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
    ) -> Extremal:
        """From ``(x0, lam0)`` and the arcs ``(c, t_in, t_out, pi)`` so far, the
        extremal with every violated limit made an arc (or truncated before it)."""
        k = self.kernels
        span = tf - self.t0
        tf_cap = self.t0 + self.extend * span
        valid = None                 # (x0, lam0, arcs, err, t_violation): valid up to t_violation
        for _ in range(self.max_rounds + 12):
            self._out_of_time()
            try:
                x0, lam0, arcs, err = self._project(x0, lam0, arcs, tf)
            except RejectedError:
                if valid is None or not self.truncate:
                    raise
                return self._truncated(*valid, why="projection")
            dead = [i for i, a in enumerate(arcs) if a[3] < -1e-9 * max(1.0, abs(a[3]))
                    or a[2] - a[1] < 1e-9 * span]
            if dead:
                arcs = [a for i, a in enumerate(arcs) if i not in dead]
                continue
            try:
                shoot, order = self._shooting(x0, arcs)
                _, _, v, segs = self._rows(shoot, order, x0, lam0, arcs, tf, jac=False)
                broken = self._negative_multiplier(shoot, v, arcs, order)
            except _FAILURES as exc:
                if valid is None or not self.truncate:
                    raise RejectedError("propagation failed", str(exc)) from exc
                return self._truncated(*valid, why="propagation failed")
            if broken is not None:
                # mu crosses zero inside the arc: it ends there (the free arc after is checked next).
                i, t_zero = broken
                c, t_in, _, pi = arcs[i]
                if t_zero <= t_in + 1e-6 * span:
                    arcs.pop(i)
                else:
                    arcs[i] = (c, t_in, t_zero, pi)
                continue
            try:
                hit = self._violations(shoot, v, segs)
            except _FAILURES as exc:
                if valid is None or not self.truncate:
                    raise RejectedError("propagation failed", str(exc)) from exc
                return self._truncated(*valid, why="propagation failed")
            if hit is None:
                return self._finish(x0, lam0, arcs, tf, err)
            c, a, b, peak, tp = hit
            valid = (x0, lam0, list(arcs), err, a)
            if k.CONSTRAINT_NAMES[c] in self.unsupported:
                if self.truncate:
                    return self._truncated(*valid, why="unsupported limit")
                raise RejectedError("unsupported limit", k.CONSTRAINT_NAMES[c])
            if c in self._offsets and self.regular:
                if np.isnan(b):
                    # Still rising at the end: its peak, where the arc is born, lies
                    # beyond. The duration is free, so extend the motion past it.
                    if tf < tf_cap:
                        tf = min(1.25 * tf - 0.25 * self.t0, tf_cap)
                        span = tf - self.t0
                        continue
                    if self.truncate:
                        return self._truncated(*valid, why="rising at the end")
                    raise RejectedError("violated at the end", k.CONSTRAINT_NAMES[c])
                try:
                    x0, lam0, arcs = self._birth(x0, lam0, arcs, tf, c, peak, tp, rng=self._rng)
                except RejectedError as exc:
                    if self.truncate:
                        return self._truncated(*valid, why="birth: " + exc.reason)
                    raise
                continue
            near = 1e-3 * span
            def reach(arc: Arc, tf: float = tf) -> float:
                return tf if np.isnan(arc[2]) else arc[2]
            same = [i for i, arc in enumerate(arcs)
                    if arc[0] == c and arc[1] - near <= (tf if np.isnan(b) else b)
                    and reach(arc) + near >= a]
            if same:
                i = same[0]
                cc, t_in, t_out, pi = arcs[i]
                t_out = np.nan if np.isnan(b) or np.isnan(t_out) else max(t_out, b)
                arcs[i] = (cc, min(t_in, a), t_out, pi)
            else:
                if not np.isnan(b) and b - a < 1e-6 * span:
                    a, b = tp - 1e-4 * span, tp + 1e-4 * span
                a = max(a, self.t0 + 1e-4 * span)
                if not np.isnan(b):
                    b = min(max(b, a + 1e-4 * span), tf - 1e-4 * span)
                arcs.append((c, a, b, 0.0))
            arcs.sort(key=lambda arc: arc[1])
        if valid is not None and self.truncate:
            return self._truncated(*valid, why="too many rounds")
        raise RejectedError("too many rounds", f"{len(arcs)} arcs")

    # -- anchored at a junction ----------------------------------------------------

    def _entry_rows(self, c: int, t: float, z: NDArray[np.float64], gap: bool = False) -> NDArray[np.float64]:
        """The conditions for ``(t, z)`` to be an entry onto limit ``c``: ``g = 0``,
        the arrival (tangential, or ``H`` continuous when a control may jump) and
        ``H = 0`` when the final time is free.

        With ``gap`` the arrival row is ``H(u_b) - H(u*) >= 0``, which vanishes
        exactly when the free control already rides the limit. Unlike
        ``dg/dt`` it still moves with the costates while that control is
        saturated, where ``dg/dt`` is flat."""
        k, p = self.kernels, self.params
        rows = [float(k.constraint(t, z, p)[c])]
        if self.regular and gap:
            d = float(k.boundary_hamiltonian(c, t, z, p) - k.hamiltonian(t, z, p))
            rows.append(max(d, 0.0))
        elif self.regular:
            rows.append(float(np.atleast_1d(k.constraint_rate(t, z, p))[c]))
        else:
            rows.append(float(k.hamiltonian(t, z, p) - k.boundary_hamiltonian(c, t, z, p)))
        if self.free_time:
            rows.append(float(k.hamiltonian(t, z, p)))
        return np.array(rows)

    def _limit_gradient(self, c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """``dg_c/dx`` at ``(t, z)``, exact (the tangency kernel's first row)."""
        k = self.kernels
        return np.asarray(k.tangency_first(c, t, z, self.params)[1], dtype=float)[0]

    def _rate_gradient(self, c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """``d/dz`` of ``dg_c/dt = g_x . f`` along the free flow at ``(t, z)``, exact:
        ``g_x A_x + (g_xx f)`` on the states, ``g_x A_lambda`` on the costates."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        _, n_x, n_xx, _ = k.tangency_gradient(c, t, z, p)
        if k.N_MODES:
            arc = k.initial_arc(t, z, p)
            f, a = k.rhs_arc(t, z, p, arc), k.jacobian(t, z, p, arc=arc)
        else:
            f, a = k.rhs(t, z, p), k.jacobian(t, z, p)
        gx = np.asarray(n_x, dtype=float)[0]
        out = gx @ np.asarray(a, dtype=float)[:n]
        out[:n] += np.asarray(n_xx, dtype=float)[0] @ np.asarray(f, dtype=float)[:n]
        return out

    def _entry_jacobian(self, c: int, t: float, z: NDArray[np.float64], gap: bool = False) -> NDArray[np.float64]:
        """``d/dz`` of :meth:`_entry_rows`, exact from the generated gradients."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        g = np.zeros(2 * n)
        g[:n] = self._limit_gradient(c, t, z)
        rows = [g]
        h_z = np.asarray(k.hamiltonian_gradient(t, z, p)[1], dtype=float)
        if self.regular and gap:
            d = float(k.boundary_hamiltonian(c, t, z, p) - k.hamiltonian(t, z, p))
            hbz = np.asarray(k.hamiltonian_gradient(t, z, p, boundary=c)[1], dtype=float)
            rows.append(hbz - h_z if d > 0.0 else np.zeros(2 * n))
        elif self.regular:
            rows.append(self._rate_gradient(c, t, z))
        else:
            rows.append(h_z - np.asarray(k.hamiltonian_gradient(t, z, p, boundary=c)[1],
                                         dtype=float))
        if self.free_time:
            rows.append(h_z)
        return np.array(rows)

    def _construct_anchor(self, c: int, t: float, z: NDArray[np.float64], iterations: int = 60) -> NDArray[np.float64]:
        """An entry onto limit ``c`` built in steps, for a continuous control law.

        The state is moved onto the limit; the control that rides it there (at
        the drawn costates) is the target, which must lie strictly inside its
        bounds; then costates are found whose free control *is* that target, on
        ``H = 0``. A free control that rides the limit has ``dg/dt = 0``: the
        entry is tangential. Each step is smooth with simple roots, because
        nothing is saturated."""
        k, p, n = self.kernels, self.params, self.kernels.N_STATES
        x, lam = z[:n].copy(), z[n:].copy()
        # 1. The state onto g_c = 0, the other limits held where the draw has them (pulled
        # inside if close), by Newton in the states anchor_states allows.
        movable = list(range(n) if self.anchor_states is None else self.anchor_states)
        g_draw = np.asarray(k.constraint(t, np.r_[x, lam], p), dtype=float)
        hold = np.minimum(g_draw, -0.05 * np.abs(g_draw))

        def all_rows(xx: NDArray[np.float64]) -> NDArray[np.float64]:
            g = np.asarray(k.constraint(t, np.r_[xx, lam], p), dtype=float)
            r = g - hold
            r[c] = g[c]
            return r

        def gradients(xx: NDArray[np.float64]) -> NDArray[np.float64]:
            """The rows' exact gradients in the movable states."""
            zz = np.r_[xx, lam]
            return np.array([self._limit_gradient(cc, t, zz)
                             for cc in range(k.N_CONSTRAINTS)])[:, movable]

        # A limit moved by the same combination of states as c (its opposite, for a
        # torque) cannot be held: drop the rows whose gradient is parallel to c's.
        r0 = all_rows(x)
        g_mat = gradients(x)
        gc = g_mat[c] / max(float(np.linalg.norm(g_mat[c])), 1e-300)
        keep = [j for j in range(len(r0)) if j == c or
                abs(float(g_mat[j] @ gc)) < 0.999 * max(float(np.linalg.norm(g_mat[j])), 1e-300)]

        def state_rows(xx: NDArray[np.float64]) -> NDArray[np.float64]:
            return all_rows(xx)[keep]

        r = state_rows(x)
        for _ in range(iterations):
            if np.max(np.abs(r)) < self.tol:
                break
            jac = gradients(x)[keep]
            step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            x[movable] += step
            r = state_rows(x)
        else:
            raise RejectedError("no anchor", "the state does not reach the limit")
        # 2. The riding control there is the target; it must be inside its bounds. Large
        # costates push it to them, so the draw is shrunk along its ray until it is not,
        # and until the free control is inside too: where it is saturated it does not
        # move with the costates, and step 3 could not steer it (step 3 then restores
        # H = 0).
        def inside(u: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64]) -> np.bool_:
            margin = 1e-3 * np.maximum(hi - lo, 1e-12)
            return np.all(u > lo + margin) and np.all(u < hi - margin)

        for shrink in 10.0 ** -np.arange(0, 10, 0.5):
            zz = np.r_[x, shrink * lam]
            try:
                target = np.asarray(k.boundary_control(c, t, zz, p), dtype=float)
                free = np.asarray(k.control(t, zz, p), dtype=float)
            except _FAILURES:
                continue
            lo, hi = (np.asarray(b, dtype=float) for b in k.control_bounds(t, zz, p))
            if inside(target, lo, hi) and inside(free, lo, hi):
                lam = shrink * lam
                break
        else:
            raise RejectedError("no anchor", "riding there needs a control at its bound")

        # 3. Costates whose free control is the target, on H = 0.
        def rows(lam_c: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
            zl = np.r_[x, lam_c]
            r = np.asarray(k.control(t, zl, p), dtype=float) - target
            if self.free_time:
                r = np.r_[r, k.hamiltonian(t, zl, p)]
            if bend is not None:
                r = np.r_[r, (self._curvature(c, t, zl) - bend) / bend_scale]
            return r

        def jacobian(lam_c: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
            """The rows' exact gradients in the costates: du*/dlambda, dH/dlambda and
            d(d2g/dt2)/dlambda, from the generated kernels."""
            zl = np.r_[x, lam_c]
            jac = np.asarray(k.control_gradient(t, zl, p), dtype=float)[:, n:]
            if self.free_time:
                jac = np.vstack([jac, np.asarray(k.hamiltonian_gradient(t, zl, p)[1])[n:]])
            if bend is not None:
                jac = np.vstack([jac, self._curvature(c, t, zl, grad=True)[1][n:] / bend_scale])
            return jac

        def solve(lam: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
            r = rows(lam, bend)
            for _ in range(iterations):
                if np.max(np.abs(r)) < self.tol:
                    return lam
                jac = jacobian(lam, bend)
                step = np.linalg.lstsq(jac, -r, rcond=None)[0]
                for _ in range(20):
                    rt = rows(lam + step, bend)
                    if rt @ rt < r @ r:
                        lam, r = lam + step, rt
                        break
                    step = step / 2
                else:
                    break
            raise RejectedError("no anchor", "no costates give that control on H = 0")

        bend_scale = 1.0
        lam = solve(lam)
        # 4. A peak, not a trough. With g = 0 and dg/dt = 0 the free motion meets the
        # limit from inside only if d2g/dt2 < 0; at a trough it arrives from outside.
        # The costates left free by step 3 (all but m + 1 of them) can bend it: the
        # curvature is mirrored, so the entry keeps its scale.
        bend = self._curvature(c, t, np.r_[x, lam])
        if bend >= 0:
            bend_scale = max(abs(bend), 1e-6)
            lam = solve(lam, -bend_scale)
        return np.r_[x, lam]

    @overload
    def _curvature(self, c: int, t: float, z: NDArray[np.float64], grad: Literal[False] = False) -> float: ...

    @overload
    def _curvature(
        self, c: int, t: float, z: NDArray[np.float64], grad: Literal[True],
    ) -> tuple[float, NDArray[np.float64]]: ...

    def _curvature(
        self, c: int, t: float, z: NDArray[np.float64], grad: bool = False,
    ) -> float | tuple[float, NDArray[np.float64]]:
        """``d2g/dt2`` of limit ``c`` along the free flow at ``(t, z)``, exact (the generated
        kernel: the free flow applied twice); with ``grad`` also its z-gradient. RejectedError
        where the kernel was not generated (a large problem)."""
        try:
            a, az = self.kernels.constraint_acceleration(c, t, z, self.params)
        except RuntimeError as exc:
            raise RejectedError("no anchor", f"no exact curvature for this problem: {exc}") from exc
        return (float(a), np.asarray(az, dtype=float)) if grad else float(a)

    def anchor(
        self, c: int, z: NDArray[np.float64], t: float | None = None, iterations: int = 200,
    ) -> NDArray[np.float64]:
        """``z = (x, lam)`` moved (minimum norm) onto the entry conditions of limit ``c``.

        These conditions involve one point only, so they need no integration.
        Raises :class:`RejectedError` if they cannot be met, if another limit is
        broken there, or if the free motion would not arrive from inside."""
        k, p = self.kernels, self.params
        t = self.t0 if t is None else float(t)
        z = np.asarray(z, dtype=float).copy()
        n = k.N_STATES
        built = False
        if self.regular:
            with contextlib.suppress(RejectedError):      # else project the draw itself
                z, built = self._construct_anchor(c, t, z), True
        # One scale for the states and one for the costates: per-component scales make
        # small components (often the ones the limit depends on) too dear to move.
        scale = np.r_[np.full(n, max(float(np.sqrt(np.mean(z[:n] ** 2))), 1e-3)),
                      np.full(n, max(float(np.sqrt(np.mean(z[n:] ** 2))), 1e-3))]

        def rows(zz: NDArray[np.float64], gap: bool) -> NDArray[np.float64] | None:
            try:
                r = self._entry_rows(c, t, zz, gap)
            except _FAILURES:
                return None
            return r if np.all(np.isfinite(r)) else None

        # First with the gap (it moves with saturated controls), then with dg/dt itself.
        phases = ((True, 1e-12), (False, self.tol)) if self.regular and not built else ((False, self.tol),)
        for gap, tol in phases:
            r = rows(z, gap)
            if r is None:
                raise RejectedError("no anchor", "the limit cannot be ridden at the draw")
            damping = 1e-6
            for _ in range(iterations):
                if np.max(np.abs(r)) < tol:
                    break
                jac = self._entry_jacobian(c, t, z, gap)
                a = jac * scale
                for _ in range(20):
                    aug = np.vstack([a, np.sqrt(damping) * np.eye(len(z))])
                    y = np.linalg.lstsq(aug, np.r_[-r, np.zeros(len(z))], rcond=None)[0]
                    zt = z + scale * y
                    rt = rows(zt, gap)
                    if rt is not None and rt @ rt < r @ r:
                        z, r, damping = zt, rt, max(damping / 10, 1e-12)
                        break
                    damping *= 10
                else:
                    raise RejectedError("no anchor", f"entry residual {np.max(np.abs(r)):.1e}")
            else:
                raise RejectedError("no anchor", f"entry residual {np.max(np.abs(r)):.1e}")
        g = k.constraint(t, z, p)
        others = [j for j in range(k.N_CONSTRAINTS) if j != c]
        if others and np.max(g[others]) > -1e-9:
            raise RejectedError("anchor breaks another limit")
        # The free motion must reach the limit from inside: just before, g < 0. At g = 0
        # that is dg/dt > 0, or dg/dt = 0 with d2g/dt2 < 0 (a peak), exact; where the
        # curvature is not generated (a large problem), a short integration back.
        rate = float(np.atleast_1d(k.constraint_rate(t, z, p))[c])
        scale = max(1.0, float(np.abs(z).max()))
        if abs(rate) > 1e-9 * scale:
            if rate < 0:
                raise RejectedError("anchor not reached from inside")
            return z
        try:
            curvature = float(k.constraint_acceleration(c, t, z, p)[0])
        except RuntimeError:
            h = 1e-4
            r = k.propagate(t, z, t - h, p, constraint_events=False,
                            rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
            if isinstance(r, PropagationFailure) or k.constraint(t - h, r.z, p)[c] >= 0:
                raise RejectedError("anchor not reached from inside") from None
            return z
        if not curvature < 0:
            raise RejectedError("anchor not reached from inside")
        return z

    def _start_at(
        self, c: int, za: NDArray[np.float64], before: float, fixed: Mapping[int, float], iterations: int = 60,
    ) -> NDArray[np.float64]:
        """The entry onto limit ``c`` nearest ``za`` whose motion starts on ``fixed``.

        ``fixed`` maps state indices to values at ``before`` ahead of the entry
        (a rest start: rates and accelerations zero). Entry conditions and the
        start's are solved together, minimum norm in scaled unknowns; the start's
        rows differentiate through the state transition matrix of the backward run."""
        k, p, n = self.kernels, self.params, self.kernels.N_STATES
        idx = list(fixed)
        target = np.array([fixed[i] for i in idx], dtype=float)
        t_a = self.t0 + float(before)

        def rows(z: NDArray[np.float64], jac: bool) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
            e = self._entry_rows(c, self.t0, z)
            r = k.propagate(t_a, z, self.t0, p, stm=jac, constraint_events=False,
                            rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
            if isinstance(r, PropagationFailure):
                raise ShootingError(f"propagation failed with status {int(r.reason)}")
            res = np.r_[e, r.z[idx] - target]
            if not jac:
                return res, None
            jac_full = self._entry_jacobian(c, self.t0, z)
            return res, np.vstack([jac_full, np.asarray(r.stm)[idx]])

        z = za.copy()
        scale = np.r_[np.full(n, max(float(np.sqrt(np.mean(z[:n] ** 2))), 1e-3)),
                      np.full(n, max(float(np.sqrt(np.mean(z[n:] ** 2))), 1e-3))]
        res, jac_full = rows(z, True)
        damping = 1e-8
        for _ in range(iterations):
            self._out_of_time()
            if np.max(np.abs(res)) < self.tol:
                break
            a = jac_full * scale
            for _ in range(20):
                aug = np.vstack([a, np.sqrt(damping) * np.eye(2 * n)])
                y = np.linalg.lstsq(aug, np.r_[-res, np.zeros(2 * n)], rcond=None)[0]
                try:
                    r_t, _ = rows(z + scale * y, False)
                except _FAILURES:
                    damping *= 10
                    continue
                if r_t @ r_t < res @ res:
                    z = z + scale * y
                    res, jac_full = rows(z, True)
                    damping = max(damping / 10, 1e-12)
                    break
                damping *= 10
            else:
                raise RejectedError("no start", f"residual {np.max(np.abs(res)):.1e}")
        else:
            raise RejectedError("no start", f"residual {np.max(np.abs(res)):.1e}")
        return z

    def generate_anchored(
        self,
        c: int,
        z: NDArray[np.float64],
        before: float,
        after: float,
        rng: "int | Generator | None" = None,
        start: Mapping[int, float] | None = None,
    ) -> Extremal:
        """An extremal through an entry onto limit ``c`` at ``z = (x, lam)`` (anchored first).

        From the anchor the free equations integrate backward for ``before``,
        which gives the start (cut short at the latest broken limit, so the
        start is wherever the motion can begin), and the arc and the rest of
        the motion run forward for ``after``, its jump chosen for an arc of a
        length drawn from :attr:`arc_fraction`. The entry is exact by
        construction, so the saturated controls and the out-of-reach peaks that
        stop :meth:`generate` do not arise there; later limits are handled as
        there. Requires a free final time. ``start`` maps state indices to
        values the motion must start on (for instance zero rates and
        accelerations, for a start at rest); the anchor moves to meet them."""
        if not self.free_time:
            raise NotImplementedError("anchored generation needs a free final time")
        self._rng = np.random.default_rng(rng)
        self._deadline = (time.perf_counter() + self.max_seconds if self.max_seconds
                          else np.inf)
        try:
            return self._generate_anchored(c, z, before, after, start)
        except _FAILURES as exc:      # an integration that fails or runs past max_nfev
            raise RejectedError("propagation failed", str(exc)) from exc

    def _generate_anchored(
        self, c: int, z: NDArray[np.float64], before: float, after: float, start: Mapping[int, float] | None = None,
    ) -> Extremal:
        k, p, n = self.kernels, self.params, self.kernels.N_STATES
        za = self.anchor(c, z)
        if start:
            za = self._start_at(c, za, before, start)
            if self._curvature(c, self.t0, za) >= 0:
                raise RejectedError("anchor not reached from inside")
        t_a = self.t0 + float(before)
        # Backward to the start. Events are not used: integrating backward a limit is
        # crossed the other way. Instead the stretch is sampled, and the motion starts
        # just after the last point where a limit is broken.
        eps = 1e-7 * before
        r = k.propagate(t_a, za, t_a - eps, p, constraint_events=False,
                        rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        rb = k.propagate(t_a - eps, r.z, self.t0, p, constraint_events=False,
                         rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        if isinstance(rb, PropagationFailure):
            raise RejectedError("propagation failed", f"status {int(rb.reason)}")
        ts = np.linspace(self.t0, t_a - eps, 400)
        tr = k.trajectory(self.t0, rb.z, t_a - eps, p, t_eval=ts, constraint_events=False,
                          rtol=self.options.rtol, atol=self.options.atol)
        tol_g = 1e-9 * np.maximum(1.0, np.abs(tr.g).max(axis=0))
        broken = np.flatnonzero((tr.g > tol_g).any(axis=1))
        t_start = self.t0
        if len(broken):
            lo, hi = float(ts[broken[-1]]), float(ts[min(broken[-1] + 1, len(ts) - 1)])
            for _ in range(50):                      # the last crossing, by bisection
                mid = 0.5 * (lo + hi)
                zm = k.propagate(t_a - eps, r.z, mid, p, constraint_events=False,
                                 rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev).z
                if (k.constraint(mid, zm, p) > tol_g).any():
                    lo = mid
                else:
                    hi = mid
            t_start = hi + 1e-3 * (t_a - hi)
            if start:
                raise RejectedError("violated before the anchor", "the start is fixed")
            if t_a - t_start < 1e-3 * before:
                raise RejectedError("violated just before the anchor")
            rb = k.propagate(t_a - eps, r.z, t_start, p, constraint_events=False,
                             rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        # Shift time so the motion starts at t0 (the problem does not depend on time).
        shift = t_start - self.t0
        x0, lam0 = rb.z[:n], rb.z[n:]
        t_in = t_a - shift
        tf = t_in + float(after)
        arcs = [(c, t_in, np.nan, 0.0)]
        span = tf - self.t0
        target = self._rng.uniform(*self.arc_fraction) * span
        pi = self._jump_for_length(x0, lam0, arcs, tf, 0, min(target, 0.9 * (tf - t_in)))
        arcs, _ = self._settle_exits(x0, lam0, [(c, t_in, t_in + 1e-6 * span, pi)], tf)
        # An arc that cannot be ridden at all leaves a touch: the anchor is a peak of g
        # at the limit, so the free motion through it is an extremal without the arc.
        arcs = [a for a in arcs if np.isnan(a[2]) or a[2] - a[1] > 1e-8 * span]
        ext = self._grow(x0, lam0, arcs, tf)
        # The anchored arc, if it survived the rest of the motion (later limits can close it).
        kept = [val for (kind, cc), val in zip([a for a in ext.arcs if a[0] == "enter"], ext.values, strict=True)
                if cc == c and abs(val[0] - t_in) < 1e-6 * span]
        ext.anchored = k.CONSTRAINT_NAMES[c] if kept else None
        return ext

    def _birth(
        self,
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        c: int,
        peak: float,
        tp: float,
        rng: "int | Generator | None" = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Arc]]:
        """Arcs with a new one of limit ``c``, whose free trajectory peaks above it at ``tp``.

        First the peak is brought down to the limit: with the limit raised to
        just below the peak, the contact (a touch, zero jump) is nearly
        satisfied already, and lowering the raise to zero in adaptive steps,
        projecting at each, moves the costates (and the start, if free) until
        the free trajectory peaks exactly on the limit. Then the arc: its jump
        ``pi`` (``mu`` at the entry) is free going forward, so it is chosen for
        an arc of a sampled length, and the arc ends where ``mu`` reaches zero."""
        span = tf - self.t0
        i_off = self._offsets[c]
        base = self.params.copy()
        o0 = float(peak) * (1 - 1e-4)
        arcs = sorted([*arcs, (c, tp, tp + 1e-07 * span, 0.0)], key=lambda a: a[1])
        j = next(i for i, a in enumerate(arcs) if a[0] == c and a[1] == tp)
        s, ds = 0.0, 0.05
        x_s, lam_s, arcs_s = x0, lam0, arcs
        try:
            for _ in range(self.birth_steps):
                self._out_of_time()
                f = min(s + ds, 1.0) if s > 0 else 0.0
                self.params = base.copy()
                self.params[i_off] = base[i_off] + (1 - f) * o0
                try:
                    x_t, lam_t, arcs_t, _ = self._project(x_s, lam_s, arcs_s, tf, touch={j})
                except RejectedError:
                    if s == 0.0 or ds < 1e-5:
                        raise
                    ds /= 2
                    continue
                x_s, lam_s, arcs_s = x_t, lam_t, arcs_t
                if f >= 1.0:
                    break
                s = f if f > 0 else 1e-12
                ds = min(ds * 1.5, 0.5)
            else:
                raise RejectedError("birth too slow", f"offset fraction {s:.3f}")
        finally:
            self.params = base
        rng = np.random.default_rng(rng)          # a Generator passes through
        target = rng.uniform(*self.arc_fraction) * span
        pi = self._jump_for_length(x_s, lam_s, arcs_s, tf, j, target)
        cc, t_in, _, _ = arcs_s[j]
        arcs_s[j] = (cc, t_in, t_in + 1e-6 * span, pi)
        arcs_s, _ = self._settle_exits(x_s, lam_s, arcs_s, tf)
        return x_s, lam_s, arcs_s

    def _jump_for_length(
        self,
        x: NDArray[np.float64],
        lam: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        j: int,
        target: float,
    ) -> float:
        """The jump ``pi`` of arc ``j`` that makes it last about ``target``, by bisection."""
        span = tf - self.t0
        c, t_in, _, _ = arcs[j]

        def length(pi: float) -> float | None:
            trial = list(arcs)
            trial[j] = (c, t_in, t_in + 1e-6 * span, pi)
            try:
                out, settled = self._settle_exits(x, lam, trial, tf)
            except _FAILURES:
                return None
            if j not in settled:
                return None                     # the arc cannot be ridden that long
            t_out = out[j][2]
            return float((tf - t_in) if np.isnan(t_out) else t_out - t_in)

        scale = max(1e-12, float(np.max(np.abs(lam))))
        lo, hi = 0.0, 1e-3 * scale
        ell = length(hi)
        for _ in range(60):
            if ell is None or target <= ell:
                break
            lo, hi = hi, 2 * hi
            ell = length(hi)
        if ell is None:
            hi = lo if lo > 0 else hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lm = length(mid)
            if lm is None or lm > target:
                hi = mid
            else:
                lo = mid
            if hi - lo < 1e-6 * hi:
                break
        return lo if lo > 0 else hi

    def _truncated(
        self,
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        err: float,
        t_violation: float,
        why: str = "",
    ) -> Extremal:
        """The valid extremal ``(lam0, arcs)`` ended just before its first violation.

        Nothing before ``t_violation`` changes, so its junction conditions still
        hold; an arc still ridden there stays open at the new end."""
        span = t_violation - self.t0
        if span <= 1e-6:
            raise RejectedError("violated at the start")
        tf = t_violation - 1e-6 * span
        kept = []
        for c, t_in, t_out, pi in arcs:
            if t_in >= tf:
                continue
            kept.append((c, t_in, np.nan if np.isnan(t_out) or t_out >= tf else t_out, pi))
        if not self.free_time:
            raise RejectedError("cannot truncate", "the final time is fixed")
        ext = self._finish(x0, lam0, kept, tf, err)
        ext.truncated = why or True
        return ext

    def _finish(
        self,
        x0: NDArray[np.float64],
        lam0: NDArray[np.float64],
        arcs: Sequence[Arc],
        tf: float,
        err: float,
    ) -> Extremal:
        n = self.kernels.N_STATES
        shoot, order = self._shooting(x0, arcs)
        v = self._pack(shoot, order, lam0, arcs, tf)
        _, _, segs = shoot._evaluate(v, jac=False, record=True)
        zf = segs[-1][-1].z
        cost = running_cost(r for *_, r in segs)
        entries = tuple((kind, int(c)) for kind, c in shoot.entries)
        values = tuple((arcs[i][1], arcs[i][2], arcs[i][3]) for i in order)
        ext = Extremal(x0=x0.copy(), lam0=np.asarray(lam0, float).copy(), t0=self.t0, tf=tf,
                       xf=zf[:n].copy(), lamf=zf[n:].copy(), arcs=entries, values=values,
                       cost=cost, junction_residual=err)
        checks = ext.checks = self.check(ext)
        if checks.multiplier_min < -1e-8 or checks.bound_violation > 1e-8:
            raise RejectedError("multiplier or bound", str(checks))
        return ext

    # -- checks ----------------------------------------------------------------

    def shooting_of(self, ext: Extremal) -> tuple[MultiArcShooting, NDArray[np.float64]]:
        """``(MultiArcShooting, v)`` of an extremal, on this generator's problem."""
        arcs = [(c, a, b, pi) for (c, (a, b, pi)) in
                zip([c for e, c in ext.arcs if e == "enter"], ext.values, strict=True)]
        shoot, order = self._shooting(ext.x0, sorted(arcs, key=lambda a: a[1]))
        arcs_sorted = sorted(arcs, key=lambda a: a[1])
        return shoot, self._pack(shoot, order, ext.lam0, arcs_sorted, ext.tf)

    def check(self, ext: Extremal, n_points: int | None = None) -> Checks:
        """What a solution must satisfy beyond its junction rows.

        ``violation``: the largest ``g`` off its arcs; ``multiplier_min``: the
        smallest ``mu`` on them (``>= 0``); ``pi_min``: the smallest jump
        (``>= 0``); ``bound_violation``: how far a riding control leaves its
        bounds; ``hamiltonian``: the spread of ``H`` along the motion (zero
        when the final time is free)."""
        shoot, v = self.shooting_of(ext)
        d = shoot.diagnostics(v, n_points or 401)
        mus = [lo for lo, _ in d.boundary_mu]
        pis = [float(np.min(pi)) for pi in d.boundary_pi]
        tr = shoot.trajectory(v, n_points or 401)
        k, p = self.kernels, self.params
        h = []
        for ti, zi, aid in zip(tr.t, tr.z, tr.arc, strict=True):
            h.append(k.hamiltonian(ti, zi, p) if aid < 0 else k.boundary_hamiltonian(aid, ti, zi, p))
        return Checks(violation=float(np.max(d.free_arc_violation, initial=0.0)),
                      multiplier_min=float(min(mus, default=0.0)),
                      pi_min=float(min(pis, default=0.0)),
                      bound_violation=float(max(d.boundary_bound_violation, default=0.0)),
                      hamiltonian=float(np.ptp(h)) if h else 0.0)

    def conjugate_points(
        self, ext: Extremal, n_times: int = 12,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Signs of ``det dx(t)/d(lam0, t)`` along the free arc after the last junction.

        Along an extremal family the map from the costates (on ``H = 0``,
        with ``t`` when the final time is free) to the state reached is
        nonsingular until a conjugate point, where its determinant changes
        sign: past it the extremal is no longer even locally optimal. The
        junction conditions are held (the family keeps the structure).
        Returns ``(times, signs)``; a valid sample has one sign throughout.
        """
        n = self.kernels.N_STATES
        if not self.free_time:
            raise NotImplementedError("conjugate points are checked for a free final time")
        if not self.regular:
            # With a bang-bang control the state reached does not move with lam0 until a
            # switch moves: the determinant is zero there, and the test needs another form.
            raise NotImplementedError("conjugate points are checked when H is regular")
        enters = [c for e, c in ext.arcs if e == "enter"]
        arcs = sorted([(c, a, b, pi) for c, (a, b, pi) in zip(enters, ext.values, strict=True)],
                      key=lambda a: a[1])
        if any(np.isnan(a[2]) for a in arcs):
            return np.zeros(0), np.zeros(0)      # it ends on an arc: no free arc after it
        start = max([a[2] for a in arcs], default=self.t0)
        times = np.linspace(start + (ext.tf - start) / n_times, ext.tf, n_times)
        signs = []
        for t in times:
            shoot, order = self._shooting(ext.x0, arcs)
            _res, jrows, v, _ = self._rows(shoot, order, ext.x0, ext.lam0, arcs, t)
            assert jrows is not None, "the rows' Jacobian, with jac=True"
            _, jac = shoot.residual_jacobian(v)
            # dx(t)/dv: the terminal state rows of the residual are x(tf) - x_f.
            cols = shoot.n_free + np.arange(n)
            dx = np.zeros((n, n + 3 * len(arcs)))
            dx[:, :n] = jac[:n, cols]
            for pos, i in enumerate(order):
                dx[:, self._arc_columns(n, i, arcs[i])] = jac[:n, shoot._arc_slices[pos]]
            null = _null_space(jrows) if jrows.shape[0] else np.eye(jrows.shape[1])
            m = dx @ null
            if self.free_time:
                zt = shoot._evaluate(v, jac=False)[2][-1][-1]
                m = np.hstack([m, zt.dz_dt1[:n, None]])
            sign, _ = np.linalg.slogdet(m) if m.shape[0] == m.shape[1] else (np.nan, 0)
            signs.append(sign)
        return times, np.array(signs)


def _null_space(a: NDArray[np.float64], rtol: float = 1e-10) -> NDArray[np.float64]:
    _u, s, vt = np.linalg.svd(a)
    rank = int(np.sum(s > rtol * max(s[0], 1e-300))) if len(s) else 0
    return vt[rank:].T
