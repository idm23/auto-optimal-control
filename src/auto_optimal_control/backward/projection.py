"""Newton projection of a structure's unknowns onto its rows."""

import logging
from collections.abc import Collection, Container, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Segment, ShootingError
from auto_optimal_control.backward.records import FAILURES, Arc, RejectedError
from auto_optimal_control.kernels.kernel_types import ArcPropagation

if TYPE_CHECKING:
    from auto_optimal_control.generation import ExtremalGenerator

logger = logging.getLogger(__name__)




def shooting(
    self: "ExtremalGenerator", x0: NDArray[np.float64], arcs: Sequence[Arc],
) -> tuple[MultiArcShooting, list[int]]:
    """``MultiArcShooting`` for arcs ``[(c, t_in, t_out, pi), ...]`` and the order of their events.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.

    Returns
    -------
    tuple[MultiArcShooting, list[int]]
        The shooting problem, and the arcs' order in it.
    """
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


def pack(
    self: "ExtremalGenerator",
    shoot: MultiArcShooting,
    order: Sequence[int],
    lam0: NDArray[np.float64],
    arcs: Sequence[Arc],
    tf: float,
) -> NDArray[np.float64]:
    """The shooting problem's unknowns from the costates and the arcs.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    order : Sequence[int]
        The arcs' order in the shooting problem.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.

    Returns
    -------
    NDArray[np.float64]
        The unknowns.
    """
    base = shoot.pack(lam0, None, tf if self.free_time else None)
    values = [(arcs[i][1], arcs[i][2], [arcs[i][3]]) for i in order]
    return shoot.pack_arcs(base, values)


def rows(
    self: "ExtremalGenerator",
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
    then in the start states ``start`` (exact: the STM carries their columns).

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    order : Sequence[int]
        The arcs' order in the shooting problem.
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    jac : bool, default True
        Compute the Jacobian too.
    start : Sequence[int], default ()
        Indices of the start states it includes.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64], list[Segment]]
        The rows, their Jacobian, the unknowns and the segments.
    """
    k, n = self.kernels, self.kernels.N_STATES
    v = self._pack(shoot, order, lam0, arcs, tf)
    if jac:
        at = shoot.linearize(v, start_states=[int(i) for i in start])
        evaluation, jac_full = at.evaluation, at.jacobian
    else:
        evaluation, jac_full = shoot.evaluate(v), None
    res = evaluation.residual
    nb = len(shoot.residual_rows)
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
            jw[:, self._arc_columns(n, i, arcs[i])] = jac_full[nb:, shoot.layout.slices[pos]]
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
    return np.asarray(rows, dtype=float), jac_rows, v, evaluation.segments


def arc_columns(n: int, i: int, arc: tuple[int, float, float, float]) -> list[int]:
    """Columns of arc ``i`` among ``(lam0, per arc t_in, t_out, pi)``; no ``t_out`` if open.

    Parameters
    ----------
    n : int
        Number of states.
    i : int
        Index of the arc.
    arc : tuple[int, float, float, float]
        The arc.

    Returns
    -------
    list[int]
        The columns.
    """
    base = n + 3 * i
    return [base, base + 2] if np.isnan(arc[2]) else [base, base + 1, base + 2]


def settle_exits(
    self: "ExtremalGenerator",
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
    Returns ``(arcs, settled)``: the arcs, and the indices whose exit was set.

    Parameters
    ----------
    x : NDArray[np.float64]
        The start.
    lam : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    skip : Container[int], default ()
        Arcs to leave as they are.

    Returns
    -------
    tuple[list[Arc], set[int]]
        The arcs, and the indices whose exit was set.
    """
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
                z_next = r.z if isinstance(r, ArcPropagation) else None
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
                        ok = isinstance(rm, ArcPropagation) and np.isfinite(mu_at(mid, rm.z))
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


def project(
    self: "ExtremalGenerator",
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
    Returns ``(x0, lam0, arcs, residual)``.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    touch : Collection[int], default ()
        Arcs that are contacts.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], list[tuple[int, float, float, float]], float]
        The start, the costates, the arcs and the residual.
    """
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
    except FAILURES as exc:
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
            except FAILURES:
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
