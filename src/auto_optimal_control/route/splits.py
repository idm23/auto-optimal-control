"""Splitting an arc where its multiplier rises."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcValues
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, rises
from auto_optimal_control.route.results import Structure

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Limits, Solver


def split_rising_order2(
    solver: "Solver",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[ArcValues],
    i: int,
    t_lo: float,
    t_hi: float,
    mu_lo: float,
    mu_hi: float,
    at_entry: bool,
    at_exit: bool,
    t_on: NDArray[np.float64],
    mu_on: NDArray[np.float64],
    duration: float,
    dmu_on: NDArray[np.float64],
) -> list[Structure] | None:
    """Rule R36: R5's split of an order-2 arc where its multiplier rises (Lemma H2).

    The entry jump of an order-2 arc is ``(pi_1, pi_2)`` with ``pi_2 = mu(t_in+)`` and
    ``pi_1 = nu_in - mu'(t_in+)``. The first piece keeps the arc's jump; the second
    enters with ``(-mu'(t), mu(t))`` at its entry ``t``, the jump that continues the
    arc's costate there (no atom), which Newton then corrects. A rise from the entry
    (to the exit) trims the arc instead, as R18; the gaps are the plain ones, a little
    wider and narrower than the rise, and R34's, wider by half and twice.

    Parameters
    ----------
    solver : Solver
        The solver.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[ArcValues]
        The values of each arc.
    i : int
        Index of the arc.
    t_lo : float
        Time the rise starts.
    t_hi : float
        Time it ends.
    mu_lo : float
        The multiplier at its start.
    mu_hi : float
        The multiplier at its end.
    at_entry : bool
        Whether the rise starts at the arc's entry.
    at_exit : bool
        Whether it ends at the arc's exit.
    t_on : NDArray[np.float64]
        Times of the arc's samples.
    mu_on : NDArray[np.float64]
        The multiplier there.
    duration : float
        The motion's duration.
    dmu_on : NDArray[np.float64]
        The multiplier's rate there.

    Returns
    -------
    list[Structure] | None
        The structures, or ``None``.
    """
    a_, b_, pi = values[i]
    a, b = float(a_), float(b_)
    solver.diagnostics.fired("R36")
    solver.log.detail(f"    {solver.family.kr.CONSTRAINT_NAMES[arcs[i][1]]}: multiplier rises on "
                      f"[{t_lo:.5f}, {t_hi:.5f}] (Lemma H2): split the order-2 arc")
    # The trajectory samples each junction from both sides, so a time can repeat: mu
    # and its exact rate mu' (``dmu_on``) are taken on the distinct times (the last
    # value at each).
    t_u, last = np.unique(np.asarray(t_on, float)[::-1], return_index=True)
    mu_u = np.asarray(mu_on, float)[::-1][last]
    dmu = np.asarray(dmu_on, float)[::-1][last]
    pi_first = np.atleast_1d(np.asarray(pi, float)).copy()

    def entering(t: float) -> NDArray[np.float64]:
        return np.array([-float(np.interp(t, t_u, dmu)), float(np.interp(t, t_u, mu_u))])

    out_a = [*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]]
    out: list[Structure] = []
    w = t_hi - t_lo
    # A rise that starts (ends) within a tenth of its stretch of the entry (exit) is
    # at it: the piece it would leave is no arc. The rise is often bounded by another
    # limit's junction, so the new junction is offered a little past it, then half
    # and twice the stretch past (as R34), never on it (Lemma D).
    piece = 1e-4 * duration
    at_entry = at_entry or t_lo - a < max(0.1 * w, piece)
    at_exit = at_exit or b - t_hi < max(0.1 * w, piece)
    for f in (0.02, 0.5, 2.0):
        if at_entry and t_hi + f * w < b - piece:
            t_e = t_hi + f * w
            out.append((list(arcs), [*values[:i], (t_e, b, entering(t_e)), *values[i + 1:]]))
        if at_exit and t_lo - f * w > a + piece:
            out.append((list(arcs), [*values[:i], (a, t_lo - f * w, pi_first.copy()), *values[i + 1:]]))
    if not (at_entry or at_exit):
        for f in (0.02, -0.02, 0.5, 2.0):
            lo, hi = t_lo - f * w, t_hi + f * w
            if lo > a + piece and hi < b - piece and hi - lo > 1e-6 * duration:
                mu_hi_ = float(np.interp(hi, t_on, mu_on))
                for p2 in (entering(hi), np.array([0.0, mu_hi_]),
                           np.array([float(pi_first[0]), mu_hi_])):
                    out.append((out_a, [*values[:i], (a, lo, pi_first.copy()), (hi, b, p2), *values[i + 1:]]))
        # The arc may not come back after the rise (or not have been there before
        # it): the piece before the rise alone, then the piece after it alone.
        for f in (0.02, 0.5, 2.0):
            if t_lo - f * w > a + piece:
                out.append((list(arcs), [*values[:i], (a, t_lo - f * w, pi_first.copy()), *values[i + 1:]]))
        for f in (0.02, 0.5, 2.0):
            if t_hi + f * w < b - piece:
                t_e = t_hi + f * w
                out.append((list(arcs), [*values[:i], (t_e, b, entering(t_e)), *values[i + 1:]]))
    return out or None


def jump_splits(
    limits: "Limits", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int=4001,
) -> list[Structure] | None:
    """Rule R103: where an order-1 arc's multiplier jumps up at one instant (another
    limit's junction), the structures that take the limit off there: a short gap
    about the jump (three widths), the arc ending at it (a hand-over) and the arc
    starting at it. The pieces' jumps continue the multiplier (as R5's: the first
    leaves with mu = 0, the second enters with the multiplier after the jump). A list
    of ``(arcs, values)``, or None.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 4001
        Number of samples.

    Returns
    -------
    list[Structure] | None
        The structures, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting):
        return None
    k, p = shoot.kernels, shoot.params
    arcs, values = arc_values.arcs_of(shoot, v)
    tr = shoot.trajectory(v, n_points)
    duration = shoot.unpack(v)[3] - shoot.t0
    best = None
    for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
        if kind != "boundary" or limits.CONSTRAINT_ORDERS[c] != 1:
            continue
        on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
        if len(on) < 3:
            continue
        mu = []
        for j in on:
            aid = int(tr.arc[j])
            col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(aid)).index(c)
            mu.append(float(np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))[col]))
        mu = np.asarray(mu)
        jumps = np.diff(mu)
        j = int(np.argmax(jumps))
        if not jumps[j] > 1e-6 * max(1.0, float(np.abs(mu).max())):
            continue
        if best is None or jumps[j] > best[0]:
            best = (jumps[j], i, float(tr.t[on[j + 1]]), mu[j], mu[j + 1])
    if best is None:
        return None
    _, i, t_j, mu_lo, mu_hi = best
    a, b, pi = values[i]
    b_end = b if np.isfinite(b) else shoot.unpack(v)[3]    # an arc open to the end
    pi1 = np.atleast_1d(np.asarray(pi, float)).copy()
    pi1[0] -= mu_lo
    pi2 = np.atleast_1d(np.asarray(mu_hi, float))
    out = []
    for w in (1e-3 * duration, 3e-3 * duration, 1e-2 * duration):
        if a < t_j - w and t_j + w < b_end:
            out.append(([*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]],
                        [*values[:i], (a, t_j - w, pi1), (t_j + w, b, pi2), *values[i + 1:]]))
    if a < t_j:
        out.append((arcs, [*values[:i], (a, t_j, pi1), *values[i + 1:]]))
    if t_j < b_end:
        out.append((arcs, [*values[:i], (t_j, b, pi2), *values[i + 1:]]))
    return out or None


def split_rising(
    solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int = 801,
) -> list[Structure] | None:
    """Structures with an order-1 boundary arc split where its multiplier rises.

    On an order-1 arc ``mu(t) = int_t^{t_out} d eta`` with ``eta >= 0`` (Lemma H of
    ``docs/notes/structure_certificates.md``, which holds for each limit separately
    while others are active too). Where ``mu`` rises, ``eta < 0``: the limit must
    leave there. The arc becomes two, with the gap over the stretch of the largest
    rise (running minimum to maximum); the second arc's entry jump is ``mu`` where it
    starts. A list of ``(arcs, values)``, or ``None`` if no arc rises.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 801
        Number of samples.

    Returns
    -------
    list[Structure] | None
        The structures, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting):
        return None
    k, p = shoot.kernels, shoot.params
    arcs, values = arc_values.arcs_of(shoot, v)
    tr = shoot.trajectory(v, n_points)
    duration = shoot.unpack(v)[3] - shoot.t0
    best = None
    best_abs = None
    orders = (1, 2) if solver.settings.order2_rise else (1,)
    for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
        if kind != "boundary" or solver.family.kr.CONSTRAINT_ORDERS[c] not in orders:
            continue
        on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
        if len(on) < 3:
            continue
        mu = []
        for j in on:
            aid = tr.arc[j]
            m_ = k.boundary_multiplier(aid, tr.t[j], tr.z[j], p)
            mu.append(float(np.atleast_1d(m_)[0]) if aid < k.N_CONSTRAINTS
                      else float(np.atleast_1d(m_)[list(k.arc_constraints(aid)).index(c)]))
        mu = np.asarray(mu)
        run_min = np.minimum.accumulate(mu)
        rise = mu - run_min
        j_hi = int(np.argmax(rise))
        if rise[j_hi] <= 1e-6 * max(1.0, float(np.abs(mu).max())):
            continue
        j_lo = int(np.flatnonzero(mu[:j_hi + 1] == run_min[j_hi])[-1])
        t_lo, t_hi = float(tr.t[on[j_lo]]), float(tr.t[on[j_hi]])
        score = rise[j_hi]
        if solver.settings.relative_rise:
            score = rise[j_hi] / max(float(np.abs(mu).max()), 1e-300)
        if t_hi - t_lo < 1e-6 * duration:
            continue
        if best_abs is None or rise[j_hi] > best_abs[0]:
            best_abs = (rise[j_hi], i)
        if best is not None and score <= best[0]:
            continue
        best = (score, i, t_lo, t_hi, mu[j_lo], mu[j_hi], j_lo == 0, j_hi == len(on) - 1,
                tr.t[on], mu, on)
    if best is None:
        return None
    _, i, t_lo, t_hi, mu_lo, mu_hi, at_entry, at_exit, t_on, mu_on, on_idx = best
    if best_abs is not None and best_abs[1] != i:
        # Rule R33 chose another arc than the largest absolute rise.
        solver.diagnostics.fired("R33")
    solver.memory.split_limit = arcs[i][1]
    a, b, pi = values[i]
    if solver.family.kr.CONSTRAINT_ORDERS[arcs[i][1]] == 2:
        # dmu/dt at the samples, exact: the multiplier's generated gradient on the arc's
        # flow (boundary_multiplier_rate_batch), for the second piece's jump.
        c_r = arcs[i][1]
        idx = np.asarray(on_idx)
        dmu_on = np.empty(len(idx))
        ids = tr.arc[idx]
        for aid in np.unique(ids):
            sel = ids == aid
            col = (0 if aid < k.N_CONSTRAINTS
                   else list(k.arc_constraints(int(aid))).index(c_r))
            dmu_on[sel] = k.boundary_multiplier_rate_batch(
                int(aid), tr.t[idx[sel]], tr.z[idx[sel]], p)[:, col]
        return split_rising_order2(solver, arcs, values, i, t_lo, t_hi, mu_lo, mu_hi,
                                   at_entry, at_exit, t_on, mu_on, duration, dmu_on)
    solver.diagnostics.fired("R5")
    solver.log.detail(f"    {solver.family.kr.CONSTRAINT_NAMES[arcs[i][1]]}: multiplier rises on "
                      f"[{t_lo:.5f}, {t_hi:.5f}] (eta < 0): split the arc")
    out_a = [*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]]
    # The first piece must leave with mu = 0: mu_new = mu - mu(t_lo) on it, so its
    # entry jump falls by mu(t_lo). The second enters with mu(t_hi).
    pi1 = np.atleast_1d(np.asarray(pi, float)).copy()
    pi1[0] -= mu_lo
    pi2 = np.atleast_1d(np.asarray(mu_hi, float))
    # The rise is often exactly another limit's arc (its junctions bound it): a gap
    # on those junctions would make events coincide (Lemma D), so the gap is
    # offered a little wider, then a little narrower.
    d = 0.02 * (t_hi - t_lo)
    out = []
    if solver.settings.trim_rising and (at_entry or at_exit):
        # Rule R18: mu on an arc is at most its entry value (Lemma H), so a rise that
        # starts at the entry (ends at the exit) is a stretch the arc must not cover;
        # the split would leave a piece of zero width there, and the trimmed arc is
        # the structure it tends to. It is offered first.
        solver.diagnostics.fired("R18")
        lo_t, hi_t = (t_hi, b) if at_entry else (a, t_lo)
        pi_t = pi2 if at_entry else pi1
        if hi_t - lo_t > 1e-6 * duration:
            out.append((arcs, [*values[:i], (lo_t, hi_t, pi_t), *values[i + 1:]]))
    if solver.settings.exit_before_saturation:
        t_s = rises.own_saturation(shoot, tr, on_idx, arcs[i][1], t_lo)
        if t_s is not None and t_s - a > 1e-6 * duration:
            # Rule R29 (Lemma U): the rise starts where the limit's own control joins
            # the held set, so the piece leaves just before that moment: a gap from
            # there to the rise's end, or, for a rise to the exit, a trim.
            solver.diagnostics.fired("R29")
            t_e = t_s - 0.02 * (t_s - a)
            p1 = np.atleast_1d(np.asarray(pi, float)).copy()
            p1[0] -= float(np.interp(t_e, t_on, mu_on))
            if at_exit or not t_hi + d < b:
                out.insert(0, (arcs, [*values[:i], (a, t_e, p1), *values[i + 1:]]))
            else:
                out.insert(0, (out_a, [*values[:i], (a, t_e, p1), (t_hi + d, b, pi2), *values[i + 1:]]))
    if solver.settings.split_normal_form:
        c_split = arcs[i][1]
        on_idx = np.asarray(on_idx)
        eta_on = np.empty(len(on_idx))
        ids = tr.arc[on_idx]
        for aid in np.unique(ids):
            sel = ids == aid
            col = (0 if aid < k.N_CONSTRAINTS
                   else list(k.arc_constraints(int(aid))).index(c_split))
            eta_on[sel] = -k.boundary_multiplier_rate_batch(
                int(aid), tr.t[on_idx[sel]], tr.z[on_idx[sel]], p)[:, col]
        gap = split_gap(t_on, mu_on, rises.split_weights(shoot, tr, on_idx, c_split),
                        eta=eta_on)
        if gap is not None and a < gap[0] < gap[1] < b:
            # Rule R27: the gap of Lemma E3's moment conditions, offered first.
            solver.diagnostics.fired("R27")
            lo, hi, level = gap
            p1 = np.atleast_1d(np.asarray(pi, float)).copy()
            p1[0] -= level
            p2 = np.atleast_1d(level)
            out.append((out_a, [*values[:i], (a, lo, p1), (hi, b, p2), *values[i + 1:]]))
    for lo, hi in ((t_lo - d, t_hi + d), (t_lo + d, t_hi - d)):
        if not (lo > a and hi < b):
            continue
        out.append((out_a, [*values[:i], (a, lo, pi1), (hi, b, pi2), *values[i + 1:]]))
    if solver.settings.wide_gaps:
        # Rule R34: the same split seeded by continuity (the first piece keeps the
        # arc's entry jump, so the seed is the current solution up to the gap),
        # with the gap wider than the rise.
        w = t_hi - t_lo
        for f in (0.5, 2.0):
            lo, hi = t_lo - f * w, t_hi + f * w
            if lo > a and hi < b:
                solver.diagnostics.fired("R34")
                out.append((out_a, [*values[:i], (a, lo, np.atleast_1d(np.asarray(pi, float)).copy()), (hi, b, pi2),
                                    *values[i + 1:]]))
    return out or None


def split_gap(
    t: NDArray[np.float64],
    mu: NDArray[np.float64],
    d: NDArray[np.float64] | None = None,
    *,
    eta: NDArray[np.float64],
) -> tuple[float, float, float] | None:
    """Rule R27: the free gap of a split (Lemma E3), ``(a, b, level)`` or None.

    ``mu`` is the arc's multiplier at the times ``t``, and ``eta`` its density
    ``-dmu/dt`` there (exact, from the multiplier's gradient). Released on ``[a, b]``,
    the limit moves at ``dg/dt = D (mu - mu(a))`` to leading order, and it must
    return to its level tangentially. So the gap's ends satisfy:
    - ``mu(a) = mu(b)``, the level;
    - ``int_a^b D (mu - mu(a)) = 0``.
    The gap straddles the stretch where ``mu`` rises (``eta < 0``). The level is
    found by bisection between ``mu``'s values at the stretch's ends.
    - For a quadratic dip of ``eta`` and constant ``D``, the gap is centred on
      the minimum, with ``h^2 = -6 eta_min / eta''``.
    - Where ``eta`` is negative on one window of a held set (Lemma P), the gap
      is that window, slightly widened.

    Parameters
    ----------
    t : NDArray[np.float64]
        The times.
    mu : NDArray[np.float64]
        The arc's multiplier there.
    d : NDArray[np.float64] | None, default None
        How fast the limit moves per unit of multiplier (default: one).
    eta : NDArray[np.float64]
        The multiplier's density there.

    Returns
    -------
    tuple[float, float, float] | None
        The gap's ends and the level, or ``None``.
    """
    t, mu = np.asarray(t, float), np.asarray(mu, float)
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, mu = t[keep], mu[keep]
    d = np.ones_like(t) if d is None else np.asarray(d, float)[keep]
    if len(t) < 5:
        return None
    eta = np.asarray(eta, float)[keep]
    j = int(np.argmin(eta))
    if not eta[j] < 0:
        return None
    r1, r2 = j, j
    while r1 > 0 and eta[r1 - 1] < 0:
        r1 -= 1
    while r2 < len(t) - 1 and eta[r2 + 1] < 0:
        r2 += 1

    def ends(level: float) -> tuple[int, int, float, float] | None:
        a = r1
        while a > 0 and mu[a] < level:
            a -= 1
        b = r2
        while b < len(t) - 1 and mu[b] > level:
            b += 1
        if mu[a] < level or mu[b] > level or a == 0 or b == len(t) - 1:
            return None        # the gap would reach the arc's end: R18's trim
        ta = float(np.interp(level, [mu[a + 1], mu[a]], [t[a + 1], t[a]]))
        tb = float(np.interp(level, [mu[b], mu[b - 1]], [t[b], t[b - 1]]))
        return a, b, ta, tb

    def moment(level: float) -> float | None:
        e = ends(level)
        if e is None:
            return None
        a, b, ta, tb = e
        tt = np.concatenate([[ta], t[a + 1:b], [tb]])
        ff = np.concatenate([[0.0], d[a + 1:b] * (mu[a + 1:b] - level), [0.0]])
        return float(np.sum(0.5 * (ff[1:] + ff[:-1]) * np.diff(tt)))

    lo, hi = mu[r1], mu[r2]
    span = hi - lo
    if not span > 0:
        return None
    lo, hi = lo + 1e-9 * span, hi - 1e-9 * span
    f_lo, f_hi = moment(lo), moment(hi)
    if f_lo is None or f_hi is None or not f_lo > 0 > f_hi:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = moment(mid)
        if f is None:
            return None
        lo, hi = (mid, hi) if f > 0 else (lo, mid)
    level = 0.5 * (lo + hi)
    e = ends(level)
    if e is None:
        return None
    _, _, ta, tb = e
    return ta, tb, float(level)
