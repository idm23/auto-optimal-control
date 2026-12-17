"""Bringing a violated limit into the structure."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, sampling, structures, touches
from auto_optimal_control.route.results import Born, Structure

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Solver


def activate(
    solver: "Solver",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    violations: Sequence[tuple[int, float, float, float]],
) -> list[Structure]:
    """Structures that bring the violated limits in, most likely first.

    A violation away from the limit's arcs becomes a newborn touch point
    (order 2; always for order 3 or more, which has no arcs) or a short
    boundary arc (order 1), with zero jump. A
    violation beside arcs of the same limit widens them into one
    boundary arc that covers it: a boundary arc widens, a touch point
    grows into a boundary arc (its jump kept as the first ``pi``), and
    neighbouring arcs with the violation between them merge. A touch
    point violated on both sides may instead split into two touch points
    that share its jump; that structure is offered second. Returns a list
    of ``(arcs, values)``.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    violations : Sequence[tuple[int, float, float, float]]
        The limit, the start, the end and the peak of each violation.

    Returns
    -------
    list[Structure]
        The structures with their values.
    """
    kr = solver.family.kr
    arcs, values = arc_values.arcs_of(shoot, v)
    duration = shoot.unpack(v)[3] - shoot.t0
    near = 0.05 * duration
    t_start = shoot.t0

    def on_limit(c: int, which: int) -> bool:
        return structures.on_limit(shoot, v, c, which)

    def span(i: int) -> tuple[float, float]:
        kind, val = arcs[i][0], values[i]
        return (float(val[0]), float(val[0])) if kind == "touch" else (float(val[0]), float(val[1]))

    groups, born = [], []              # groups: [set of arc indices, [(a, b), ...]]
    touch_born = {}                    # R20: index in born -> the birth as a touch
    split_off = solver.settings.separate_births
    samples = sampling.free_samples(solver, shoot, v) if split_off else []

    def separated(c: int, lo: float, hi: float) -> bool:
        """Rule R26: the limit is strictly below its level somewhere in the free
        time between ``lo`` and ``hi``, so a violation there is its own peak."""
        if not hi > lo:
            return False
        gs = [g[(t > lo) & (t < hi), c] for t, g, active in samples if c not in active]
        gs = [x for x in gs if len(x)]
        if not gs:
            return False
        reach = max(float(np.abs(g[:, c]).max()) for t, g, active in samples if c not in active)
        return float(min(x.min() for x in gs)) < -1e-6 * max(reach, 1e-300)

    for c, a, b, _ in violations:
        hits = {i for i, (_, cc) in enumerate(arcs)
                if cc == c and a - near <= span(i)[1] and b + near >= span(i)[0]}
        if split_off:
            # Lemma E (event E1): a violation is a birth unless the limit stays at its
            # level between it and the arc; only then does the arc widen over it.
            kept = {i for i in hits
                    if not (separated(c, span(i)[1], a) or separated(c, b, span(i)[0]))}
            if kept != hits:
                solver.diagnostics.fired("R26")
            hits = kept
        q = kr.CONSTRAINT_ORDERS[c]
        if q == 1 and not hits:
            # On the limit at an end of the motion: the arc reaches that end.
            if a <= t_start + near and on_limit(c, 0):
                born.append((("boundary", c), (-np.inf, b, np.zeros(1))))
                continue
            if b >= t_start + duration - near and on_limit(c, -1):
                born.append((("boundary", c), (a, np.inf, np.zeros(1))))
                continue
        if q >= 3:
            # Order 3 or more: touch points only (no boundary arcs with a smooth
            # control law; Jacobson, Lele & Speyer 1971), so each violation is one more.
            born.append((("touch", c), (0.5 * (a + b), 0.0)))
            continue
        if not hits:
            if q == 2:
                born.append((("touch", c), (0.5 * (a + b), 0.0)))
            else:
                w = max(b - a, 1e-3 * duration) / 2
                mid = 0.5 * (a + b)
                lo, hi = mid - w, mid + w
                t_edge = (corner_peak(shoot, v, c, lo, hi, rel=solver.settings.corner_rel)
                          if solver.settings.corner_touches else None)
                if t_edge is not None:
                    # Lemma L: a peak on the edge is born as a touch point, not an arc.
                    solver.diagnostics.fired("R12")
                    born.append((("touch", c), (t_edge, 0.0)))
                    continue
                if solver.settings.holdable_births:
                    lo, hi = holdable(solver, shoot, v, c, lo, hi)
                born.append((("boundary", c), (lo, hi, np.zeros(q))))
                if solver.settings.collapsed_touches:
                    touch_born[len(born) - 1] = (("touch", c), (structures.peak_time(solver, shoot, v, c, a, b), 0.0))
            continue
        for g in groups:
            if g[0] & hits:
                g[0] |= hits
                g[1].append((a, b))
                break
        else:
            groups.append([set(hits), [(a, b)]])

    def overlap(lo: float, hi: float) -> tuple[float, float] | None:
        """The span of the arc this one overlaps most, or None."""
        spans = [span(i) for i, (kind, _) in enumerate(arcs) if kind == "boundary"]
        best = max(spans, key=lambda y: min(hi, y[1]) - max(lo, y[0]), default=None)
        return best if best and min(hi, best[1]) > max(lo, best[0]) else None

    def placed(entry_in: bool, exit_in: bool) -> list[Born]:
        """The newborn arcs with their ends moved inside the arc they overlap."""
        out = []
        for entry, val in born:
            other = overlap(val[0], val[1]) if entry[0] == "boundary" else None
            if other is None:
                out.append((entry, val))
                continue
            inset = 1e-3 * min(other[1] - other[0], duration)
            lo = max(val[0], other[0] + inset) if entry_in else val[0]
            hi = min(val[1], other[1] - inset) if exit_in else val[1]
            out.append((entry, (lo, hi, val[2])))
        return out

    def build(split: bool, newborn: Sequence[Born] | None = None, narrow: bool = False) -> Structure:
        replaced = {}                  # arc index -> what stands in its place
        for idx, spans in groups:
            lo_i = min(idx)
            (kind, c), val = arcs[lo_i], values[lo_i]
            for i in idx:
                replaced[i] = []
            if split and len(idx) == 1 and kind == "touch":
                tc, nu = val
                left = [s_ for s_ in spans if s_[1] <= tc + 1e-12 * duration]
                right = [s_ for s_ in spans if s_[0] >= tc - 1e-12 * duration]
                if left and right:
                    ta = 0.5 * (min(x for x, _ in left) + tc)
                    tb = 0.5 * (tc + max(y for _, y in right))
                    replaced[lo_i] = [(("touch", c), (ta, 0.5 * nu)),
                                      (("touch", c), (tb, 0.5 * nu))]
                    continue
            # The merged arc's entry jump carries the jumps of all it absorbs. Only
            # this limit's arcs go: another limit's arc may lie between them.
            pi = np.zeros(kr.CONSTRAINT_ORDERS[c])
            for i in idx:
                if arcs[i][0] == "touch":
                    pi[0] += values[i][1]
                else:
                    pi += np.asarray(values[i][2], dtype=float)
            lo = min([span(i)[0] for i in idx] + [x for x, _ in spans])
            hi = max([span(i)[1] for i in idx] + [y for _, y in spans])
            if narrow and len(idx) == 1 and kind == "touch":
                # A touch point becomes a short arc about its time: at order 2 the
                # arc born is much shorter than the stretch first violated.
                tc = val[0]
                w = 0.1 * max(min(tc - lo, hi - tc), 1e-6 * duration)
                lo, hi = tc - w, tc + w
            replaced[lo_i] = [(("boundary", c), (lo, hi, pi))]
        out = []
        for i, item in enumerate(zip(arcs, values, strict=True)):
            out += replaced.get(i, [item])
        out += list(born if newborn is None else newborn)
        out.sort(key=lambda w: float(w[1][0]))
        return [a for a, _ in out], [w for _, w in out]

    # A limit that comes into play while another is ridden may enter and
    # leave during that arc, or cross either end. The events' order is
    # fixed in a solve, and a guess in the wrong order does not converge;
    # nested is the commonest, as two limits' peaks close in on each other.
    options = []
    if any(entry[0] == "boundary" and overlap(val[0], val[1]) for entry, val in born):
        options += [build(False, placed(True, True)), build(False),
                    build(False, placed(True, False)), build(False, placed(False, True))]
    else:
        options = [build(False)]
    if any(len(g[0]) == 1 and arcs[next(iter(g[0]))][0] == "touch" for g in groups):
        alternative = build(True)
        if alternative[0] != options[0][0]:
            options.append(alternative)
        narrow = build(False, narrow=True)
        convex = (touches.touch_curvatures(solver.family.kr, shoot, v)
                  if solver.settings.touch_curvature else {})
        if any(len(g[0]) == 1 and next(iter(g[0])) in convex for g in groups):
            # Rule R35: the violated touch is convex, so it has become an arc: the
            # short arc about it first, before the split into two touches.
            solver.diagnostics.fired("R35")
            options.insert(0, narrow)
        else:
            options.append(narrow)
    if touch_born:
        # Rule R20: the order-1 births as touch points, offered after the arcs.
        options.append(build(False, [touch_born.get(i, b) for i, b in enumerate(born)]))
    return options


def corner_peak(
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    c: int,
    a: float,
    b: float,
    rel: float=1e-2,
) -> float | None:
    """The time of the peak of limit ``c`` on ``[a, b]`` if it lies on the edge of the
    holdable set (margin within ``rel`` of the jerks' reach there: the equality case
    of Lemma I'), else None.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    c : int
        Index of the limit.
    a : float
        Start of the interval.
    b : float
        Its end.
    rel : float, default 0.01
        How near the edge the peak must be.

    Returns
    -------
    float | None
        The time, or ``None``.
    """
    from auto_optimal_control.symbolic.lemmas import LimitObjects
    try:
        obj = LimitObjects(shoot.kernels, shoot.params)
        tr = shoot.trajectory(v, n_points=4001)
    except Exception:
        return None
    inside = np.flatnonzero((tr.t >= a) & (tr.t <= b))
    if len(inside) < 3:
        return None
    j0 = inside[int(np.argmax(tr.g[inside, c]))]
    t0, z0 = float(tr.t[j0]), tr.z[j0]
    a_, _d = obj.rate_parts(c, t0, z0)
    lo_, hi_ = (np.asarray(x, dtype=float) for x in shoot.kernels.control_bounds(t0, z0, shoot.params))
    reach = float(np.abs(a_) @ (0.5 * (hi_ - lo_)))
    m = obj.margin(c, t0, z0)
    return t0 if abs(m) <= rel * max(reach, 1e-300) else None


def holdable(
    solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], c: int, a: float, b: float,
) -> tuple[float, float]:
    """The stretch of ``[a, b]`` about the peak of limit ``c`` on which it can be held.

    Where a limit of order 1 is reached at an interior time, its one-sided rates
    have opposite signs, so (the control set being convex) some admissible control
    makes the rate zero: every contact lies in the set where the riding problem is
    feasible (Lemma I of ``docs/notes/structure_certificates.md``). In particular the
    peak of a violation does, up to the sampling. A newborn arc seeded where the
    limit cannot be held fails to integrate, so its ends are pulled in to the
    stretch about the peak where the riding control exists (the kernel's riding
    solve is exact: it fails only when no admissible control holds the limit).

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    c : int
        Index of the limit.
    a : float
        Start of the interval.
    b : float
        Its end.

    Returns
    -------
    tuple[float, float]
        The stretch's ends.
    """
    k, p = shoot.kernels, shoot.params
    try:
        tr = shoot.trajectory(v, n_points=4001)
    except Exception:
        return a, b
    ts, zs = tr.t, tr.z
    inside = np.flatnonzero((ts >= a) & (ts <= b))
    if len(inside) < 3:
        return a, b
    g = tr.g[inside, c]
    j0 = int(np.argmax(g))

    def ok(j: int) -> bool:
        try:
            k.boundary_control(c, float(ts[inside[j]]), zs[inside[j]][:2 * k.N_STATES], p)
            return True
        except Exception:
            return False

    if not ok(j0):
        # The peak is on the edge (equality in Lemma I's corollary: the free control
        # is at the corner there), so the arc is born one-sided, on the side where
        # the limit becomes holdable: start from the nearest holdable sample.
        near = [j for j in sorted(range(len(inside)), key=lambda j: abs(j - j0)) if ok(j)]
        if not near:
            return a, b
        j0 = near[0]
        solver.diagnostics.fired("R6 one-sided")
    lo = j0
    while lo > 0 and ok(lo - 1):
        lo -= 1
    hi = j0
    while hi < len(inside) - 1 and ok(hi + 1):
        hi += 1
    if lo == 0 and hi == len(inside) - 1:
        return a, b
    duration = shoot.unpack(v)[3] - shoot.t0
    lo_t, hi_t = float(ts[inside[lo]]), float(ts[inside[hi]])
    if hi_t - lo_t < 1e-4 * duration:
        mid = float(ts[inside[j0]])
        lo_t, hi_t = mid - 5e-5 * duration, mid + 5e-5 * duration
    solver.diagnostics.fired("R6")
    solver.log.detail(f"    {solver.family.kr.CONSTRAINT_NAMES[c]}: held only on [{lo_t:.5f}, {hi_t:.5f}] "
                      f"of [{a:.5f}, {b:.5f}]: the newborn arc is placed there")
    return lo_t, hi_t
