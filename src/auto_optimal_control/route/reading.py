"""Reading a regularized solution: which limits are violated, and the structures that suggests."""

import itertools
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcTrajectory
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import BARRIER_BAND, BARRIER_NEAR, READY_EARLY, READY_RAMPS
from auto_optimal_control.route.results import Candidate, Event, Reading, control_of

if TYPE_CHECKING:
    from auto_optimal_control.kernels.sampled import Trajectory
    from auto_optimal_control.route.solver import Configured, Solver


def read(
    solver: "Configured",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    n_points: int = 2001,
    barrier_scale: NDArray[np.float64] | None = None,
) -> Reading:
    """Labels of a regularized solution: time, states, violated intervals
    per constraint, and per bang-bang control its bound labels.

    With ``barrier_scale`` (per limit, the scale of its ``g``) the solution is the
    barrier problem's, which never violates a limit (Lemma IP): a limit whose
    smallest margin is within ``BARRIER_NEAR`` of its scale is read as on its
    limit where the margin is within ``BARRIER_BAND`` times that smallest margin.

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 2001
        Number of samples.
    barrier_scale : NDArray[np.float64] | None, default None
        Scale of each limit, for a barrier problem's solution.

    Returns
    -------
    Reading
        The reading.
    """
    kr, p = shoot.kernels, shoot.params
    x0, lam0, _, tf = shoot.unpack(v)
    z0 = np.concatenate([x0, lam0])
    crossings = None
    if isinstance(shoot, MultiArcShooting):
        tr: ArcTrajectory | Trajectory = shoot.trajectory(v, n_points)   # stitched across its nodes
    else:
        single = kr.trajectory(shoot.t0, z0, tf, p, n_points=n_points,
                               rtol=solver.options.rtol, atol=solver.options.atol)
        tr, crossings = single, (single.constraint_times, single.constraint_index)
    t, zs, us = tr.t, tr.z, tr.u
    duration = tf - shoot.t0
    out = Reading(t=t, z=zs, u=us, T=duration, t0=shoot.t0, tf=tf, z0=z0, violated=[], labels={})
    if barrier_scale is not None:
        for c in range(solver.family.nc):
            g = tr.g[:, c]
            margin = -float(g.max())
            spans = []
            if margin < BARRIER_NEAR * barrier_scale[c]:
                spans = runs(t, g >= -BARRIER_BAND * max(margin, 0.0))
            merged = []
            for a, b in spans:
                if merged and a - merged[-1][1] < 0.02 * duration:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            out.violated.append(merged)
    # Violated intervals, from the located crossings and g between them.
    if crossings is None and barrier_scale is None and solver.family.nc:
        raise ValueError("a multi-arc solution is read with barrier_scale (no crossings are located on it)")
    times, index = crossings if crossings is not None else (np.zeros(0), np.zeros(0, dtype=np.intp))
    for c in range(solver.family.nc if barrier_scale is None else 0):
        cross = np.sort(times[index == c])
        ts = np.concatenate([[shoot.t0], cross, [tf]])
        mids = 0.5 * (ts[:-1] + ts[1:])
        gm = np.interp(mids, t, tr.g[:, c])
        spans = [(a, b) for a, b, g in zip(ts[:-1], ts[1:], gm, strict=True) if g > 0 and b > a]
        merged = []
        for a, b in spans:
            if merged and a - merged[-1][1] < 0.02 * duration:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        out.violated.append(merged)
    controls = list(kr.system.controls)
    for u in solver.family.bang_bang:
        j = controls.index(u)
        lo_, hi_ = kr.control_bounds_batch(t, zs, p)
        lo, hi = lo_[:, j], hi_[:, j]
        tol = 1e-9 * np.maximum(hi - lo, 1e-300)
        lab = np.zeros(len(t), dtype=int)
        lab[us[:, j] >= hi - tol] = 1
        lab[us[:, j] <= lo + tol] = -1
        out.labels[u] = lab
    return out


def runs(t: NDArray[np.float64], mask: NDArray[np.bool_]) -> list[tuple[np.float64, np.float64]]:
    """``[(start, end)]`` of the runs where ``mask`` holds, in time.

    Parameters
    ----------
    t : NDArray[np.float64]
        The times.
    mask : NDArray[np.bool_]
        Which samples count.

    Returns
    -------
    list[tuple[np.float64, np.float64]]
        The runs' ends.
    """
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    out = []
    for a, b in zip(edges[0::2], edges[1::2], strict=True):
        ta = t[a] if a == 0 else 0.5 * (t[a - 1] + t[a])
        tb = t[b - 1] if b == len(t) else 0.5 * (t[b - 1] + t[b])
        out.append((ta, tb))
    return out


def candidates(solver: "Solver", read: Reading, max_candidates: int = 24) -> tuple[list[Candidate], bool]:
    """Candidate structures from a reading: ``(items, held)`` per candidate.

    ``items`` are ``(kind, index, a, b)`` in time order with kind
    ``boundary``, ``touch``, ``singular``; ``held`` gives, per control
    with a singular arc, the bound labels of its free arcs. The second
    return value is whether any candidate could be built (``False``
    while a limit without exact arcs is violated).

    Parameters
    ----------
    solver : Solver
        The solver.
    read : Reading
        The reading.
    max_candidates : int, default 24
        The most candidates.

    Returns
    -------
    tuple[list[Candidate], bool]
        The candidates, and whether any could be built.
    """
    kx = solver.family.exact_kernels
    t, duration = read.t, read.T
    options = []                       # per violated interval: kinds to try
    for c, spans in enumerate(read.violated):
        for a, b in spans:
            if not kx.EXACT_ARCS[c]:
                return [], False
            kinds = ["boundary"]
            if kx.CONSTRAINT_ORDERS[c] == 2:
                kinds = ["touch", "boundary"] if b - a < 0.05 * duration else ["boundary", "touch"]
            elif kx.CONSTRAINT_ORDERS[c] >= 3:
                kinds = ["touch"]          # no arcs at order 3 or more
            options.append([(k, c, a, b) for k in kinds])
    limited = [(a, b) for spans in read.violated for a, b in spans]

    def on_limit(a: float, b: float) -> float:
        return sum(max(0.0, min(b, y) - max(a, x)) for x, y in limited)

    names = [sw.control for sw in kx.system.switching_functions]
    singular_choices = []              # per control: list of run subsets
    ramps = {}                         # per control: pieces that count against readiness
    near = 0.02 * duration
    for u, lab in read.labels.items():
        # Stretches strictly between the bounds, cut where a limit is
        # violated (the control there is the one riding the limit).
        pieces = []
        for a, b in runs(t, lab == 0):
            cuts = [(a, b)]
            for x, y in limited:
                cuts = [(p, q) for (p0, q0) in cuts
                        for p, q in ((p0, min(q0, x)), (max(p0, y), q0)) if q > p]
            pieces += cuts
        # A piece that runs onto a limit is the smoothed approach to it;
        # one that leaves a limit may be a joined singular arc.
        onto = [any(abs(b - x) < near for x, _ in limited) for a, b in pieces]
        ramps[u] = [r for r, o in zip(pieces, onto, strict=True)
                    if not o and not any(abs(r[0] - y) < near for _, y in limited)]
        sw = names.index(u)
        if not kx.SINGULAR_ARCS[sw]:
            singular_choices.append([(u, ())])
            continue
        long = sorted([r for r, o in zip(pieces, onto, strict=True) if not o and r[1] - r[0] >= 0.02 * duration],
                      key=lambda r: r[0] - r[1])[:3]
        subsets = [()]
        for k in range(1, len(long) + 1):
            subsets += [tuple(sorted(c)) for c in itertools.combinations(long, k)]
        singular_choices.append([(u, s) for s in subsets[::-1]])   # most singular first

    out = []
    for limits in itertools.product(*options) if options else [()]:
        for sing in itertools.product(*singular_choices) if singular_choices else [()]:
            # Ready: the ramps not read as singular are short.
            rest = sum(b - a for u, subset in sing for a, b in ramps[u]
                       if (a, b) not in subset)
            if rest > (READY_EARLY if solver.settings.early_candidates else READY_RAMPS) * duration:
                continue
            if rest > READY_RAMPS * duration and solver.diagnostics is not None:
                solver.diagnostics.fired("R91")      # ready only by its threshold
            items = sorted(list(limits) + [("singular", u, a, b) for u, subset in sing
                                           for a, b in subset], key=lambda it: it[2])
            out.append(items)
            if len(out) >= max_candidates:
                return out, True
    return out, True


def structure(
    items: Sequence[tuple[str, int | sp.Symbol, float, float]], read: Reading,
) -> tuple[list[tuple[float, Event]], list[tuple[int | None, int | None]]] | None:
    """``(arcs, values)`` for MultiArcShooting from candidate items, or None.

    Adds the joins, the bounds held next to singular arcs and the
    switches of controls with singular arcs on free arcs.

    Parameters
    ----------
    items : Sequence[tuple[str, int | sp.Symbol, float, float]]
        The candidate's arcs and switches.
    read : Reading
        The reading.

    Returns
    -------
    tuple[list[tuple[float, Event]], list[tuple[int | None, int | None]]] | None
        The events by time and the bounds held, or ``None``.
    """
    t, duration = read.t, read.T
    special = [(a, b) for kind, _, a, b in items]
    for (_a1, b1), (a2, _b2) in pairwise(special):
        if a2 < b1 - 0.02 * duration:
            return None                # two special arcs at once
    frozen = {control_of(it[1]) for it in items if it[0] == "singular"}
    # Per frozen control: (time, label) of its free-arc samples.
    free = np.ones(len(t), dtype=bool)
    for a, b in special:
        free &= ~((t >= a) & (t <= b))
    events = []                        # (time, entry)
    for i, (kind, c, a, b) in enumerate(items):
        if kind != "singular":
            events.append((a, (kind, c, a, b, False)))
            continue
        prev = items[i - 1] if i else None
        joined = prev is not None and prev[0] == "boundary" and a - prev[3] < 0.02 * duration
        nxt = items[i + 1] if i + 1 < len(items) else None
        if nxt is not None and nxt[2] - b < 0.02 * duration:
            return None                # singular -> boundary joins are not supported
        events.append((a, ("singular", c, a, b, joined)))
    # Labels on free arcs for frozen controls: segments and switches.
    held = {}
    for u in frozen:
        lab = read.labels[u]
        segs = []                      # (start, end, label) of free labeled stretches
        for value in (1, -1):
            for a, b in runs(t, free & (lab == value)):
                segs.append((a, b, value))
        segs.sort()
        held[u] = segs
    timeline = sorted(events, key=lambda e: e[0])
    # Switch events for frozen controls: label flips between consecutive
    # free segments with no singular arc of that control in between.
    for u in frozen:
        segs = held[u]
        sing = [(e[1][2], e[1][3]) for e in timeline if e[1][0] == "singular" and e[1][1] == u]
        for (_a1, b1, l1), (a2, _b2, l2) in pairwise(segs):
            if l1 != l2 and not any(b1 - 1e-12 <= x <= a2 + 1e-12 or b1 <= y <= a2
                                    for x, y in sing):
                ts = 0.5 * (b1 + a2)
                inside = [(x, y) for kind, c, x, y in items if kind != "singular"
                          and x <= ts <= y]
                if inside:
                    ts = inside[0][1] + 1e-3 * duration
                timeline.append((ts, ("switch", u, ts, ts, False)))
    timeline.sort(key=lambda e: e[0])

    def label_near(u: sp.Symbol, time: float, before: bool) -> int | None:
        segs = held[u]
        if before:
            cand = [s for s in segs if s[1] <= time + 1e-12]
            return cand[-1][2] if cand else None
        cand = [s for s in segs if s[0] >= time - 1e-12]
        return cand[0][2] if cand else None

    sides = []
    for _, ev in timeline:
        if ev[0] == "singular":
            _, u, a, b, joined = ev
            start = a
            if joined:
                start = [x for kind, c, x, y in items if kind == "boundary" and y <= a + 0.02 * duration][-1]
            before = label_near(u, start, True)
            after = label_near(u, b, False)
            sides.append((before, after))
    return timeline, sides
