"""Structures as arcs and values, and the changes that follow from their own geometry."""

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, ArcValues
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.results import Structure

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.homotopy import Homotopy


def merge_touching(
    self: "Homotopy", arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
) -> tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]:
    """Rule R11: boundary arcs of one limit that touch or overlap are one arc.

    When the gap between two arcs of a limit closes (a split whose stretch off the
    limit dies, or a predictor carrying one arc into the next), their union is the
    set of times on the limit, so they are one arc. Its entry jump carries both,
    since mu = int d eta adds over the pieces (the convention of ``_activate``).

    Parameters
    ----------
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.

    Returns
    -------
    tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]
        The structure and its values.
    """
    arcs, values = list(arcs), list(values)
    merged = self.merge_touching
    while merged:
        merged = False
        # Consecutive arcs of the same limit, whatever other limits' arcs start between
        # them (Lemma E4: a gap of width <= 0 is the merged arc).
        order = sorted((i for i, (kind, _) in enumerate(arcs) if kind == "boundary"),
                       key=lambda i: (arcs[i][1], float(values[i][0])))
        for i, j in pairwise(order):
            if arcs[i][1] != arcs[j][1]:
                continue
            (a0, a1, pa), (b0, b1, pb) = values[i], values[j]
            if b0 <= a1:
                keep = (a0, max(a1, b1), np.asarray(pa, dtype=float) + np.asarray(pb, dtype=float))
                values[i] = keep
                del arcs[j], values[j]
                self.diagnostics.fired("R11")
                merged = True
                break
    if getattr(self, "absorb_touches", False):
        arcs, values = self._absorb_touches(arcs, values)
    return arcs, values


def mas_entries(
    self: "Homotopy",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
    names: bool = False,
) -> tuple[list[ArcEntry], list[Sequence[float | NDArray[np.float64]]]]:
    """MultiArcShooting entries for arcs that may overlap: ``(entries, values)``.

    The events (entries, exits, touches) are ordered by their times, so a
    limit that comes into play while another is ridden becomes an arc
    inside or across that one; the values follow the order of entry.

    Parameters
    ----------
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.
    names : bool, default False
        Name the limits instead of numbering them.

    Returns
    -------
    tuple[list[ArcEntry], list[Sequence[float | NDArray[np.float64]]]]
        The entries and their values.
    """
    arcs, values = self._merge_touching(arcs, values)
    # A predictor can carry a short arc past zero length: it stays an arc, just
    # barely, and the solve or the retirement rule decides what becomes of it.
    values = [(v[0], max(v[1], v[0] + 1e-10 * max(1.0, abs(v[0]))), *v[2:])
              if kind == "boundary" and np.isfinite(v[0]) else v
              for (kind, _), v in zip(arcs, values, strict=True)]
    events = []
    for i, ((kind, _c), val) in enumerate(zip(arcs, values, strict=True)):
        if kind == "touch":
            events.append((float(val[0]), 1, "touch", i))
        else:
            events.append((float(val[0]), 1, "enter" if np.isfinite(val[0]) else "start", i))
            if np.isfinite(val[1]):
                events.append((float(val[1]), 0, "exit", i))
    events.sort(key=lambda e: (e[0], e[1]))
    label = (lambda c: self.kr.CONSTRAINT_NAMES[c]) if names else (lambda c: c)
    depth, overlap = 0, False
    for _, _, ev, _ in events:
        if ev != "exit" and depth > 0:
            overlap = True             # an entry or touch while an arc is ridden
        depth += 1 if ev in ("enter", "start") else -1 if ev == "exit" else 0
    if any(ev == "start" for _, _, ev, _ in events) or depth > 0:
        overlap = True                 # only the event list can say "start" or leave one open
    order = [i for _, _, ev, i in events if ev != "exit"]
    if not overlap:
        # Plain sequence: the compact entries.
        entries = [("boundary" if arcs[i][0] == "boundary" else "touch", label(arcs[i][1]))
                   for i in order]
    else:
        entries = [(ev, label(arcs[i][1])) for _, _, ev, i in events]
    return entries, [values[i] for i in order]


def arcs_of(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure:
    """The structure and its values, as MultiArcShooting entries (``[]`` for none).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    Structure
        The structure and its values.
    """
    if not isinstance(shoot, MultiArcShooting):
        return [], []
    # An arc ridden from the start has t_in = -inf, one ridden to the end t_out = inf.
    values: list[ArcValues] = []
    for i, val in enumerate(shoot.unpack_arcs(v)):
        if not isinstance(val, tuple):
            val = (val,)               # a switch's lone time: (t_s,), packed back the same
        elif shoot.arcs[i][0] == "boundary":
            val = (-np.inf if i in shoot._started else val[0],
                   np.inf if np.isnan(val[1]) else val[1], val[2])
        values.append(val)
    return [(kind, c) for kind, c, _ in shoot.arcs], values


def peak_time(
    self: "Homotopy",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    c: int,
    a: float,
    b: float,
    n_points: int=2001,
) -> float:
    """The time of the largest value of limit ``c`` on ``[a, b]`` at ``v``.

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
    n_points : int, default 2001
        Number of samples.

    Returns
    -------
    float
        The time.
    """
    best_t, best_g = 0.5 * (a + b), -np.inf
    try:
        samples = self._free_samples(shoot, v, n_points)
    except FAILURES:
        return best_t
    for t, g, active in samples:
        inside = (t >= a) & (t <= b)
        if c in active or not inside.any():
            continue
        j = np.flatnonzero(inside)[int(np.argmax(g[inside, c]))]
        if g[j, c] > best_g:
            best_t, best_g = float(t[j]), float(g[j, c])
    return best_t


def on_limit(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], c: int, which: int,
) -> bool:
    """Whether the true limit ``c`` holds at the start (0) or the end (-1) of the motion.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    c : int
        Index of the limit.
    which : int
        0 for the start, -1 for the end.

    Returns
    -------
    bool
        Whether it holds.
    """
    p = np.array(shoot.params, dtype=float)
    p[len(p) - self.nc:] = 0.0                 # the offsets come last
    if isinstance(shoot, MultiArcShooting):
        _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False)
        t, z = (shoot.t0, segs[0][4]) if which == 0 else (segs[-1][3], segs[-1][-1].z)
    else:
        x0, lam0, _, tf = shoot.unpack(v)
        z0 = np.concatenate([x0, lam0])
        t, z = (shoot.t0, z0) if which == 0 else (tf, shoot._propagate(z0, tf, stm=False).z)
    return abs(float(shoot.kernels.constraint(t, z, p)[c])) < 1e-5


def end_structure(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64],
) -> Structure | None:
    """The structure with arcs next to an end of the motion running out to it.

    As the offsets reach zero with an end state on a limit, the free stretch
    between that arc and the end shrinks to nothing, which no step can
    cross: the arc must become one ridden from the start or to the end.
    Returns ``(arcs, values)``, or None if no arc qualifies.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    Structure | None
        The structure, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting) or shoot.kernels.N_SWITCHING:
        return None
    arcs, values = self._arcs_of(shoot, v)
    tf = shoot.unpack(v)[3]
    near = 0.1 * (tf - shoot.t0)
    out: list[ArcValues] = []
    changed = False
    for (kind, c), val in zip(arcs, values, strict=True):
        if kind == "boundary" and shoot.kernels.CONSTRAINT_ORDERS[c] == 1:
            if np.isfinite(val[1]) and tf - val[1] < near and self._on_limit(shoot, v, c, -1):
                val, changed = (val[0], np.inf, val[2]), True
            if np.isfinite(val[0]) and val[0] - shoot.t0 < near and self._on_limit(shoot, v, c, 0):
                val, changed = (-np.inf, val[1], val[2]), True
        out.append(val)
    return (arcs, out) if changed else None


def bound_options(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64],
) -> list[Structure] | None:
    """Structures that undo an overlap of arcs whose riding control leaves its bounds.

    Riding as many limits as controls fixes every control, so a stretch that
    needs more than the bound allows cannot be ridden. One arc must then end
    before that stretch, or start after it; the junction there has a control
    at its bound, so ``H`` continuity holds at it. Returns a list of
    ``(arcs, values)``, or ``None`` when every riding control is in bounds.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    list[Structure] | None
        The structures, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting) or len(shoot.arcs) < 2:
        return None
    arcs, values = self._arcs_of(shoot, v)
    tr = shoot.trajectory(v, 801)
    k, p = shoot.kernels, shoot.params
    lo, hi = k.control_bounds_batch(tr.t, tr.z, p)
    over = np.maximum(tr.u - hi, lo - tr.u).max(axis=1)
    bad = (over > 1e-6 * np.maximum(hi - lo, 1e-12).max(axis=1)) & (tr.active.sum(axis=1) >= 2)
    if not bad.any():
        return None
    t_bad = tr.t[bad]
    ta, tb = float(t_bad[0]), float(t_bad[-1])
    margin = 1e-3 * (tr.t[-1] - tr.t[0])
    hit = [i for i, ((kind, _), val) in enumerate(zip(arcs, values, strict=True))
           if kind == "boundary" and val[0] <= tb and val[1] >= ta]
    options: list[Structure] = []
    for i in hit:
        a, b, pi = values[i]
        for new in ((a, ta - margin, pi), (tb + margin, b, pi)):
            if new[1] - new[0] > margin:
                options.append((arcs, [new if j == i else w for j, w in enumerate(values)]))
    return options or None


def jittered(
    self: "Homotopy",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
    rng: 'Generator',
) -> list[ArcValues]:
    """A copy of a structure's values with junction times and jumps perturbed.

    Parameters
    ----------
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.
    rng : Generator
        Generator of the random draws.

    Returns
    -------
    list[ArcValues]
        The values.
    """
    out = []
    for (kind, _), val in zip(arcs, values, strict=True):
        if kind == "boundary":
            a, b, pi = val
            width = (b - a) if np.isfinite(a) and np.isfinite(b) else 0.05
            a2 = a + rng.uniform(-0.25, 0.25) * width if np.isfinite(a) else a
            b2 = b + rng.uniform(-0.25, 0.25) * width if np.isfinite(b) else b
            out.append((a2, b2, np.asarray(pi, dtype=float) * rng.uniform(0.5, 1.5)))
        elif kind == "touch":
            t, nu = val
            out.append((t * (1 + rng.uniform(-0.01, 0.01)), nu * rng.uniform(0.5, 1.5)))
        else:
            out.append(tuple(val))
    return out


def retire(self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure | None:
    """The structure without arcs that have died: a boundary arc shrunk to
    nothing becomes a touch point (order 2 or more) or goes (order 1), and a touch
    point whose jump has the wrong sign goes. ``None`` if nothing changes.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    Structure | None
        The structure, or ``None``.
    """
    arcs, values = self._arcs_of(shoot, v)
    if not arcs:
        return None
    duration = shoot.unpack(v)[3] - shoot.t0
    # Junctions that crossed (rule R10 lets the residual through them): the same arcs,
    # with their events sorted again, is a structure change.
    crossed = isinstance(shoot, MultiArcShooting) and not shoot.in_order(v, self._coincide())
    out_a: list[tuple[str, int]] = []
    out_v: list[ArcValues] = []
    changed = crossed
    convex = self._touch_curvatures(shoot, v) if getattr(self, "touch_curvature", False) else {}
    for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
        if i in convex:
            # Rule R35: the touch has become an arc. Short, and inside its
            # neighbours' events, so that no two junctions coincide (Lemma D).
            self.diagnostics.fired("R35")
            changed = True
            others = [t_ for j, (k_, v_) in enumerate(zip(arcs, values, strict=True)) if j != i
                      for t_ in ((v_[0],) if k_[0] == "touch" else (v_[0], v_[1]))
                      if np.isfinite(t_)]
            # Events coincident with the touch (R38: other limits' touches at the
            # same instant, as by symmetry) bound no width: their arcs start and end
            # together with this one.
            same = self._coincide() * duration
            gap = min((abs(t_ - val[0]) for t_ in others if abs(t_ - val[0]) > same),
                      default=duration)
            w = min(1e-3 * duration, 0.25 * gap)
            out_a.append(("boundary", c))
            out_v.append((val[0] - w, val[0] + w, np.array([float(val[1]), 0.0])))
            continue
        if kind == "boundary" and val[1] - val[0] < 1e-6 * duration:
            changed = True
            if self.kr.CONSTRAINT_ORDERS[c] >= 2 or (
                    self.collapsed_touches and float(np.asarray(val[2])[0]) > 1e-12):
                # Rule R20 at order 1: a collapsed arc that still carries a jump.
                if self.kr.CONSTRAINT_ORDERS[c] == 1:
                    self.diagnostics.fired("R20 collapse")
                out_a.append(("touch", c))
                out_v.append((0.5 * (val[0] + val[1]), float(np.asarray(val[2])[0])))
            continue
        if kind == "touch" and val[1] < -1e-9:
            changed = True
            continue
        if (getattr(self, "retire_negative", False) and kind == "boundary"
                and self.kr.CONSTRAINT_ORDERS[c] == 1
                and float(np.atleast_1d(val[2])[0]) < -1e-7):
            # Rule R31: the jump monitor of an order-1 arc is negative.
            self.diagnostics.fired("R31")
            changed = True
            continue
        out_a.append((kind, c))
        out_v.append(val)
    return (out_a, out_v) if changed else None
