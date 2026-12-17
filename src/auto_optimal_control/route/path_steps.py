"""The rules of a path step: its guess, its length after a failure, and after a success."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route import arc_values, event_margins, handovers, junctions, tangents
from auto_optimal_control.route.contexts import (
    PREDICT,
    STEP_ACCEPTED_CAP,
    STEP_ACCEPTED_SIZE,
    STEP_FAILED_SIZE,
    StepContext,
)

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.single import SingleShooting

# -- predict -------------------------------------------------------------------

class QuadraticPredictor:
    """Rule R48 (Lemma S (2) with W (2)): on a leg that moves the weight, the
    quadratic through the last three solutions of one structure; its error is
    O(h^3) where the secant's is O(h^2)."""

    name, hook, fires = "R48", PREDICT, False

    def act(self, ctx: StepContext) -> list[NDArray[np.float64]] | None:
        """The guess from the parabola through the last three solutions of one structure."""
        prev, prev2, f = ctx.prev, ctx.prev2, ctx.f
        if not (ctx.moves_weight and prev is not None and prev2 is not None
                and prev[2] == ctx.arcs and prev2[2] == ctx.arcs
                and ctx.frac > prev[0] > prev2[0]):
            return None
        x0, x1, x2 = prev2[0], prev[0], ctx.frac
        l0 = (f - x1) * (f - x2) / ((x0 - x1) * (x0 - x2))
        l1 = (f - x0) * (f - x2) / ((x1 - x0) * (x1 - x2))
        l2 = (f - x0) * (f - x1) / ((x2 - x0) * (x2 - x1))
        return [l0 * prev2[1] + l1 * prev[1] + l2 * ctx.v0]


class SecantPredictor:
    """The secant along the path, while the structure holds."""

    name, hook, fires = None, PREDICT, False

    def act(self, ctx: StepContext) -> list[NDArray[np.float64]] | None:
        """The guess from the line through the last two solutions of one structure."""
        prev = ctx.prev
        if prev is None or prev[2] != ctx.arcs or not ctx.frac > prev[0]:
            return None
        return [ctx.v0 + (ctx.v0 - prev[1]) * (ctx.f - ctx.frac) / (ctx.frac - prev[0])]


def exact_tangent_at(
    ctx: "StepContext", s: float, sh: "MultiArcShooting | SingleShooting", v: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """R95's ``dv/ds`` at the leg's point ``s`` (solution ``v`` of ``sh``), computed once
    per point and kept in the leg's memory (None where it cannot be had).

    Parameters
    ----------
    ctx : StepContext
        What the rule sees of the step.
    s : float
        Where on the leg.
    sh : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    NDArray[np.float64] | None
        The tangent, or ``None``.
    """
    mem = ctx.memory.tangents
    for s_, v_, t_ in mem:
        if s_ == s and np.array_equal(v_, v):
            return t_
    le0, off0, le1, off1 = ctx.leg
    t = tangents.exact_tangent(ctx.solver, sh, v, le1 - le0,
                               np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float))
    mem.append((s, np.array(v, dtype=float), t))
    del mem[:-3]
    return t


def exact_margins(
    ctx: "StepContext", sh: "MultiArcShooting | SingleShooting", v: NDArray[np.float64],
    tangent: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The margins at the solution ``v`` of ``sh`` and their exact rates along the leg
    (Lemmas WS and OF, the envelope theorem: :func:`event_margins.margin_rates`), or None.

    Parameters
    ----------
    ctx : StepContext
        What the rule sees of the step.
    sh : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    tangent : NDArray[np.float64] | None
        The unknowns' rate along the leg.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]] | None
        The margins and their rates, or ``None``.
    """
    from auto_optimal_control.route.constants import FAILURES
    if tangent is None or ctx.leg is None:
        return None
    solver = ctx.solver
    le0, off0, le1, off1 = ctx.leg
    try:
        return event_margins.margin_rates(solver, sh, v, arc_values.arcs_of(sh, v)[0], tangent, le1 - le0,
                                          np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float))
    except FAILURES:                    # an evaluation that fails predicts nothing
        return None


class ExactTangentPredictor:
    """Rule R95 (Lemma WS, the implicit function theorem): the predictor from exact
    tangents. Through the last two solutions of one structure and their tangents, the
    cubic Hermite (error O(h^4)); with only the last's tangent and the one before, the
    quadratic (O(h^3)); after a change of structure, the Euler step (O(h^2))."""

    name, hook, fires = "R95", PREDICT, False

    def act(self, ctx: StepContext) -> list[NDArray[np.float64]] | None:
        """The guess from the exact tangents at the last solutions."""
        solver = ctx.solver
        if ctx.leg is None or ctx.sh0 is None or not ctx.f > ctx.frac:
            return None
        t1 = exact_tangent_at(ctx, ctx.frac, ctx.sh0, ctx.v0)
        if t1 is None:
            return None
        solver.diagnostics.fired("R95")
        s1, v1, f = ctx.frac, np.asarray(ctx.v0, dtype=float), ctx.f
        prev = ctx.prev
        if prev is not None and prev[2] == ctx.arcs and s1 > prev[0]:
            s0, v0 = prev[0], np.asarray(prev[1], dtype=float)
            hh = s1 - s0
            t0 = next((t_ for s_, v_, t_ in ctx.memory.tangents
                       if s_ == s0 and t_ is not None and np.array_equal(v_, v0)), None)
            if t0 is not None:
                tau = (f - s0) / hh
                h00, h10 = 2 * tau ** 3 - 3 * tau ** 2 + 1, tau ** 3 - 2 * tau ** 2 + tau
                h01, h11 = -2 * tau ** 3 + 3 * tau ** 2, tau ** 3 - tau ** 2
                ctx.memory.pred_order = 4
                return [h00 * v0 + h10 * hh * t0 + h01 * v1 + h11 * hh * t1]
            a = (v0 - v1 + t1 * hh) / hh ** 2
            ctx.memory.pred_order = 3
            return [v1 + t1 * (f - s1) + a * (f - s1) ** 2]
        ctx.memory.pred_order = 2
        return [v1 + t1 * (f - s1)]


class TangentPredictor:
    """Rule R93 (the implicit function theorem): with no earlier solution of this
    structure (the structure just changed), the Euler predictor along the tangent
    ``dv/ds = -J^{-1} dR/ds``, exact (R95's, Lemmas WS, OF and PM): ``J`` the last
    solution's Jacobian and ``dR/ds`` its route derivative, no difference. Its error is
    O(h^2), as the secant's."""

    name, hook, fires = "R93", PREDICT, False

    def act(self, ctx: StepContext) -> list[NDArray[np.float64]] | None:
        """The guess along the tangent, after a change of structure."""
        solver = ctx.solver
        prev = ctx.prev
        if ctx.memory.pred_order is not None:
            return None                    # R95's exact tangent is there
        if prev is not None and prev[2] == ctx.arcs and ctx.frac > prev[0]:
            return None                    # the secant is there
        if not ctx.arcs or ctx.f - ctx.frac <= 0 or ctx.leg is None:
            return None
        from auto_optimal_control.arcs.multi_arc import MultiArcShooting
        sh0, v0 = ctx.sh0, ctx.v0
        if not isinstance(sh0, MultiArcShooting):
            return None
        le0, off0, le1, off1 = ctx.leg
        tangent = tangents.exact_tangent(solver, sh0, np.asarray(v0, dtype=float), le1 - le0,
                                         np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float))
        if tangent is None:
            return None
        solver.diagnostics.fired("R93")
        return [v0 + (ctx.f - ctx.frac) * tangent]


class LastSolution:
    """The last solution itself, always tried last."""

    name, hook, fires = None, PREDICT, False

    def act(self, ctx: StepContext) -> list[NDArray[np.float64]] | None:
        """The last solution as the guess."""
        return [ctx.v0]


# -- step failed: size ----------------------------------------------------------

class LocatedBirth:
    """Rule R16 (Lemma N): the step ends where the secant puts the first birth."""

    name, hook, fires = "R16", STEP_FAILED_SIZE, True

    def act(self, ctx: StepContext) -> float | None:
        """The step to the birth that was located."""
        if ctx.located is None:
            return None
        ctx.solver.log.detail(f"    birth located at {ctx.located:.2f} of the step")
        ctx.memory.natural = ctx.f - ctx.frac       # R65: the step before the cut
        return (ctx.f - ctx.frac) * ctx.located


class ContractionCut:
    """Rule R37 (Deuflhard): theta ~ h^p, so a step too long for Newton is cut to
    the target theta."""

    name, hook, fires = None, STEP_FAILED_SIZE, False   # R37 counted where it rejects

    def act(self, ctx: StepContext) -> float | None:
        """The step Newton's first contraction asks for, after it was too large."""
        tf = ctx.theta_far
        if tf is None or tf[0] is None or not np.isfinite(tf[0]):
            return None
        solver = ctx.solver
        return (ctx.f - ctx.frac) * float(np.clip(
            (solver.settings.contraction_target / tf[0]) ** (1.0 / tf[1]), 0.1, 0.5))


class Halve:
    """The default: half the step. Rule R46 remembers the failed step."""

    name, hook, fires = None, STEP_FAILED_SIZE, False

    def act(self, ctx: StepContext) -> float | None:
        """Half the step that failed."""
        if ctx.solver.settings.step_memory:
            ctx.memory.fail_ds, ctx.memory.since_fail = ctx.f - ctx.frac, 0
        return ctx.ds * 0.5


# -- step accepted: size --------------------------------------------------------

class Resume:
    """Rule R65 (Lemma S): after a step cut short for an event (R16's located birth, R64's
    cap), the next step resumes at least half the step planned before the cut: the cut
    measured the event, not Newton's radius."""

    name, hook, fires = "R65", STEP_ACCEPTED_SIZE, True

    def act(self, ctx: StepContext) -> float | None:
        """Half the step there was before it was cut for an event."""
        natural, ctx.memory.natural = ctx.memory.natural, None
        if natural is None or not natural > ctx.ds * 1.5 / 0.5:
            return None
        return min(0.5 * natural, 0.25)


class Grow:
    """The default: 1.5 times the step; Rule R46 (Lemma S) grows to at most 0.9 of
    the last failed step for three successes, then probes again, and a new
    structure forgets it; Rule R37 sets the step that gives the target
    contraction. Clipped to a quarter of the leg."""

    name, hook, fires = None, STEP_ACCEPTED_SIZE, False

    def act(self, ctx: StepContext) -> float | None:
        """The step after a success: half as long again, unless a rule holds it back."""
        solver = ctx.solver
        mem = ctx.memory
        nxt = ctx.ds * 1.5
        if solver.settings.step_memory:
            if ctx.changed:
                mem.fail_ds = None
            elif mem.fail_ds is not None:
                mem.since_fail += 1
                if mem.since_fail <= 3:
                    nxt = min(nxt, 0.9 * mem.fail_ds)
                else:
                    mem.fail_ds = None
        td = ctx.theta_done
        if not ctx.changed and td is not None and td[0] is not None and ctx.steered:
            solver.diagnostics.fired("R37")
            th, order = td[0], td[1]
            nxt = (ctx.f - ctx.frac) * float(np.clip(
                (solver.settings.contraction_target / max(th, 1e-12)) ** (1.0 / order), 0.5, 2.0))
        return min(nxt, 0.25)


class BirthAhead:
    """Rule R64 (Lemma V6): the next step ends just past the predicted birth of a limit.

    Each limit not in the structure has a margin, its largest value off its arcs (in
    its scale). Between two accepted steps of one structure, the secant of a negative,
    rising margin predicts where it reaches zero; the step is capped to end there plus
    R16's target in the settle's window (0.2 ``locate_tol``), so the new limit is brought in
    instead of overshot. A wrong prediction fails as an uncapped step would.

    With R95's exact tangent the margin's rate is exact too (the envelope theorem with
    Lemmas WS and OF: :func:`event_margins.margin_rates`), at the step's own solution, in
    place of the secant; it needs no earlier step of the structure."""

    name, hook, fires = "R64", STEP_ACCEPTED_CAP, True

    def act(self, ctx: StepContext) -> float | None:
        """The step that ends just past the predicted birth of a limit."""
        solver = ctx.solver
        mem, st = ctx.memory, ctx.state
        scale = solver.memory.route_scale
        if st is None or scale is None:
            return None
        sh, v = st.shoot, st.v
        arcs = tuple(arc_values.arcs_of(sh, v)[0])
        if solver.settings.exact_tangents and ctx.leg is not None:
            vv = np.asarray(v, dtype=float)
            got = exact_margins(ctx, sh, vv, exact_tangent_at(ctx, ctx.f, sh, vv))
            if got is not None:
                m, slope = got[0] / scale, got[1] / scale
                with np.errstate(invalid="ignore", divide="ignore"):
                    ok = np.isfinite(m) & np.isfinite(slope) & (m < 0) & (slope > 0)
                    if not ok.any():
                        return None
                    cap = float(np.min(-m[ok] / slope[ok] + 0.2 * solver.settings.locate_tol / slope[ok]))
                return cap if cap < ctx.ds else None
        m = event_margins.margins(solver, sh, v, arcs) / scale
        last = mem.margins
        mem.margins = (ctx.f, m, arcs)
        if last is None or ctx.changed or last[2] != arcs:
            return None
        f0, m0, _ = last
        span = ctx.f - f0
        if not span > 0:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (m - m0) / span
            ok = np.isfinite(m) & np.isfinite(m0) & (m < 0) & (slope > 0)
            if not ok.any():
                return None
            cap = float(np.min(-m[ok] / slope[ok] + 0.2 * solver.settings.locate_tol / slope[ok]))
        return cap if cap < ctx.ds else None


class DegeneratePoints:
    """Rule R101: two junctions that the exact tangent brings together within the next
    step are decided at their meeting, from the first-order conditions there
    (:func:`handovers.degenerate_point`): the swapped order where its gap opens, else one
    instant (tied). The step ends just past the meeting. A meeting is decided once."""

    name, hook, fires = "R101", STEP_ACCEPTED_CAP, False    # counted where it decides

    def act(self, ctx: StepContext) -> float | None:
        """The step to the point where two junctions meet, if it is within reach."""
        from auto_optimal_control.route.constants import FAILURES
        solver = ctx.solver
        st = ctx.state
        if st is None or ctx.leg is None or not ctx.ds > 0:
            return None
        tol = 1e-8 * max(1.0, float(np.abs(np.asarray(st.v, dtype=float)).max()))
        try:
            got = handovers.degenerate_point(solver, st.shoot, np.asarray(st.v, dtype=float), ctx.f,
                                             ctx.leg, ctx.ds, tol)
        except FAILURES:
            return None
        if got is None:
            return None
        cap, _ = got
        return cap if 0 < cap < ctx.ds else None


class EventsAhead:
    """Rule R97 (with R95's exact tangent): the next step ends just past the first event
    the tangent puts inside it, so the structure changes where the event is, not after
    an overshoot that a repair must undo.

    - Two consecutive events (junctions, touches, the ends) meet: their gap is linear in
      ``v``, so its rate is the tangent's; the step ends past the meeting by 1e-6 of T
      (an arc's death, or two limits' junctions crossing, whose swapped order is the
      structure beyond: Lemma E5).
    - A limit's margin (its largest ``g`` off its arcs) reaches zero: its rate is the
      envelope theorem's, ``dg/dz dz/ds`` at the peak, taken along the tangent; the step
      ends past the birth by R64's 0.2 ``locate_tol`` of the limit's scale.

    Steers only: a wrong prediction fails as the uncapped step would."""

    name, hook, fires = "R97", STEP_ACCEPTED_CAP, True

    def act(self, ctx: StepContext) -> float | None:
        """The step to just past the first event the exact tangent predicts."""
        from auto_optimal_control.arcs.multi_arc import MultiArcShooting
        solver = ctx.solver
        st = ctx.state
        if st is None or ctx.leg is None or not ctx.ds > 0:
            return None
        sh, v, s = st.shoot, np.asarray(st.v, dtype=float), ctx.f
        t = exact_tangent_at(ctx, s, sh, v)
        if t is None:
            return None
        caps = []
        duration = sh.unpack(v)[3] - sh.t0
        if isinstance(sh, MultiArcShooting) and sh.arcs and duration > 0:
            times = np.array([sh.t0, *sh.event_times(v), sh.unpack(v)[3]])
            moved = np.array([sh.t0, *sh.event_times(v + t), sh.unpack(v + t)[3]])
            gap, rate = np.diff(times), np.diff(moved) - np.diff(times)
            near = junctions.coincide(solver) * duration
            for g_, r_ in zip(gap, rate, strict=True):
                if g_ > near and r_ < 0:
                    caps.append(g_ / -r_ + 1e-6 * duration / -r_)
        scale = solver.memory.route_scale
        if scale is not None and solver.settings.events_ahead_births:
            got = exact_margins(ctx, sh, v, t)
            if got is not None:
                m0, slope = got[0] / scale, got[1] / scale
                with np.errstate(invalid="ignore", divide="ignore"):
                    ok = np.isfinite(m0) & np.isfinite(slope) & (m0 < 0) & (slope > 0)
                    caps.extend((-m0[ok] + 0.2 * solver.settings.locate_tol) / slope[ok])
        if not caps:
            return None
        cap = float(min(caps))
        return cap if cap < ctx.ds else None
