"""The rules after a failed step or a rejected answer: splits, width steps, ties and turns."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route import (
    arc_values,
    exact_solves,
    folds,
    handovers,
    path_problem,
    structures,
    touches,
    widths,
)
from auto_optimal_control.route.contexts import (
    EXACT_REJECTED,
    STEP_FAILED_RESCUE,
    STEP_FAILED_SPLIT,
    ExactContext,
    Rescued,
    Retry,
    StepContext,
    Turn,
)

if TYPE_CHECKING:
    from auto_optimal_control.route.contexts import ExactHit, Rescue


def step_point(ctx: "StepContext", s: float) -> tuple[float, NDArray[np.float64]]:
    """The weight and the offsets at a point of the step's leg.

    Parameters
    ----------
    ctx : StepContext
        What the rule sees of the step.
    s : float
        Where on the leg.

    Returns
    -------
    tuple[float, NDArray[np.float64]]
        The weight, as its log10, and the offsets.
    """
    le0, off0, le1, off1 = ctx.leg
    return le0 + s * (le1 - le0), off0 + s * (np.asarray(off1) - off0)


class SplitStep:
    """Rule R25: the settle located the split inside the step; the step ends there."""

    name, hook, fires = None, STEP_FAILED_SPLIT, False   # R25's switch is checked by the settle

    def act(self, ctx: StepContext) -> "Retry | None":
        """A retry that ends at the split that was located."""
        if ctx.outcome != "settle failed: density negative":
            return None
        split_at = ctx.state.split_at
        if split_at is None:
            return None
        ctx.solver.diagnostics.fired("R25")
        ctx.solver.log.detail(f"    split located at {split_at:.2f} of the step")
        return Retry((ctx.f - ctx.frac) * split_at)


class ArcsToTheEnds:
    """At the leg's end with the offsets at zero: arcs that reach the ends are run out
    to them (``structures.end_structure``), once per structure."""

    name, hook, fires = None, STEP_FAILED_RESCUE, False

    def act(self, ctx: StepContext) -> "Rescue | None":
        """The structure with arcs next to the motion's ends run out to them."""
        solver = ctx.solver
        key_ = tuple(map(tuple, ctx.arcs))
        if ctx.f < 1.0 or np.any(ctx.leg[3]) or key_ in ctx.ended:
            return None
        ctx.ended.add(key_)
        converted = structures.end_structure(ctx.sh0, ctx.v0)
        if converted is None:
            return None
        le, off = step_point(ctx, ctx.f)
        from auto_optimal_control.route.constants import FAILURES
        try:
            sh, r = ctx.solve_structure(*converted, ctx.v0[:ctx.sh0.n_base], le, off)
            solver.log.detail(f"  arcs run out to the ends: residual {r.residual_norm:.1e}")
            done = ctx.settle(sh, r, le, off) if r.success else None
        except FAILURES as exc:
            solver.log.detail(f"  arcs run out to the ends: {exc}")
            done = None
        return None if done is None else Rescued(done, ctx.f, le, off)


class DeathSteps:
    """Rule R17 (Lemma E): when a step fails while an arc shrinks, extrapolate w^2
    (linear in s) to the arc's death and step past it without the arc."""

    name, hook, fires = "R17", STEP_FAILED_RESCUE, True

    def act(self, ctx: StepContext) -> "Rescue | None":
        """A step past the death of an arc, without the arc."""
        solver = ctx.solver
        prev = ctx.prev
        if prev is None or prev[2] != ctx.arcs or ctx.theta_far is not None:
            return None
        from auto_optimal_control.route.constants import FAILURES
        for drop, s_star in widths.death_points(solver.family.kr, ctx.sh0, prev[1], ctx.v0, prev[0], ctx.frac, ctx.f):
            fd = min(s_star + 0.25 * (s_star - ctx.frac), ctx.f)
            le_d, off_d = step_point(ctx, fd)
            arcs_d, vals_d = arc_values.arcs_of(ctx.sh0, ctx.v0)
            arcs_d = arcs_d[:drop] + arcs_d[drop + 1:]
            vals_d = vals_d[:drop] + vals_d[drop + 1:]
            try:
                sh, r = ctx.solve_structure(arcs_d, vals_d, ctx.v0[:ctx.sh0.n_base], le_d, off_d)
                done = ctx.settle(sh, r, le_d, off_d) if r.success else None
            except FAILURES:
                done = None
            solver.log.detail(f"    arc {drop} dies at {s_star:.6f}: "
                              + ("stepped past it" if done is not None else "no"))
            if done is not None:
                return Rescued(done, fd, le_d, off_d)
        return None


class WidthSteps:
    """Rule R2 (Lemma E): steps in s stall at a birth or death; a step in the young
    arc's width is regular there."""

    name, hook, fires = "R2", STEP_FAILED_RESCUE, False

    def act(self, ctx: StepContext) -> "Rescue | None":
        """A step in a young arc's width, once the step has become very small."""
        solver = ctx.solver
        if not ctx.ds < 1e-3:
            return None
        from auto_optimal_control.route.constants import FAILURES
        def point(sv: float) -> tuple[float, NDArray[np.float64]]:
            return step_point(ctx, sv)
        for vw, fw, drop in widths.width_moves(solver, ctx.sh0, ctx.v0, ctx.frac, point, ctx.path_tol):
            le_w, off_w = point(fw)
            try:
                arcs_w, vals_w = arc_values.arcs_of(ctx.sh0, vw)
                if drop is not None:
                    arcs_w = arcs_w[:drop] + arcs_w[drop + 1:]
                    vals_w = vals_w[:drop] + vals_w[drop + 1:]
                sh, r = ctx.solve_structure(arcs_w, vals_w, vw[:ctx.sh0.n_base], le_w, off_w)
                done = ctx.settle(sh, r, le_w, off_w) if r.success else None
            except FAILURES:
                done = None
            if done is not None:
                return Rescued(done, fw, le_w, off_w)
        return None


class TieRetry:
    """Rule R39: a reorder that crossed back left a tie; the same step, with it."""

    name, hook, fires = "R39", STEP_FAILED_RESCUE, False

    def act(self, ctx: StepContext) -> "Rescue | None":
        """A retry with two nearly coincident junctions tied."""
        return Retry(ctx.ds) if handovers.tie_locked(ctx.solver, ctx.sh0, ctx.v0) else None


class FoldTurn:
    """Rule R44 (Lemma X): a fold; the solution curve goes on along the other order's
    branch with the step decreasing. ``advance`` follows it; this decides."""

    name, hook, fires = None, STEP_FAILED_RESCUE, False   # the fold is taken from state always

    def act(self, ctx: StepContext) -> "Rescue | None":
        """A turn onto the other order's branch of a fold."""
        solver = ctx.solver
        state = ctx.state
        fold, state.fold = state.fold, None
        if fold is None or state.fold_count >= solver.settings.fold_turn_limit:
            return None
        state.fold_count += 1
        state.folds_seen.add(fold.key)
        le0, off0, le1, off1 = ctx.leg
        turned = folds.turn_back(solver, fold, ctx.frac, ctx.f, le0, off0, le1, off1,
                                 ctx.solve_structure, ctx.settle, state)
        return Turn() if turned else None


class CollapsedTouches:
    """Rule R20 (Lemma Q): an order-1 touch stands in for an arc too short to solve on
    the route; the exact problem gets the arc, centred on it with the touch's jump.
    Returns ``(hit, arcs)``."""

    name, hook, fires = None, EXACT_REJECTED, False   # counted as "R20 exact" below

    def act(self, ctx: ExactContext) -> "tuple[ExactHit, Sequence[tuple[str, int]] | None] | None":
        """An exact solve with each order-1 touch made a short arc."""
        solver = ctx.solver
        sh, v = ctx.sh, ctx.v
        if not solver.settings.collapsed_touches:
            return None
        for arcs_x, values_x in touches.touch_arcs(solver.family.kr, sh, v):
            entries_x, vals_x = structures.mas_entries(solver, arcs_x, values_x)
            v_x = path_problem.smoothed(solver, entries_x, None, ctx.state.off).pack_arcs(v[:sh.n_base], vals_x)
            hit = exact_solves.exact_jump(solver, entries_x, v_x, ctx.tol)
            if hit is not None:
                solver.diagnostics.fired("R20 exact")
                return hit, arcs_x
        return None


class ExactSplitsAndBirths:
    """Rules R21 (Lemma H: the rejected solution split where its multiplier rises,
    settled on the route, and tried again) and R32 (the violation the exact check
    sees, brought in as births). Returns ``(hit, None)``."""

    name, hook, fires = None, EXACT_REJECTED, False

    def act(self, ctx: ExactContext) -> "tuple[ExactHit, Sequence[tuple[str, int]] | None] | None":
        """An exact solve after splitting a rising arc or bringing in a violated limit."""
        solver = ctx.solver
        on = solver.settings
        if ctx.depth >= 2 or not ((on.exact_splits and on.split_rising) or on.exact_births):
            return None
        hit = ctx.split_exact(ctx.depth)
        return None if hit is None else (hit, None)
