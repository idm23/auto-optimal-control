"""The rules that settle a step's solution: the monitors of the next event."""

from typing import TYPE_CHECKING

import numpy as np

from auto_optimal_control.route import (
    arc_values,
    births,
    event_margins,
    folds,
    handovers,
    junctions,
    sampling,
    splits,
    structures,
)
from auto_optimal_control.route.contexts import SETTLE, SETTLE_START, Accept, Reject, Repair, SettleContext

if TYPE_CHECKING:
    from auto_optimal_control.route.contexts import Verdict


class SplitLocation:
    """Rule R25 (V2, with V2'): the step crossed a split, an arc's density turned
    negative inside it; a shorter step, to the event, before any repair."""

    name, hook, fires = "R25", SETTLE_START, False   # counted where the step is cut

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Reject a step with a split inside it, and locate the split."""
        solver = ctx.solver
        state = ctx.state
        if ctx.changed:
            return None
        theta = event_margins.split_fraction(solver, state.shoot, state.v, ctx.sh, ctx.r.v,
                                             too_far=solver.settings.locate_tol)
        if theta is None:
            return None
        state.split_at = theta
        return Reject("density negative")


class OrderMonitor:
    """Rule R30 (V1's order monitor), with R38 (coincident junctions, either order)
    and R39 (a reorder that crosses back is one junction: the step again, tied)."""

    name, hook, fires = None, SETTLE, False

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Reject or reorder a solution whose junctions have crossed."""
        solver = ctx.solver
        sh, r = ctx.sh, ctx.r
        back = junctions.order_crossing(sh, r.v) if solver.settings.watch_order else 0.0
        if 0.0 < back <= junctions.coincide(solver):
            solver.diagnostics.fired("R38")
            back = 0.0
        ctx.crossed = back > 0.0
        if not ctx.crossed:
            return None
        solver.diagnostics.fired("R30")
        if back > solver.settings.locate_tol and not ctx.changed:
            solver.log.detail(f"    junctions crossed by {back:.1e} of T: a shorter step")
            return Reject("junctions crossed")
        ctx.reorders += 1
        if ctx.reorders > 2:
            solver.log.detail("    the reorder crosses back: not settled")
            if solver.settings.handover_ties:
                handovers.tie_crossing(solver, sh, r.v)
            return Reject("reorder did not settle")
        return None


class FoldMonitor:
    """Rule R44 (Lemma X): out of order at a fold; the route turns there."""

    name, hook, fires = "R44", SETTLE, True

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Reject a crossed solution at a fold, and record the fold."""
        from auto_optimal_control.arcs.multi_arc import MultiArcShooting
        solver = ctx.solver
        sh, r, state = ctx.sh, ctx.r, ctx.state
        if (state.backward or not isinstance(sh, MultiArcShooting)
                or sh.in_order(r.v, junctions.coincide(solver))):
            return None
        fold = folds.fold_check(solver, ctx.history, sh, r, ctx.le, ctx.off, state.leg_dir)
        if fold is None or fold.key in state.folds_seen:
            return None
        state.fold = fold
        return Reject("fold (Lemma X)")


class History:
    """Records the round's solution for R44 (always passes)."""

    name, hook, fires = None, SETTLE, False

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Record the solution; never answers."""
        ctx.history.append((ctx.sh, ctx.r))
        return None


class ViolationMonitor:
    """V1's peak monitor: a limit violated off its arcs. Too far in: a shorter step
    (and R16 locates the birth). After a change of structure, or within the
    tolerance: brought in (``births.activate``: births, R5, R6, R12, R26)."""

    name, hook, fires = None, SETTLE, False

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Reject a step that overshot a birth, or repair by bringing the limit in."""
        solver = ctx.solver
        sh, r = ctx.sh, ctx.r
        if ctx.crossed:
            return None
        viol = sampling.free_violations(solver, sh, r.v, ctx.scale)
        if not viol:
            return None
        scale = ctx.scale
        worst = max(peak / scale[c] for c, _, _, peak in viol)
        if worst > solver.settings.locate_tol and not ctx.changed:
            solver.log.detail("    violation too large: a shorter step ("
                              + ", ".join(f"{solver.family.kr.CONSTRAINT_NAMES[c]} {peak / scale[c]:.1e}"
                                          f" at [{a:.5f}, {b:.5f}]" for c, a, b, peak in viol) + ")")
            over = {}
            for c, _, _, peak in viol:
                over[c] = max(over.get(c, -np.inf), peak / scale[c])
            ctx.state.overshoot = over
            return Reject("violation too large")
        arcs_now = arc_values.arcs_of(sh, r.v)[0]
        if ctx.last is not None and ctx.last[0] == arcs_now and 1e-4 > worst > 0.5 * ctx.last[1]:
            # The same structure again, and the violation did not shrink: the path
            # tolerance at a tangential junction, not a missing arc.
            return Accept()
        ctx.last = (arcs_now, worst)
        return Repair(births.activate(solver, sh, r.v, viol))


class DeadArcMonitor:
    """Arcs that are dead (``structures.retire``: the density and width monitors), then R18's
    split of a rising multiplier (at most three times per structure; optional)."""

    name, hook, fires = None, SETTLE, False

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Repair by removing a dead arc, or by splitting one whose multiplier rises."""
        solver = ctx.solver
        sh, r = ctx.sh, ctx.r
        dead = structures.retire(solver, sh, r.v)
        if dead is not None:
            return Repair([dead])
        if not solver.settings.split_rising:
            return None
        dead = splits.split_rising(solver, sh, r.v)
        if dead is None:
            return None
        k = ctx.key(*dead[0])
        if ctx.tried_splits.get(k, 0) >= 3:
            return None
        ctx.tried_splits[k] = ctx.tried_splits.get(k, 0) + 1
        return Repair(dead, optional=True)


class BoundMonitor:
    """The bound monitor (controls past their bounds on arcs); nothing left to
    repair: the solution is consistent."""

    name, hook, fires = None, SETTLE, False

    def act(self, ctx: SettleContext) -> "Verdict | None":
        """Accept, or repair an overlap whose riding control leaves its bounds."""
        options = structures.bound_options(ctx.sh, ctx.r.v)
        return Accept() if options is None else Repair(options)
