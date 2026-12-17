"""Steps of the active-set route towards a target weight and offsets."""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route import arc_values, event_margins, tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import LegMemory, Rescued, Retry, StepContext, Turn
from auto_optimal_control.route.step_guesses import StepTry, try_guesses

if TYPE_CHECKING:
    from auto_optimal_control.route.active_set import ActiveSetRun
    from auto_optimal_control.route.contexts import RoutePoint


def advance(
    run: "ActiveSetRun",
    target_le: float,
    target_off: NDArray[np.float64],
    on_step: Callable[[], bool] | None = None,
    ds_min: float = 1e-6,
    turn_to: tuple[float, NDArray[np.float64]] | None = None,
    backward: bool = False,
) -> bool:
    """Move the route towards a target along a straight line.

    Rule R44 turns at a fold towards ``turn_to``, following the solution curve by
    arclength.

    Parameters
    ----------
    run : ActiveSetRun
        The route's run.
    target_le : float
        Log10 of the weight at the target.
    target_off : NDArray[np.float64]
        The offsets there.
    on_step : Callable[[], bool] | None, default None
        Called after each accepted step; a true answer ends the run.
    ds_min : float, default 1e-06
        The least step.
    turn_to : tuple[float, NDArray[np.float64]] | None, default None
        The line's other end (default: the start).
    backward : bool, default False
        This run goes against the route, so reaching its end means the curve does not lead on.

    Returns
    -------
    bool
        Whether the target was reached; if not, the route stands at the last solution.
    """
    solver = run.solver
    le0, off_start = run.state.le, run.state.off.copy()
    frac: float = 0.0
    ds: float = 0.25
    prev: RoutePoint | None = None      # the solution before
    prev2: RoutePoint | None = None     # Rule R48: the solution before prev
    memory = LegMemory()           # the leg's own state for path rules (R46)
    leg_dir = (target_le - le0, np.asarray(target_off, dtype=float) - off_start)
    run.state.leg_dir = leg_dir
    while frac < 1.0:
        if (run.state.solves > run.max_solves or ds < ds_min
                or time.perf_counter() > run.deadline or run.stalled()):
            solver.diagnostics.step("stalled" if ds < ds_min else "out of budget")
            return False
        f: float = min(frac + ds, 1.0)
        le: float = le0 + f * (target_le - le0)
        off: NDArray[np.float64] = off_start + f * (target_off - off_start)
        sh0, v0 = run.state.shoot, run.state.v
        arcs, values = arc_values.arcs_of(sh0, v0)
        ctx = StepContext(solver, frac, f, ds, ds_min, v0, arcs, prev, prev2,
                          moves_weight=target_le != le0, memory=memory, sh0=sh0,
                          leg=(le0, off_start, target_le, target_off), path_tol=run.path_tol,
                          state=run.state, solve_structure=run.solve_structure, settle=run.settle, ended=run.ended)
        memory.pred_order = None
        guesses = [g for got in solver.pipelines.predict.collect(ctx) for g in got]    # hook: predict
        pred_order = memory.pred_order           # R95's, on its guess
        # Below the floor, and within three halvings of the leg's ds_min, a
        # step is solved as without the rule (the fallback solver included).
        # Rule R96 steers with R95's order down to three halvings of ds_min.
        kantorovich = solver.settings.kantorovich_steps and pred_order
        floor = (8 * ds_min if kantorovich
                 else max(solver.settings.contraction_floor, 8 * ds_min)
                 if solver.settings.contraction_steps else np.inf)
        steered = f - frac > floor
        step = StepTry(ds, f, le, off)
        try_guesses(run, ctx, step, guesses, values, pred_order, steered)
        ds, f, le, off = step.ds, step.f, step.le, step.off
        done, outcome, attempt = step.done, step.outcome, step.attempt
        theta_far, theta_done = step.theta_far, step.theta_done
        solver.diagnostics.step(outcome)
        located = None
        if (done is None and solver.settings.locate_births
                and outcome == "settle failed: violation too large"):
            exact = None
            if solver.settings.exact_tangents:
                # The margins' exact rates at the step's start (R95's tangent).
                dle_ = target_le - le0
                doff_ = np.asarray(target_off, dtype=float) - off_start
                try:
                    tan = tangents.exact_tangent(solver, sh0, v0, dle_, doff_)
                    if tan is not None:
                        exact = event_margins.margin_rates(solver, sh0, v0, arc_values.arcs_of(sh0, v0)[0], tan,
                                                           dle_, doff_)
                except FAILURES:
                    exact = None
            located = event_margins.birth_fraction(solver, sh0, v0, run.state.overshoot, run.scale,
                                                   target=0.2 * solver.settings.locate_tol, exact=exact,
                                                   span=f - frac)
        if done is None:
            ctx.f, ctx.ds, ctx.outcome, ctx.located = f, ds, outcome, located
            ctx.theta_far, ctx.sh0 = theta_far, sh0
            split = solver.pipelines.step_failed_split.first(ctx)   # hook: R25
            if split is not None:
                ds = split.ds
                continue
        if done is None and attempt is not None and solver.settings.snapshot_dir is not None:
            cur_arcs, cur_vals = arc_values.arcs_of(sh0, v0)
            solver.diagnostics.snapshot(solver.settings.snapshot_dir, solver.settings.snapshot_tag, outcome, {
                "params": np.array(solver.params, dtype=float), "path_tol": run.path_tol,
                "frac": frac, "f": f, "ds": ds,
                "before": {"arcs": cur_arcs, "values": cur_vals,
                           "base": v0[:sh0.n_base], "le": run.state.le, "off": run.state.off.copy()},
                "attempt": {"arcs": attempt[0][0], "values": attempt[0][1], "base": attempt[1],
                            "le": le, "off": np.array(off, dtype=float)}})
        if done is None:
            # hook: step failed: rescue (ends, R17, R2, R39, R44)
            rescue = solver.pipelines.step_failed_rescue.first(ctx)
            if isinstance(rescue, Retry):
                ds = rescue.ds
                continue
            if isinstance(rescue, Turn):
                # The curve goes on the other way: towards this line's other end,
                # turning again at the next fold (arclength continuation).
                other_le, other_off = turn_to if turn_to is not None else (le0, off_start)
                return run.advance(other_le, other_off, on_step, ds_min,
                                   turn_to=(target_le, np.asarray(target_off, dtype=float)),
                                   backward=not backward)
            if isinstance(rescue, Rescued):
                run.state.fold = None
                done, f, le, off = rescue.done, rescue.f, rescue.le, rescue.off
        if done is None:
            # hook: step failed: size (R16, R37, R46, halving)
            ctx.f, ctx.ds, ctx.located, ctx.theta_far = f, ds, located, theta_far
            ds = solver.pipelines.step_failed_size.answer(ctx)
            continue
        prev2 = prev if prev is not None and prev[2] == arcs else None
        prev = (frac, v0, arcs)
        changed = arc_values.arcs_of(done[0], done[1].v)[0] != arcs
        if changed:
            # What to return to if this new structure leads nowhere.
            new_arcs, new_values = arc_values.arcs_of(done[0], done[1].v)
            run.checkpoints.append((run.state.snapshot(), run.key(new_arcs, new_values)))
        run.state.shoot, run.state.v, run.state.le, run.state.off = done[0], done[1].v, le, off
        tight = float(np.sum(np.asarray(off, dtype=float) / run.scale))
        if tight < run.state.best_tight - 1e-9:
            run.state.best_tight, run.state.progress_at = tight, time.perf_counter()
        if solver.settings.check_lemmas:
            from auto_optimal_control.symbolic.lemmas import check
            try:
                for lemma in check(done[0], done[1].v).failed():
                    solver.diagnostics.oracle(lemma)
            except FAILURES:
                solver.diagnostics.oracle("check failed")
        if changed:
            prev = None            # the structure changed: no secant across it
            prev2 = None
            run.state.progress_at = time.perf_counter()     # progress, for R15
        # hook: step accepted: size (R46, R37, growth)
        ctx.f, ctx.ds, ctx.changed, ctx.theta_done = f, ds, changed, theta_done
        ctx.steered = f - frac > floor
        frac, ds = f, solver.pipelines.step_accepted_size.answer(ctx)
        ctx.ds, ctx.state = ds, run.state
        caps = []                                           # hook: R64, R97
        for rule in solver.pipelines.step_accepted_cap.active(solver.settings):
            got = rule.act(ctx)
            if got is not None:
                caps.append(got)
                if rule.name is not None and rule.fires:
                    solver.diagnostics.fired(rule.name)
        cap = min(caps) if caps else None
        if cap is not None:
            ctx.memory.natural = ds         # R65: the step before the cap
            ds = max(cap, ds_min)
        if on_step is not None and on_step():
            return True
    if backward:
        solver.log.detail("    R44: the curve led back to the start of the leg")
        return False
    return True
