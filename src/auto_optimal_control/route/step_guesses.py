"""One step of a leg, solved from each of its guesses in turn."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.route import arc_values, reports, widths
from auto_optimal_control.route.constants import FAILURES

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ArcValues, ShootingSolution
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.route.active_set import ActiveSetRun
    from auto_optimal_control.route.contexts import StepContext
    from auto_optimal_control.route.results import Structure


@dataclass
class StepTry:
    """A step being solved: where it ends, and what its guesses led to.

    The end is ``f`` on the leg, with the weight's log10 ``le`` and the offsets ``off``
    there; rule R50 may bring it nearer.
    """

    ds: float
    f: float
    le: float
    off: NDArray[np.float64]
    done: "tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None" = None
    outcome: str = "no guess"
    attempt: "tuple[Structure, NDArray[np.float64]] | None" = None    # the last one tried
    theta_far: tuple[float | None, int] | None = None     # R37: (theta, order) of a step too long
    theta_done: tuple[float | None, int] | None = None    # (theta, order) of the step that settled


def try_guesses(
    run: "ActiveSetRun",
    ctx: "StepContext",
    step: StepTry,
    guesses: Sequence[NDArray[np.float64]],
    values: "list[ArcValues]",
    pred_order: int | None,
    steered: bool,
) -> None:
    """Solve a step from its guesses in turn, until one settles or rules the others out.

    Parameters
    ----------
    run : ActiveSetRun
        The route's run.
    ctx : StepContext
        The step, as its rules see it.
    step : StepTry
        The step's end; what the guesses led to is recorded in it.
    guesses : Sequence[NDArray[np.float64]]
        The guesses of the unknowns at the step's end.
    values : list[ArcValues]
        The arcs' values at the step's start.
    pred_order : int | None
        The order of the first guess's predictor, where R95 made it.
    steered : bool
        Whether Newton's contraction steers the step (R37).
    """
    solver = run.solver
    sh0 = ctx.sh0
    for gi, g in enumerate(guesses):
        order = 2 if len(guesses) > 1 and gi == 0 else 1
        if gi == 0 and pred_order:
            order = pred_order
        base = g[:sh0.n_base]
        vals = arc_values.arcs_of(sh0, g)[1] if ctx.arcs else values
        step.attempt = ((list(ctx.arcs), vals), base)
        before = dict(solver.diagnostics.evaluations)
        run.state.why = None
        try:
            if _solve_guess(run, ctx, step, vals, base, order, steered, before):
                return
        except FAILURES as exc:
            solver.log.detail(f"  step to {step.f:.6f} (ds {step.ds:.1e}): {exc}")
            step.done = None
            step.outcome = f"raised: {getattr(exc, 'failure', type(exc).__name__)}"
        if step.done is not None or run.state.why == "density negative":
            return                 # solved, or the split is inside the step
        if (solver.settings.one_converged
                and step.outcome in ("settle failed: violation too large",
                                     "settle failed: junctions crossed")):
            # Rule R99: a guess converged and the step overshoots an event.
            # The solution is isolated (J regular at it), so the other guesses
            # converge to it too or not at all: the step is shortened at once.
            solver.diagnostics.fired("R99")
            return


def _solve_guess(
    run: "ActiveSetRun", ctx: "StepContext", step: StepTry, vals: "list[ArcValues]",
    base: NDArray[np.float64], order: int, steered: bool, before: dict[str, int],
) -> bool:
    """Solve and settle a step from one guess; whether that ends the trying at once."""
    solver = run.solver
    f, ds = step.f, step.ds
    try:
        solver.memory.reject_theta = solver.settings.contraction_reject if steered else None
        sh, r = run.solve_structure(ctx.arcs, vals, base, step.le, step.off)
    finally:
        solver.memory.reject_theta = None
    theta = r.contraction
    if r.too_far:
        step.theta_far = (theta, order)
        solver.diagnostics.fired("R37")
        solver.log.detail(f"  step to {f:.6f} (ds {ds:.1e}): too long for "
                          f"Newton (theta {theta:.2g})")
        step.outcome = "too far (R37)"
        return True                # the shorter step takes the predictor again
    solver.log.detail(f"  step to {f:.6f} (ds {ds:.1e}): residual "
                      f"{r.residual_norm:.1e}; junctions "
                      f"{reports.junction_text(solver.family.kr, sh, r.v)}")
    death = (widths.order2_death(solver.family.kr, ctx.sh0, ctx.v0, sh, r.v)
             if r.success and solver.settings.order2_deaths
             and ctx.arcs else None)
    if death is not None and _solve_at_death(run, ctx, step, sh, r, death):
        step.theta_done = (theta, order)
        return True
    step.done = run.settle(sh, r, step.le, step.off) if r.success else None
    if step.done is not None:
        step.theta_done = (theta, order)
    if r.success:
        step.outcome = ("converged" if step.done is not None
                        else f"settle failed: {run.state.why or 'other'}")
    elif r.residual_norm >= 1e5:
        new = {k: n - before.get(k, 0) for k, n in solver.diagnostics.evaluations.items()}
        worst = max(new, key=lambda k: new[k]) if any(new.values()) else "other"
        step.outcome = f"seed failed: {worst}"
    else:
        step.outcome = "not converged"
    return False


def _solve_at_death(
    run: "ActiveSetRun", ctx: "StepContext", step: StepTry,
    sh: "MultiArcShooting | SingleShooting", r: "ShootingSolution", death: tuple[int, float],
) -> bool:
    """Rule R50: end the step where an order-2 arc's width crossed zero; whether that solved.

    The width is linear in s (Lemma E''), so the death is at the secant's zero; there
    the arc is the touch with jump pi_1 (Lemma Z). The touch is solved just past the
    death, from the solution interpolated to it.
    """
    solver = run.solver
    frac, v0 = ctx.frac, ctx.v0
    le0, off_start, target_le, target_off = ctx.leg
    i_d, th_d = death
    fd = frac + th_d * (step.f - frac)
    fd = min(fd + 0.25 * (fd - frac), step.f)
    le_d = le0 + fd * (target_le - le0)
    off_d = off_start + fd * (target_off - off_start)
    v_d = np.asarray(v0) + th_d * (np.asarray(r.v) - np.asarray(v0))
    arcs, vals = arc_values.arcs_of(sh, v_d)
    arcs_d, vals_d = list(arcs), list(vals)
    val_i = vals_d[i_d]
    arcs_d[i_d] = ("touch", arcs_d[i_d][1])
    vals_d[i_d] = (0.5 * (val_i[0] + val_i[1]), float(np.atleast_1d(val_i[2])[0]))
    n_base = ctx.sh0.n_base
    try:
        sh_d, r_d = run.solve_structure(arcs_d, vals_d, v_d[:n_base], le_d, off_d)
        done = run.settle(sh_d, r_d, le_d, off_d) if r_d.success else None
    except FAILURES:
        done = None
    solver.log.detail(f"    arc {i_d} dies at {frac + th_d * (step.f - frac):.6f}"
                      f" (R50): touch at {fd:.6f} "
                      + ("solved" if done is not None else "not solved"))
    if done is None:
        return False
    solver.diagnostics.fired("R50")
    step.done, step.f, step.le, step.off = done, fd, le_d, off_d
    step.ds = fd - frac
    step.outcome = "converged"
    return True
