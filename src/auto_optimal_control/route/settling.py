"""Repairing the structure at one point of the route until its solution is consistent."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Accept, Reject, SettleContext

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.active_set import ActiveSetRun


def settle(
    run: "ActiveSetRun",
    sh: MultiArcShooting | SingleShooting,
    r: "ShootingSolution",
    le: float,
    off: NDArray[np.float64],
    changed: bool = False,
) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None":
    """Bring in violated limits and retire dead arcs until the solution at
    (le, off) is consistent; ``(shoot, sol)`` or None. ``changed``: the
    structure was just changed, so a large violation is that change's doing.

    Parameters
    ----------
    run : ActiveSetRun
        The route's run.
    sh : MultiArcShooting | SingleShooting
        The shooting problem.
    r : ShootingSolution
        Its solution.
    le : float
        Log10 of the weight the route moves.
    off : NDArray[np.float64]
        Offset of each limit.
    changed : bool, default False
        Whether the structure was just changed.

    Returns
    -------
    tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None
        The consistent solution, or ``None``.
    """
    h = run.homotopy
    # hook: settle (pipeline.py): the step's monitors, each passing, rejecting the
    # step with a reason, accepting it, or proposing structures to repair it.
    ctx = SettleContext(h, run.state, sh, r, le, off, changed, run.scale, run.tried_splits, run.key)
    verdict = h.pipelines.settle_start.first(ctx)
    if isinstance(verdict, Reject):
        run.state.why = verdict.why
        return None
    visits = {}                    # Rule R94: structures this settle has reached
    orders = []                    # Rule R98: the event orders of its rounds
    for _ in range(2 * h.nc + 4):
        if getattr(h, "cycle_ties", False) and changed and isinstance(sh, MultiArcShooting):
            orders.append(h._event_labels(sh))
            pairs = h._swapped_pairs(orders)
            if pairs:
                # Rule R98: the rounds alternate two orders that differ by
                # adjacent junctions of different limits trading places: each
                # order's solution puts them the other way, so they are one
                # instant. Tie them (R39's rows) and solve this structure again.
                for a, b in pairs:
                    h._ties.update({(a, b), (b, a)})
                h.diagnostics.fired("R98")
                n = h.kr.CONSTRAINT_NAMES
                h._detail("    R98: " + ", ".join(
                    f"{a[0]}:{n[a[1]]} = {b[0]}:{n[b[1]]}" for a, b in pairs)
                    + " (one instant)")
                arcs_t, values_t = h._arcs_of(sh, r.v)
                base_t = r.v[:sh.n_base]
                try:
                    nsh, nr = run.solve_structure(arcs_t, values_t, base_t, le, off)
                except FAILURES:
                    pass
                else:
                    if nr.success:
                        sh, r = nsh, nr
                        orders = []
        if ((getattr(h, "settle_cycles", False)
             or getattr(h, "degenerate_points", False)) and changed):
            # R94, and R101's guarantee: a structure reached a third time stops.
            k_now = run.key(*h._arcs_of(sh, r.v))
            visits[k_now] = visits.get(k_now, 0) + 1
            if visits[k_now] > 2:
                # A structure reached a third time: the repairs cycle (the two
                # orders of crossed junctions, a birth and its merge), and the
                # rounds left would repeat them. The step is shortened instead.
                h.diagnostics.fired("R94")
                run.state.why = "structure changes did not settle"
                return None
        ctx.sh, ctx.r, ctx.changed = sh, r, changed
        verdict = h.pipelines.settle.answer(ctx)
        if isinstance(verdict, Reject):
            run.state.why = verdict.why
            return None
        if isinstance(verdict, Accept):
            return sh, r
        options, optional = verdict.options, verdict.optional
        base = r.v[:sh.n_base] if isinstance(sh, MultiArcShooting) else r.v
        options = [o for o in options if run.key(*o) not in run.banned]
        if h.parallel > 1 and options and not optional:
            hit = h._speculate(options, base, le, off, run.solve_structure, run.state)
            if hit is None:
                run.state.why = "no structure converged"
                return None
            (arcs, values), nsh, nr = hit
            h._detail(f"    try in parallel: {h._mas_entries(arcs, values, True)[0]}")
            sh, r = nsh, nr
            changed = True
            h._say(f"  structure: {h._names(arcs)}")
            continue
        for arcs, values in options:
            if run.key(arcs, values) in run.banned:
                continue
            try:
                nsh, nr = run.solve_structure(arcs, values, base, le, off)
            except FAILURES as exc:
                h._detail(f"    try {h._mas_entries(arcs, values, True)[0]}: {exc}")
                continue
            h._detail(f"    try {h._mas_entries(arcs, values, True)[0]}: "
                      f"residual {nr.residual_norm:.1e}")
            if nr.success and optional and h.split_must_resolve \
                    and not h._split_resolved(nsh, nr.v):
                # Rule R28: a split that leaves the rise (or closes its gap) has
                # not continued the event (V4); the next option is tried.
                h.diagnostics.fired("R28")
                h._detail("    the split leaves the multiplier rising: not taken")
                continue
            if nr.success:
                break
        else:
            if optional:
                return sh, r
            run.state.why = "no structure converged"
            return None
        sh, r = nsh, nr
        changed = True
        h._say(f"  structure: {h._names(arcs)}")
    run.state.why = "structure changes did not settle"
    return None
