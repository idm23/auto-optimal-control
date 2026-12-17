"""Trying the exact problem from the route's current structure."""

import time
from typing import TYPE_CHECKING

import numpy as np

from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import ExactContext
from auto_optimal_control.route.results import Solved, Step

if TYPE_CHECKING:
    from auto_optimal_control.route.active_set import ActiveSetRun


def try_exact(run: "ActiveSetRun", depth: int = 0) -> bool:
    """Solve the exact problem from the route's solution, and repair it if it is turned down.

    Parameters
    ----------
    run : ActiveSetRun
        The route's run.
    depth : int, default 0
        How many splits have been tried.

    Returns
    -------
    bool
        Whether an exact extremal was accepted.
    """
    h = run.homotopy
    sh, v = run.state.shoot, run.state.v
    h._last_rejected = None
    arcs, values = h._arcs_of(sh, v)
    entries, _ = h._mas_entries(arcs, values, names=True)
    step = Step(run.log_eps_min + run.s_max - run.state.le if h.bang_bang else 0.0,
                10.0 ** run.state.le if h.bang_bang else np.nan, np.zeros(h.nc),
                0.0, candidates=1, structure=tuple(entries))
    run.steps.append(step)
    hit = h._exact_jump(entries, v, run.tol)
    ectx = ExactContext(h, run.state, sh, v, run.tol, depth, run.split_exact)
    if hit is None:
        # hook: exact rejected, its first part (R20); R21 and R32 come after the
        # verdict is said, as they always have.
        got = h.pipelines.exact_rejected.rules[0].act(ectx)
        if got is not None:
            hit, got_arcs = got
            if got_arcs is not None:
                arcs = list(got_arcs)
    h._say(f"active set at eps = {step.eps:.3g}: {h._names(arcs)}, "
           f"exact {'accepted' if hit else 'not accepted'}")
    if hit is None:
        for rule in h.pipelines.exact_rejected.rules[1:]:
            got = rule.act(ectx)
            if got is not None:
                hit = got[0]
                break
    if hit is not None:
        step.accepted = True
        run.found.append(hit)
        return True
    return False


def split_exact(run: "ActiveSetRun", depth: int) -> Solved | None:
    """Rule R21: the last exact solution rejected for a rising multiplier, split
    where it rises (Lemma H, as R5), settled on the route and tried again.

    Parameters
    ----------
    run : ActiveSetRun
        The route's run.
    depth : int
        How many splits have been tried.

    Returns
    -------
    Solved | None
        The cost, the shooting problem and the solution; or ``None``.
    """
    h = run.homotopy
    rejected = h._last_rejected
    if rejected is None or time.perf_counter() > run.deadline:
        return None
    xs, xsol, why = rejected
    try:
        if why == "mu rises (Lemma H)" and h.exact_splits and h.split_rising:
            options = h._split_rising(xs, xsol.v) or []
        elif why == "limit violated off its arcs" and h.exact_births:
            # Rule R32: the violation the exact check sees, brought in as the
            # route brings in any violation (births, widenings, R26). It is
            # below what the route resolves, so the options go to the exact
            # solve directly (order-1 touches as R20's short arcs).
            viol = h._free_violations(xs, xsol.v, run.scale, floor=1e-7)
            options = h._activate(xs, xsol.v, viol) if viol else []
            for arcs_b, vals_b in options:
                h.diagnostics.fired("R32")
                tries = [(arcs_b, vals_b)]
                if any(kind == "touch" and h.kr.CONSTRAINT_ORDERS[c] == 1
                       for kind, c in arcs_b):
                    tries = h._touches_as_arcs(
                        arcs_b, vals_b, xs.unpack(xsol.v)[3] - xs.t0)
                for arcs_x, vals_x in tries:
                    entries_x, ev_x = h._mas_entries(arcs_x, vals_x)
                    v_x = h._smoothed(entries_x, None, run.state.off).pack_arcs(
                        xsol.v[:xs.n_base], ev_x)
                    hit = h._exact_jump(entries_x, v_x, run.tol)
                    if hit is not None:
                        return hit
            return None
        else:
            return None
    except FAILURES:
        return None
    saved = run.state.snapshot()
    for arcs_s, vals_s in options:
        try:
            sh, r = run.solve_structure(arcs_s, vals_s, xsol.v[:xs.n_base], run.state.le,
                                        run.state.off)
        except FAILURES as exc:
            h._detail(f"  exact split: {exc}")
            continue
        h._detail(f"  exact split {h._mas_entries(arcs_s, vals_s, True)[0]}: "
                  f"residual {r.residual_norm:.1e}")
        # The split moves the motion: a violation it causes is brought in as it
        # is, as after any structure change (there is no step to shorten).
        done = run.settle(sh, r, run.state.le, run.state.off, changed=True) if r.success else None
        if done is None:
            continue
        h.diagnostics.fired("R21")
        run.state.shoot, run.state.v = done[0], done[1].v
        if run.try_exact(depth + 1):
            return run.found.pop()     # the caller records it
        run.state.restore(saved)
    return None
