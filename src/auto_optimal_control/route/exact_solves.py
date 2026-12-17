"""Solving the exact problem from a structure, and judging the answer."""

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, NamedEntry
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, junctions, path_problem, reports, rises, splits, structures
from auto_optimal_control.route.constants import FAILURES, REPLAY_TOLERANCE, SEED_ACCEPT
from auto_optimal_control.route.numerics import root_budget, scaled_tolerance
from auto_optimal_control.route.results import HomotopySuccess, Solved

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.results import Step
    from auto_optimal_control.route.solver import Configured, Solver, Solving


def accept(solver: "Solver", shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution", tol: float) -> bool:
    """Whether an exact solution passes the checks it can make. A converged one
    that does not is counted in ``diagnostics.rejected`` by the check it failed.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    sol : ShootingSolution
        The solution.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    bool
        Whether it passes.
    """
    reason = verdict(solver, shoot, sol)
    if reason is not None and sol.success and np.isfinite(sol.residual_norm):
        solver.diagnostics.reject(reason)
        solver.memory.last_rejected = (shoot, sol, reason)
    return reason is None


def verdict(solver: "Configured", shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution") -> str | None:
    """None if an exact solution passes every check, else the check it fails.

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    sol : ShootingSolution
        The solution.

    Returns
    -------
    str | None
        The check, or ``None``.
    """
    if not sol.success or not np.isfinite(sol.residual_norm):
        return "not converged"
    if getattr(shoot.kernels, "N_SWITCHING", 0):
        # The solve's propagations carry the STM, whose error control takes shorter
        # steps; the residual alone is what the answer is replayed with. A switch
        # pair one of them steps over gives two different extremals (Observation O14).
        try:
            again = float(np.linalg.norm(shoot.residual(sol.v)))
        except FAILURES:
            again = np.inf
        if not again <= max(REPLAY_TOLERANCE, 100 * sol.residual_norm):
            return "replay disagrees"
    if sol.max_violation > 1e-7:
        return "limit violated off its arcs"
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return None
    if not shoot.in_order(sol.v, junctions.coincide(solver)):
        return "junctions out of order"
    try:
        d = shoot.diagnostics(sol.v)
    except FAILURES:
        return "diagnostics failed"
    small = 1e-7
    if any(nu < -small for nu in d.touch_nu):
        return "touch jump negative"
    if any(lo < -small * max(1.0, abs(hi)) for lo, hi in d.boundary_mu):
        return "mu negative (Lemma H)"
    # Order 1: mu = int_t^{t_out} eta with eta >= 0, so mu must not rise along an arc
    # (docs/notes/structure_certificates.md, Lemma H).
    # Order 2 (R36): mu is convex and ends at 0 with slope <= 0 (Lemma H2): the same.
    rising = (1, 2) if solver.settings.order2_rise else (1,)
    order1 = [q in rising for kind, _, q in shoot.arcs if kind == "boundary"]
    if any(o and rise > 1e-6 * max(1.0, abs(hi))
           for o, rise, (_, hi) in zip(order1, d.boundary_mu_rise, d.boundary_mu, strict=True)):
        return "mu rises (Lemma H)"
    if any(lo < -small * max(1.0, abs(hi)) for lo, hi in d.singular_legendre):
        return "Legendre condition"
    if any(w > 1e-6 for w in d.held_sign_violation.values()):
        return "held control sign"
    return None


def rebuilt(
    solver: "Solving", arcs: Sequence[tuple[str, int]], jac: float, sol: 'ShootingSolution', tangent: bool,
) -> Solved:
    """``(J, shoot, sol)`` for an exact answer a route already accepted: the exact
    problem's shooting for ``arcs``, with the route's solution.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    jac : float
        The cost.
    sol : ShootingSolution
        The solution.
    tangent : bool
        Whether its junctions use the tangential rows.

    Returns
    -------
    Solved
        The cost, the shooting problem and the solution.
    """
    shoot = path_problem.exact_shooting(solver, arcs)
    shoot.tangent_junctions = tangent
    return jac, shoot, sol


def exact_jump(
    solver: "Solver", arcs: Sequence[ArcEntry], v: NDArray[np.float64], tol: float, reorders: int = 0,
) -> "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None":
    """The exact problem's solve of structure ``arcs`` from ``v``: ``(J, shoot, sol)`` or None.

    Parameters
    ----------
    solver : Solver
        The solver.
    arcs : Sequence[ArcEntry]
        The structure's arcs.
    v : NDArray[np.float64]
        The unknowns.
    tol : float
        The residual's norm at convergence.
    reorders : int, default 0
        How many times the events have been reordered.

    Returns
    -------
    tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None
        The cost, the shooting problem and the solution; or ``None``.
    """
    kx = solver.family.exact_kernels
    tol_in, tol = tol, scaled_tolerance(tol, v)
    # A large problem's search has run on tangential junctions; if a control really does
    # jump at one, the rows that allow it are the ones to try next.
    for tangent in ((True, False) if kx.system.riding is not None else (False,)):
        try:
            shoot = path_problem.exact_shooting(solver, arcs)
            method = "lm" if arcs and kx.N_SWITCHING else "hybr"
            shoot.tangent_junctions = tangent
            if isinstance(shoot, MultiArcShooting) and shoot.structure.rides_an_end:
                sol = shoot.solve_damped(v, tol=tol, max_seconds=60.0)
            else:
                # A good path solution is one or two Newton steps away; MINPACK can
                # throw it far off, and takes many more evaluations to get there.
                sol = shoot.solve_newton(v, tol=tol) if solver.settings.exact_newton else None
                if sol is None or not sol.success:
                    sol = shoot.solve(v, method=method, tol=tol,
                                      budget=root_budget(method, 4 * solver.settings.attempt_evaluations))
                if not sol.success and method == "hybr" and kx.system.riding is not None:
                    other = shoot.solve_chord(v, tol=tol)
                    sol = other if other.residual_norm < sol.residual_norm else sol
            if not sol.success and sol.residual_norm < SEED_ACCEPT * tol:
                # (a single shooting has no damped solve: Newton's steps polish it)
                polished = (shoot.solve_damped(sol.v, tol=tol, max_steps=10, max_seconds=30.0)
                            if isinstance(shoot, MultiArcShooting)
                            else shoot.solve_newton(sol.v, tol=tol, max_iterations=10))
                if polished.residual_norm < sol.residual_norm:
                    sol = polished
                if not sol.success:
                    sol = replace(sol, success=True)   # stalled at the integrator's rounding
            if sol.success:
                sol = replace(sol, max_violation=shoot.max_violation(sol.v))
            if accept(solver, shoot, sol, tol):
                return path_problem.objective(solver, shoot, sol.v), shoot, sol
            solver.log.detail(f"  exact solve: residual {sol.residual_norm:.1e} (max |v| "
                              f"{np.abs(sol.v).max():.1e}), "
                              f"max violation {sol.max_violation:.1e}; {rejection(shoot, sol)}")
            if (solver.settings.exact_reorders and arcs and reorders < 2
                    and sol.success and isinstance(shoot, MultiArcShooting)
                    and not shoot.in_order(sol.v, junctions.coincide(solver))):
                # Rule R41: junctions of the exact solution crossed. Two events of
                # different limits pass each other transversally (E5), so the
                # structure with the events in the order of their times is the one
                # beyond the crossing; it is solved from this solution and judged as
                # any other.
                arcs_x, vals_x = arc_values.arcs_of(shoot, sol.v)
                entries_x, ev_x = structures.mas_entries(solver, arcs_x, vals_x)
                if list(entries_x) != list(arcs):
                    solver.diagnostics.fired("R41")
                    solver.log.detail("  exact solve: junctions crossed; the events in the "
                                      "order of their times")
                    seed = path_problem.exact_shooting(solver, entries_x).pack_arcs(sol.v[:shoot.n_base], ev_x)
                    hit = exact_jump(solver, entries_x, seed, tol_in, reorders + 1)
                    if hit is not None:
                        return hit
            if (solver.settings.exact_splits and arcs and reorders < 2 and sol.success
                    and isinstance(shoot, MultiArcShooting)):
                # Rule R103: the exact answer's only fault is a multiplier that rises on
                # an order-1 arc (Lemma H): that arc leaves the limit there. The route's
                # splits of it (R5, R27's gap, R18's trim) are offered to the exact
                # problem, each solved from this answer and judged as any other.
                d = shoot.diagnostics(sol.v)
                clean = (not np.any(np.asarray(d.free_arc_violation) > 1e-8)
                         and not np.any(np.asarray(d.boundary_bound_violation) > 1e-8))
                options_s = splits.split_rising(solver, shoot, sol.v) if clean else None
                if clean and not options_s:
                    # The rise is a jump at one instant (another limit's junction moves
                    # this one's multiplier up): the gap, the hand-over and the start
                    # there are the candidates.
                    solver.log.detail("  exact solve: R103 rises " + rises.rise_report(solver.family.kr, shoot, sol.v))
                    options_s = splits.jump_splits(solver.family.kr, shoot, sol.v)
                solver.log.detail(f"  exact solve: R103 {'clean' if clean else 'not clean'}, "
                                  f"{len(options_s or [])} splits offered")
                for arcs_s, vals_s in (options_s or [])[:6]:
                    entries_s, ev_s = structures.mas_entries(solver, arcs_s, vals_s)
                    solver.diagnostics.fired("R103")
                    solver.log.detail(f"  exact solve: R103 split {reports.names(solver.family.kr, arcs_s)}")
                    try:
                        seed = path_problem.exact_shooting(solver, entries_s).pack_arcs(sol.v[:shoot.n_base], ev_s)
                    except FAILURES:
                        continue
                    hit = exact_jump(solver, entries_s, seed, tol_in, reorders + 1)
                    if hit is not None:
                        return hit
        except FAILURES as exc:
            solver.log.detail(f"  exact solve failed: {exc}")
    return None


def rejection(shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution") -> str:
    """Why ``exact_solves.accept`` turned a converged solution down (for the log).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    sol : ShootingSolution
        The solution.

    Returns
    -------
    str
        The reason.
    """
    if not sol.success or not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return "not converged" if not sol.success else "rejected"
    try:
        d = shoot.diagnostics(sol.v)
    except FAILURES as exc:
        return f"diagnostics failed: {exc}"
    names = shoot.kernels.CONSTRAINT_NAMES
    violated = {names[c]: round(float(g), 6) for c, g in enumerate(d.free_arc_violation)
                if g > 1e-8}
    return (f"violated off their arcs {violated}, controls past their bounds on arcs "
            f"{np.round(d.boundary_bound_violation, 6).tolist()}, touch nu "
            f"{np.round(d.touch_nu, 6).tolist()}, mu rises "
            f"{[float(f'{x:.3g}') for x in d.boundary_mu_rise]}, mu ranges "
            f"{[(round(a, 6), round(b, 6)) for a, b in d.boundary_mu]}")


def entries(shoot: MultiArcShooting | SingleShooting) -> "tuple[NamedEntry, ...]":
    """The structure as MultiArcShooting would be given it.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.

    Returns
    -------
    tuple[NamedEntry, ...]
        The entries.
    """
    k, st = shoot.kernels, shoot.structure
    if st.nested:
        return tuple(({"in": "enter", "out": "exit"}.get(ev, ev), k.CONSTRAINT_NAMES[c]) for ev, c in st.labels)
    out: list[NamedEntry] = []
    for (kind, c, _), extra in zip(st.arcs, st.held_sides, strict=True):
        if kind in ("boundary", "touch"):
            out.append((kind, k.CONSTRAINT_NAMES[c]))
            continue
        name = k.system.switching_functions[c].control.name
        sides = tuple("upper" if f else "lower" for f in extra)
        if kind == "switch":
            out.append(("switch", name))
        elif kind == "singular_joined":
            out.append(("singular", name, *sides, "joined"))
        else:
            out.append(("singular", name, *sides))
    return tuple(out)


def success(
    hit: Solved, steps: list["Step"], tries: int, how: str = "",
) -> HomotopySuccess:
    """The success that reports an accepted exact solution, found by the route ``how``.

    Parameters
    ----------
    hit : Solved
        The cost, the shooting problem and the solution.
    steps : list[Step]
        The route's log, which this adds to.
    tries : int
        Number of random draws made.
    how : str, default ''
        The route that found it.

    Returns
    -------
    HomotopySuccess
        The success.
    """
    cost, xs, xsol = hit
    return HomotopySuccess(
        solution=xsol,
        shooting=xs,
        arcs=entries(xs),
        objective=cost, params=xs.params,
        steps=steps,
        tries=tries,
        message=f"exact after {len(steps)} steps" + (f" ({how})" if how else ""),
    )
