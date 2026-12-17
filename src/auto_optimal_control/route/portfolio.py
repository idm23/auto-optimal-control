"""The active-set route's portfolio, and routes or structures solved at once in forked processes."""

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from auto_optimal_control.route import exact_solves
from auto_optimal_control.route.active_set import ActiveSetRun
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.results import HomotopySuccess, Solved, Step
from auto_optimal_control.route.rules import Route

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.solver import Solver


def routes_in_parallel(
    solver: "Solver",
    members: Sequence[Route],
    first: "ShootingSolution",
    eps0: float | None,
    s_max: float,
    steps: list[Step],
    tol: float,
) -> Solved | None:
    """Rule R15 in parallel: each route of the portfolio in a forked process with the
    whole time budget; the first exact answer is solved again here (and accepted or
    not by the same checks). ``(J, shoot, sol)`` or None.

    Parameters
    ----------
    solver : Solver
        The solver.
    members : Sequence[Route]
        The routes.
    first : ShootingSolution
        The solution with every limit off.
    eps0 : float | None
        The smoothing weight the first solution was solved at.
    s_max : float
        Decades the smoothing weight falls.
    steps : list[Step]
        The route's log, which this adds to.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    Solved | None
        The cost, the shooting problem and the solution; or ``None``.
    """
    import multiprocessing as mp
    ctx = mp.get_context("fork")

    def child(conn: "Connection", member: Route) -> None:
        try:
            run = ActiveSetRun(solver.with_settings(member.applied_to(solver.settings)), first, eps0, s_max, steps, tol,
                               solver.settings.max_path_solves)
            hit = run.run()
            out = None
            if hit is not None:
                j_, xs, xsol = hit
                out = (exact_solves.entries(xs), np.asarray(xsol.v, dtype=float),
                       (float(j_), replace(xsol, result=None),
                        bool(getattr(xs, "tangent_junctions", False))))
            conn.send((out, solver.diagnostics.summary()))
        except Exception:
            conn.send((None, Diagnostics().summary()))
        conn.close()

    running = []
    started = time.perf_counter()

    def launch(n_: int, member: Route) -> None:
        parent, kid = ctx.Pipe(duplex=False)
        p = ctx.Process(target=child, args=(kid, member), daemon=True)
        p.start()
        kid.close()
        running.append((n_, p, parent))

    # Rule R72 (Observation O7): the first ``route_width`` routes start at once and
    # the rest after ``route_delay`` seconds, or as soon as one of them ends; fewer
    # busy cores run faster (O4), and most cases are won early by the first routes.
    width = (solver.settings.route_width if solver.settings.staged_routes else None) or len(members)
    waiting = list(enumerate(members))
    lead_ids = solver.settings.route_first
    if lead_ids and solver.settings.staged_routes:
        # The routes that start first (1-based, as the census numbers them), then the rest.
        lead = [w for w in waiting if w[0] + 1 in lead_ids]
        waiting = lead + [w for w in waiting if w[0] + 1 not in lead_ids]
    for n_, member in waiting[:width]:
        launch(n_, member)
    waiting = waiting[width:]
    if waiting:
        solver.diagnostics.fired("R72")
    deadline = time.perf_counter() + solver.settings.active_set_seconds + 30.0
    if solver.end is not None:
        deadline = min(deadline, solver.end)
    found = None
    while (running or waiting) and found is None and time.perf_counter() < deadline:
        if waiting and (time.perf_counter() - started >= solver.settings.route_delay
                        or len(running) < width):
            for n_, member in waiting:
                launch(n_, member)
            waiting = []
        time.sleep(0.01)
        for item in list(running):
            n_, p, conn = item
            if not conn.poll():
                if not p.is_alive():
                    running.remove(item)
                continue
            try:
                out, diag = conn.recv()
            except EOFError:
                out, diag = None, Diagnostics().summary()
            running.remove(item)
            p.join(timeout=1)
            solver.diagnostics.routes.append(
                (n_ + 1, round(time.perf_counter() - started, 2),
                 "exact" if out is not None else "ended"))
            solver.diagnostics.merge(diag)
            if out is not None:
                entries, v, accepted = out
                if solver.settings.trust_routes:
                    # The route accepted this answer with the same checks (_exact_jump,
                    # _accept) in its own process: the exact shooting is rebuilt here
                    # around it, without solving it again.
                    hit = exact_solves.rebuilt(solver, list(entries), *accepted)
                else:
                    hit = exact_solves.exact_jump(solver, list(entries), v, tol)
                if hit is not None:
                    if n_:
                        solver.diagnostics.fired("R15")
                    solver.log.say(f"active set: route {n_ + 1} of {len(members)} found it")
                    found = hit
                    break
    for n_, p, conn in running:
        solver.diagnostics.routes.append(
            (n_ + 1, round(time.perf_counter() - started, 2), "stopped"))
        p.kill()
        p.join(timeout=1)
        conn.close()
    return found


def active_routes(
    solver: "Solver",
    first: "ShootingSolution",
    eps0: float | None,
    s_max: float,
    steps: list[Step],
    tol: float,
    tries: int,
) -> HomotopySuccess | None:
    """The active-set route from the first solution, with the portfolio's other routes
    behind it (rule R15); None if none of them reached an exact extremal.

    Parameters
    ----------
    solver : Solver
        The solver.
    first : ShootingSolution
        The solution with every limit off.
    eps0 : float | None
        The smoothing weight the first solution was solved at.
    s_max : float
        Decades the smoothing weight falls.
    steps : list[Step]
        The route's log, which this adds to.
    tol : float
        The residual's norm at convergence.
    tries : int
        Number of random draws made.

    Returns
    -------
    HomotopySuccess | None
        The extremal, or ``None``.
    """
    # Rule R15: a portfolio of routes. Each is a valid route (Lemma D: almost every
    # draw of the offsets separates the births), and which cases a route solves
    # depends on its path; on failure the next one gets the time that is left.
    members = [Route()] + [m_ for m_ in solver.settings.portfolio
                           if m_.weight_start is None or solver.family.weight_route]
    if len(members) > 1 and solver.settings.parallel_routes:
        hit = routes_in_parallel(solver, members, first, eps0, s_max, steps, tol)
        if hit is None:
            return None
        return exact_solves.success(hit, steps, tries, "active set")
    total, start = solver.settings.active_set_seconds, time.perf_counter()
    hit = None
    for n_, member in enumerate(members):
        left = total - (time.perf_counter() - start)
        if left <= 1.0:
            break
        if n_:
            solver.diagnostics.fired("R15")
            solver.log.say(f"active set: route {n_ + 1} of {len(members)} ({member}), {left:.0f} s")
        # Every route may use all the time left: a route that stops making
        # progress (stall_seconds without a new low of its offsets) yields.
        settings = replace(member.applied_to(solver.settings), active_set_seconds=left)
        hit = ActiveSetRun(solver.with_settings(settings), first, eps0, s_max, steps, tol,
                           solver.settings.max_path_solves).run()
        if hit is not None:
            break
    if hit is None:
        return None
    return exact_solves.success(hit, steps, tries, "active set")
