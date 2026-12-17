"""Candidate structures solved at once in forked processes."""
import time
from collections.abc import Sequence
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route import path_problem, structures
from auto_optimal_control.route.contexts import RouteState, SolveStructure
from auto_optimal_control.route.numerics import root_budget
from auto_optimal_control.route.results import Speculated

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Solver


def speculate(
    solver: "Solver",
    options: Sequence[tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]]],
    base: NDArray[np.float64],
    le: float,
    off: NDArray[np.float64],
    solve_structure: SolveStructure,
    state: RouteState,
) -> Speculated | None:
    """Solve candidate structures at once in forked processes; the first in order
    that converges within ``candidate_seconds``, as ``((arcs, values), shoot, sol)``.

    Parameters
    ----------
    solver : Solver
        The solver.
    options : Sequence[tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]]]
        The candidate structures and their values.
    base : NDArray[np.float64]
        The unknowns without arcs.
    le : float
        Log10 of the weight the route moves.
    off : NDArray[np.float64]
        Offset of each limit.
    solve_structure : SolveStructure
        Solves a structure at a point of the route.
    state : RouteState
        The route's state.

    Returns
    -------
    Speculated | None
        The structure with its values, the shooting problem and the solution; or ``None``.
    """
    import multiprocessing as mp
    rng = np.random.default_rng(len(options) + int(1e6 * float(np.sum(np.abs(off)))) % 2 ** 31)
    tasks = []
    for arcs, values in options:
        tasks.append((arcs, values))
        tasks += [(arcs, structures.jittered(arcs, values, rng)) for _ in range(solver.settings.variants)]
    ctx = mp.get_context("fork")

    def child(
        conn: "Connection",
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
    ) -> None:
        try:
            _, r = solve_structure(arcs, values, base, le, off)
            conn.send((bool(r.success), float(r.residual_norm), r.v))
        except Exception:
            conn.send((False, float("inf"), None))
        conn.close()

    results = {}
    pending = list(enumerate(tasks))
    running = {}
    while pending or running:
        while pending and len(running) < solver.settings.parallel:
            i, (arcs, values) = pending.pop(0)
            parent, kid = ctx.Pipe(duplex=False)
            p = ctx.Process(target=child, args=(kid, arcs, values), daemon=True)
            p.start()
            kid.close()
            running[i] = (p, parent, time.perf_counter())
        time.sleep(0.01)
        for i, (p, conn, started) in list(running.items()):
            if conn.poll():
                try:
                    results[i] = conn.recv()
                except EOFError:
                    results[i] = (False, float("inf"), None)
            elif p.is_alive() and time.perf_counter() - started < solver.settings.candidate_seconds:
                continue
            elif p.is_alive():
                results[i] = (False, float("inf"), None)
            else:
                results.setdefault(i, (False, float("inf"), None))
            if p.is_alive():
                p.kill()
            p.join(timeout=1)
            conn.close()
            del running[i]
        # Stop early once the best-ranked candidate still possible has converged.
        done = [i for i in sorted(results) if results[i][0]]
        if done and all(j in results for j in range(done[0])):
            for p, conn, _ in running.values():
                p.kill()
                p.join(timeout=1)
                conn.close()
            running.clear()
            pending.clear()
    state.solves += len(results)
    per = solver.settings.variants + 1
    converged = [i for i in sorted(results) if results[i][0]]
    for i in sorted(results):
        ok, _, v = results[i]
        if not ok:
            continue
        arcs, values = tasks[i]
        original = tasks[(i // per) * per][1]
        moved = [(round(float(w[0] - o[0]), 6), round(float(w[1] - o[1]),
                                                      6) if np.isfinite(w[1]) and np.isfinite(o[1]) else None,
                  round(float(np.atleast_1d(w[2])[0] / np.atleast_1d(o[2])[0]),
                        3) if len(w) > 2 and np.atleast_1d(o[2])[0] else None)
                 if kind == "boundary" else None for (kind, _), w, o in zip(arcs, values, original, strict=True)]
        solver.log.detail(f"    parallel pick: option {i // per} of {len(options)}, "
                          f"{'original' if i % per == 0 else f'jittered copy {i % per}'}; "
                          f"converged {[(j // per, j % per) for j in converged]} of {len(tasks)}; "
                          "residuals of the originals "
                          f"{[round(results[j][1], 9) for j in range(0, len(tasks), per) if j in results]}; "
                          f"moved (d t_in, d t_out, pi ratio) {moved}")
        entries, _ = structures.mas_entries(solver, arcs, values)
        sh = path_problem.smoothed(solver, entries, solver.family.eps_at(le), off)
        r = sh.solve_chord(v, tol=max(1e-6, 0.0)) if solver.family.kr.system.riding is not None else \
            sh.solve(v, tol=1e-6, budget=root_budget("hybr", solver.settings.path_evaluations))
        if r.success:
            return (arcs, values), sh, r
    return None
