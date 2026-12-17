"""The active-set route's portfolio, and routes or structures solved at once in forked processes."""

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route.contexts import RouteState, SolveStructure
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.numerics import root_budget
from auto_optimal_control.route.results import HomotopySuccess, Solved, Speculated, Step
from auto_optimal_control.route.rules import Route

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy


def routes_in_parallel(
    self: "Homotopy",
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
            for k_, val_ in member.settings():
                setattr(self, k_, val_)
            self.portfolio = []
            hit = self._active_set(first, eps0, s_max, steps, tol,
                                   max_solves=self.max_path_solves)
            out = None
            if hit is not None:
                j_, xs, xsol = hit
                out = (self._entries(xs), np.asarray(xsol.v, dtype=float),
                       (float(j_), replace(xsol, result=None),
                        bool(getattr(xs, "tangent_junctions", False))))
            conn.send((out, self.diagnostics.summary()))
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
    width = (self.route_width if getattr(self, "staged_routes", False) else None) or len(members)
    waiting = list(enumerate(members))
    lead_ids = getattr(self, "route_first", None)
    if lead_ids and getattr(self, "staged_routes", False):
        # The routes that start first (1-based, as the census numbers them), then the rest.
        lead = [w for w in waiting if w[0] + 1 in lead_ids]
        waiting = lead + [w for w in waiting if w[0] + 1 not in lead_ids]
    for n_, member in waiting[:width]:
        launch(n_, member)
    waiting = waiting[width:]
    if waiting:
        self.diagnostics.fired("R72")
    deadline = time.perf_counter() + self.active_set_seconds + 30.0
    if self._solve_end is not None:
        deadline = min(deadline, self._solve_end)
    found = None
    while (running or waiting) and found is None and time.perf_counter() < deadline:
        if waiting and (time.perf_counter() - started >= getattr(self, "route_delay", 6.0)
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
            self.diagnostics.routes.append(
                (n_ + 1, round(time.perf_counter() - started, 2),
                 "exact" if out is not None else "ended"))
            self.diagnostics.merge(diag)
            if out is not None:
                entries, v, accepted = out
                if getattr(self, "trust_routes", False):
                    # The route accepted this answer with the same checks (_exact_jump,
                    # _accept) in its own process: the exact shooting is rebuilt here
                    # around it, without solving it again.
                    hit = self._rebuilt(list(entries), *accepted)
                else:
                    hit = self._exact_jump(list(entries), v, tol)
                if hit is not None:
                    if n_:
                        self.diagnostics.fired("R15")
                    self._say(f"active set: route {n_ + 1} of {len(members)} found it")
                    found = hit
                    break
    for n_, p, conn in running:
        self.diagnostics.routes.append(
            (n_ + 1, round(time.perf_counter() - started, 2), "stopped"))
        p.kill()
        p.join(timeout=1)
        conn.close()
    return found


def speculate(
    self: "Homotopy",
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
        tasks += [(arcs, self._jittered(arcs, values, rng)) for _ in range(self.variants)]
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
        while pending and len(running) < self.parallel:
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
            elif p.is_alive() and time.perf_counter() - started < self.candidate_seconds:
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
    per = self.variants + 1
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
        self._detail(f"    parallel pick: option {i // per} of {len(options)}, "
                     f"{'original' if i % per == 0 else f'jittered copy {i % per}'}; "
                     f"converged {[(j // per, j % per) for j in converged]} of {len(tasks)}; "
                     "residuals of the originals "
                     f"{[round(results[j][1], 9) for j in range(0, len(tasks), per) if j in results]}; "
                     f"moved (d t_in, d t_out, pi ratio) {moved}")
        entries, _ = self._mas_entries(arcs, values)
        sh = self._smoothed(entries, self._eps_at(le), off)
        r = sh.solve_chord(v, tol=max(1e-6, 0.0)) if self.kr.system.riding is not None else \
            sh.solve(v, tol=1e-6, budget=root_budget("hybr", self.path_evaluations))
        if r.success:
            return (arcs, values), sh, r
    return None


def active_routes(
    self: "Homotopy",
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
    members = [Route()] + [m_ for m_ in self.portfolio
                           if m_.weight_start is None or self._weight_route()]
    if len(members) > 1 and self.parallel_routes:
        hit = self._routes_in_parallel(members, first, eps0, s_max, steps, tol)
        if hit is None:
            return None
        return self._extremal(hit, steps, tries, "active set")
    total, start = self.active_set_seconds, time.perf_counter()
    saved = {k_: getattr(self, k_) for m_ in members for k_, _ in m_.settings()}
    hit = None
    try:
        for n_, member in enumerate(members):
            left = total - (time.perf_counter() - start)
            if left <= 1.0:
                break
            for k_, val_ in saved.items():
                setattr(self, k_, val_)
            for k_, val_ in member.settings():
                setattr(self, k_, val_)
            # Every route may use all the time left: a route that stops making
            # progress (stall_seconds without a new low of its offsets) yields.
            share = left
            self.active_set_seconds = share
            if n_:
                self.diagnostics.fired("R15")
                self._say(f"active set: route {n_ + 1} of {len(members)} ({member}), {share:.0f} s")
            hit = self._active_set(first, eps0, s_max, steps, tol,
                                   max_solves=self.max_path_solves)
            if hit is not None:
                break
    finally:
        self.active_set_seconds = total
        for k_, val_ in saved.items():
            setattr(self, k_, val_)
    if hit is None:
        return None
    return self._extremal(hit, steps, tries, "active set")
