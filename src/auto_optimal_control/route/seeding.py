"""The first solution: random draws, and components solved one at a time."""

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Sampler
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.kernels.sampled import running_cost
from auto_optimal_control.problem import Box
from auto_optimal_control.route.constants import FAILURES, PATH_JACOBIAN_RTOL, SEED_ACCEPT
from auto_optimal_control.route.numerics import damped_newton, draw_from, root_budget
from auto_optimal_control.route.results import Costates, EndFn, FinalTime

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.route.results import BlockSystem


def objective(self: "Homotopy", shooting: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> float:
    """``phi(t_f, x(t_f)) + int L`` of the exact problem at ``v``.

    Parameters
    ----------
    shooting : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    if isinstance(shooting, MultiArcShooting):
        _, _, segs = shooting._evaluate(np.asarray(v, dtype=float), jac=False, record=True)
        running = running_cost(r for *_, r in segs)
        tf, xf = segs[-1][3], segs[-1][-1].z[:shooting.kernels.N_STATES]
    else:
        x0, lam0, _, tf = shooting.unpack(v)
        r = shooting.kernels.propagate(shooting.t0, np.concatenate([x0, lam0]), tf,
                                       shooting.params, cost=True, rtol=self.options.rtol, atol=self.options.atol)
        running, xf = running_cost([r]), r.z[:shooting.kernels.N_STATES]
    return running + float(self._terminal(tf, list(xf), list(self.params)))


def end_functions(self: "Homotopy") -> tuple[EndFn | None, EndFn | None]:
    """``(start, at_end)``: the fixed initial and final states as functions of the
    parameters, each None where an end is not fixed in every state, or both None if
    some limit depends on time. Built once per problem.

    Returns
    -------
    tuple[EndFn | None, EndFn | None]
        The two functions, each ``None`` where its end is not fixed.
    """
    if self._ends is None:
        problem = self.problem
        t, x, p = problem.time, problem.states, problem.params
        final = {}
        for psi in problem.terminal_constraints:
            involved = [s for s in x if s in psi.free_symbols]
            if len(involved) == 1 and sp.diff(psi, involved[0]) == 1:
                final[involved[0]] = involved[0] - psi
        at_end = None
        if len(final) == len(x) and not any(
                t in e.free_symbols for e in final.values()):
            at_end = sp.lambdify([p], [final[s] for s in x], "numpy")
        start = None
        if len(problem.initial_state) == len(x):
            start = sp.lambdify([p], [problem.initial_state[s] for s in x], "numpy")
        ok = not any(t in c.expr.free_symbols for c in problem.path_constraints)
        self._ends = (start, at_end) if ok else (None, None)
    return self._ends


def limits_broken_at_the_ends(self: "Homotopy") -> list[str]:
    """Path constraints the fixed initial or final state already violates.

    No motion can satisfy them, whatever the search does; finding that
    out by searching takes minutes on a large problem. Only ends with
    every state fixed are checked, and only time-invariant limits.

    Returns
    -------
    list[str]
        The limits' names.
    """
    kr = self.kr
    if not self.nc:
        return []
    start, at_end = self._end_functions()
    params = self.regularized_params(1.0 if self.bang_bang else None, np.zeros(self.nc))
    broken = []
    for label, end in (("the initial state", start), ("the final state", at_end)):
        if end is None:
            continue
        x = np.asarray(end(list(self.params)), dtype=float)
        g = np.asarray(kr.constraint(0.0, np.concatenate([x, np.zeros(len(x))]), params))
        for c in np.flatnonzero(g > 1e-9 * np.maximum(1.0, np.abs(g))):
            broken.append(f"{label} violates {kr.CONSTRAINT_NAMES[c]} by {g[c]:.6g}")
    return broken


def free_arc_params(self: "Homotopy") -> list[int]:
    """Indices of the parameters that matter off the path constraints.

    Returns
    -------
    list[int]
        The indices.
    """
    problem = self.problem
    exprs = [*problem.dynamics, problem.running_cost, problem.terminal_cost,
             *problem.terminal_constraints, *problem.initial_state.values(),
             problem.initial_time]
    for cs in problem.control_sets:
        exprs += [cs.lower, cs.upper] if isinstance(cs, Box) else []
    used = set().union(*(sp.sympify(e).free_symbols for e in exprs))
    return [i for i, s_ in enumerate(problem.params) if s_ in used]


def separate_blocks(
    self: "Homotopy", shoot: SingleShooting,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]] | None:
    """Per controlled component, its state indices and its terminal rows, or None.

    Only for a free final time with no terminal cost, each component fixing its
    own final state: then, with the penalties off, a component with the other
    costates at zero is its own minimum-time problem inside the whole one.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.

    Returns
    -------
    list[tuple[NDArray[np.int64], NDArray[np.int64]]] | None
        The states and the terminal rows of each component, or ``None``.
    """
    k, problem = shoot.kernels, self.problem
    parts = self.analysis.controlled
    if (len(parts) < 2 or not k.FREE_FINAL_TIME or problem.terminal_cost != 0
            or shoot.n_free or k.N_SWITCHING):
        return None
    index = {s: i for i, s in enumerate(problem.states)}
    terminal = [{index[s] for s in psi.free_symbols if isinstance(s, sp.Symbol) and s in index}
                for psi in problem.terminal_constraints]
    blocks, covered = [], set()
    for part in parts:
        states = sorted(index[s] for s in part.states)
        rows = [i for i, involved in enumerate(terminal) if involved & set(states)]
        if len(rows) != len(states) or any(not terminal[i] <= set(states) for i in rows):
            return None
        covered |= set(states)
        blocks.append((np.array(states), np.array(rows)))
    return blocks if len(covered) == len(index) else None


def block_system(
    self: "Homotopy", shoot: SingleShooting, states: NDArray[np.int64], rows: NDArray[np.int64],
) -> "BlockSystem":
    """One component's equations ``(R, J)`` in its costates, and ``t_f`` when it is free.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.
    states : NDArray[np.int64]
        The component's states.
    rows : NDArray[np.int64]
        Its terminal rows.

    Returns
    -------
    BlockSystem
        The equations.
    """
    k = shoot.kernels
    n = k.N_STATES
    nu = np.zeros(k.N_MULTIPLIERS)

    def system(
        lam: NDArray[np.float64], tf: float, free: bool, with_jacobian: bool = True,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        lam0 = np.zeros(n)
        lam0[states] = lam
        z0 = np.concatenate([shoot.x0, lam0])
        r = shoot._propagate(z0, tf, stm=with_jacobian)
        zf, phi = r.z, r.stm
        psi = k.residual(z0, zf, nu, tf, shoot.params)[n:][rows]
        if not with_jacobian:
            ham = np.atleast_1d(k.hamiltonian(tf, zf, shoot.params))
            return np.concatenate([psi, ham]) if free else psi
        assert phi is not None, "the STM is propagated with the Jacobian"
        jac = k.residual_jacobian(z0, zf, nu, tf, shoot.params)
        r_zf = jac.zf[n:][rows]
        columns = n + states
        jac_full = r_zf @ phi[:, columns]
        if not free:
            return psi, jac_full
        h_t, h_z = k.hamiltonian_gradient(tf, zf, shoot.params)
        ham = np.atleast_1d(k.hamiltonian(tf, zf, shoot.params))
        top = np.hstack([jac_full, (r_zf @ r.dz_dt1)[:, None]])
        bottom = np.concatenate([h_z @ phi[:, columns], [float(h_t) + h_z @ r.dz_dt1]])
        return np.concatenate([psi, ham]), np.vstack([top, bottom])
    return system


def separate_seed(
    self: "Homotopy", shoot: SingleShooting, final_time: FinalTime | None, tol: float,
) -> NDArray[np.float64] | None:
    """A first guess from the components solved one at a time: ``v``, or None.

    Random draws must land every component at once, and a nearly bang-bang
    control gives Newton little to work with. But given plenty of time a
    component's cost is nearly quadratic and its bounds are idle, so Newton needs no
    guess there. From that end each component follows its costates as its time
    shrinks, until ``H`` reaches zero: its own minimum time. The slowest sets
    ``t_f``, and the others take their costates from their paths at that time.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.
    final_time : FinalTime | None
        Distribution of the final time, when that is free.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    NDArray[np.float64] | None
        The unknowns, or ``None``.
    """
    blocks = self._separate_blocks(shoot)
    if blocks is None or final_time is None:
        return None
    # A guess, not the answer: the whole system's solve polishes it afterwards.
    whole = shoot
    shoot = SingleShooting(shoot.kernels, shoot.params, rtol=1e-8, atol=1e-10, n_interior=0)
    # It does not depend on the path constraints (_free_arc_params), so it ignores their guards.
    shoot.switches = replace(shoot.switches, constraint_events=False)
    shoot.max_nfev = 20000             # a bad guess can chatter on a saturation corner
    shoot.jacobian_rtol = PATH_JACOBIAN_RTOL
    tol = max(tol, 1e-6)
    k = shoot.kernels
    n = k.N_STATES
    rng = np.random.default_rng(0)
    start = max(float(draw_from(final_time, rng)) for _ in range(8)) if callable(final_time) \
        else float(np.max(final_time[1]))
    if self.joint_seed:
        # The components are independent, so one trace of all the moving ones at once
        # ends where the whole system's H is zero: the same common time the
        # one-at-a-time traces interpolate to, for one integration per step instead
        # of one per component.
        moving = []
        for states, rows in blocks:
            system = self._block_system(shoot, states, rows)
            if np.max(np.abs(system(np.zeros(len(states)), start, False)[0])) >= tol:
                moving.append((states, rows))
        if not moving:
            return None
        states = np.concatenate([np.atleast_1d(st) for st, _ in moving])
        rows = np.concatenate([np.atleast_1d(rw) for _, rw in moving])
        system = self._block_system(shoot, states, rows)
        path = self._shrink(shoot, system, states, start, tol)
        if path is not None and path[-1][2] == 0.0:
            duration, lam = path[-1][0], path[-1][1]
            self._say(f"separate seed: t_f = {duration:.6f}")
            lam0 = np.zeros(n)
            lam0[states] = lam
            try:
                r = whole._propagate(np.concatenate([whole.x0, lam0]), duration, stm=False)
            except FAILURES:
                r = None
            if r is not None:
                return whole.pack(lam0, r.z[n:n + k.N_MULTIPLIERS], duration)
        # Otherwise the one-at-a-time traces below.
    paths = []
    for states, rows in blocks:
        system = self._block_system(shoot, states, rows)
        if np.max(np.abs(system(np.zeros(len(states)), start, False)[0])) < tol:
            paths.append(None)         # already there: it never moves
            continue
        # A component only has to reach the slowest time found so far.
        floor = max((p[-1][0] for p in paths if p is not None), default=0.0)
        path = self._shrink(shoot, system, states, start, tol, floor)
        if path is None:
            self._say("separate seed: a component's time did not shrink to its minimum")
            return None
        paths.append(path)
    moving = [p for p in paths if p is not None]
    if not moving:
        return None
    duration = self._common_time(moving)
    self._say(f"separate seed: t_f = {duration:.6f}")
    lam0 = np.zeros(n)
    for (states, rows), path in zip(blocks, paths, strict=True):
        if path is None:
            continue
        system = self._block_system(shoot, states, rows)
        at = [point[1] for point in path if point[0] >= duration][-1]
        lam = damped_newton(lambda w, jac, tf=duration, system=system: system(w, tf, False, jac), at, tol,
                      accept=SEED_ACCEPT * tol)
        if lam is None:
            self._say("separate seed: a component did not reach the common time")
            return None
        lam0[states] = lam
    try:
        r = whole._propagate(np.concatenate([whole.x0, lam0]), duration, stm=False)
    except FAILURES:
        return None
    return whole.pack(lam0, r.z[n:n + k.N_MULTIPLIERS], duration)


def common_time(paths: Sequence[Sequence[tuple[float, None, float]]]) -> float:
    """The ``t_f`` where the components' Hamiltonians add up to zero.

    Each path's ``H`` is one (the cost of time) plus that component's own part, so the
    sum is one plus the parts. It is positive with time to spare, and each part
    falls to minus one at the component's own minimum time. Several components that
    need nearly the same time share the one between them, so ``t_f`` sits above
    them all, and Newton does not have to find that from a long way off.

    Parameters
    ----------
    paths : Sequence[Sequence[tuple[float, None, float]]]
        Each component's times and Hamiltonians, as its time shrinks.

    Returns
    -------
    float
        The final time.
    """
    grid = np.unique(np.concatenate([[p[0] for p in path] for path in paths]))
    low = max(path[-1][0] for path in paths)
    grid = grid[grid >= low]

    def total(time_: float) -> float:
        value = 1.0
        for path in paths:
            times, values = np.array([p[0] for p in path])[::-1], np.array([p[2] for p in path])[::-1]
            value += float(np.interp(time_, times, values)) - 1.0
        return value

    values = [total(g) for g in grid]
    for k in range(len(grid) - 1):
        if values[k] <= 0.0 < values[k + 1]:
            share = -values[k] / (values[k + 1] - values[k])
            return float(grid[k] + share * (grid[k + 1] - grid[k]))
    return float(low)


def shrink(
    self: "Homotopy",
    shoot: SingleShooting,
    system: "BlockSystem",
    states: NDArray[np.int64],
    start: float,
    tol: float,
    floor: float = 0.0,
) -> list[tuple[float, NDArray[np.float64], float]] | None:
    """``[(T, lam, H)]`` from a long time down to the component's minimum time, or to
    ``floor`` if that comes first; or None.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.
    system : BlockSystem
        The component's equations.
    states : NDArray[np.int64]
        The component's states.
    start : float
        The time to start from.
    tol : float
        The residual's norm at convergence.
    floor : float, default 0.0
        The time to stop at.

    Returns
    -------
    list[tuple[float, NDArray[np.float64], float]] | None
        The times, costates and Hamiltonians, or ``None``.
    """
    lam = damped_newton(lambda w, jac: system(w, start, False, jac), np.zeros(len(states)), tol)
    if lam is None:
        return None
    path, duration, previous = [], start, None
    step = 0.15
    k = shoot.kernels

    def hamiltonian(lam_: NDArray[np.float64], tf: float) -> float:
        lam0 = np.zeros(k.N_STATES)
        lam0[states] = lam_
        zf = shoot._propagate(np.concatenate([shoot.x0, lam0]), tf, stm=False).z
        return float(np.atleast_1d(k.hamiltonian(tf, zf, shoot.params))[0])

    h0 = hamiltonian(lam, duration)
    if h0 <= 0.0:                      # already below its minimum time: nothing to follow
        return None
    path.append((duration, lam, h0))
    while step > 1e-5:
        to = max(duration * (1.0 - step), floor)
        guess = lam
        if previous is not None:
            # A secant in logarithms: costates grow like powers of 1 / T.
            ratio = np.log(to / duration) / np.log(duration / previous[0])
            same = lam * previous[1] > 0.0
            guess = np.where(same, lam * np.abs(lam / np.where(same, previous[1], 1.0)) ** ratio,
                             lam + (lam - previous[1]) * (to - duration) / (duration - previous[0]))
        found = damped_newton(lambda w, jac, tf=to: system(w, tf, False, jac), guess, tol)
        if found is None and previous is not None:
            found = damped_newton(lambda w, jac, tf=to: system(w, tf, False, jac), lam, tol)
        if found is None:
            step *= 0.5
            continue
        try:
            ham = hamiltonian(found, to)
        except FAILURES:
            step *= 0.5
            continue
        if ham < 0.0:
            # Between T and to: solve for the time as well.
            w = np.append(found, to)
            root = damped_newton(lambda v, jac: system(v[:-1], v[-1], True, jac), w, tol,
                           accept=SEED_ACCEPT * tol)
            if root is not None and root[-1] > 0.0:
                path.append((float(root[-1]), root[:-1], 0.0))
                return path
            step *= 0.5
            continue
        previous = (duration, lam)
        duration, lam = to, found
        path.append((duration, lam, ham))
        if floor >= duration:
            return path
        step = min(step * 1.3, 0.15)
    return None


def sampler(
    self: "Homotopy",
    shoot: SingleShooting,
    costates: Costates,
    final_time: FinalTime | None,
) -> Sampler:
    """A sampler of the unknowns from the distributions of the costates and the final time.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None
        Distribution of the final time, when that is free.

    Returns
    -------
    Sampler
        The sampler.
    """
    n = self.kr.N_STATES

    def sample(rng: "Generator") -> NDArray[np.float64]:
        lam0 = np.asarray(draw_from(costates, rng), dtype=float).reshape(-1)
        if lam0.shape != (n,):
            raise ValueError(f"the costate sample must have {n} entries")
        tf = None
        if self.kr.FREE_FINAL_TIME:
            if final_time is None:
                raise ValueError("the final time is free: give a final_time distribution")
            tf = float(draw_from(final_time, rng))
        return shoot.guess_multipliers(lam0, tf=tf)

    return sample


def first_solution(
    self: "Homotopy",
    costates: Costates,
    final_time: FinalTime | None,
    rng: "Generator",
    eps0: float | None,
    n_tries: int,
    tol: float,
) -> "tuple[SingleShooting | None, ShootingSolution | None, float | None, int]":
    """The regularized problem solved with every limit off: from the components solved one
    at a time (a free final time without bang-bang controls), else from random draws.

    Returns ``(shoot, sol, eps0, tries)``: the shooting and the last solve (which may have
    failed, or be None), the smoothing weight it was solved at, and the draws made.

    Parameters
    ----------
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None
        Distribution of the final time, when that is free.
    rng : Generator
        Generator of the random draws.
    eps0 : float | None
        The first smoothing weight (default: from the problem).
    n_tries : int
        The most random draws.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    tuple[SingleShooting | None, ShootingSolution | None, float | None, int]
        The shooting problem, the last solve, its smoothing weight and the draws made.
    """
    kr = self.kr
    eps_start: list[float | None] = [None]
    if self.bang_bang:
        assert eps0 is not None, "a bang-bang problem has a first smoothing weight"
        eps_start = [eps0, 10 * eps0, 0.1 * eps0]
    zero = np.zeros(self.nc)
    sol, tries = None, 0
    shoot: SingleShooting | None = None
    if kr.FREE_FINAL_TIME and not self.bang_bang:
        shoot = SingleShooting(kr, self.regularized_params(None, zero),
                               rtol=self.options.rtol, atol=self.options.atol)
        # With the penalties off the limits do not enter, so their values can change.
        key = tuple(self.params[self._free_arc_params()])
        if key != self._seed_key:
            self._seed_key = key
            self._seed = self._separate_seed(shoot, final_time, tol)
        seed_v = self._seed
        smoothed = None if seed_v is None else self._smoothed([], None, zero)
        if seed_v is not None and isinstance(smoothed, SingleShooting):   # no arcs: single
            # To the path's accuracy: the exact solve at the end polishes it.
            shoot = smoothed
            shoot.max_nfev = self.attempt_nfev
            candidate = shoot.solve(seed_v, tol=max(tol, 1e-6), budget=root_budget("hybr", 80))
            if candidate.success:
                sol = candidate
    for e0 in eps_start if sol is None else ():
        if self._solve_end is not None and tries and time.perf_counter() > self._solve_end:
            break
        shoot = SingleShooting(kr, self.regularized_params(e0, zero),
                               rtol=self.options.rtol, atol=self.options.atol)
        sol, n = shoot.multistart(self._sampler(shoot, costates, final_time),
                                  n_tries=n_tries, seed=rng, deadline=self._solve_end,
                                  tol=tol)
        tries += n
        if sol is not None and sol.success:
            eps0 = e0
            break
    return shoot, sol, eps0, tries
