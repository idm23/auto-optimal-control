"""The whole solve: the statement, the first solution, the routes and their fallbacks.

:func:`~auto_optimal_control.homotopy.solve` takes the problem, its parameter values and a distribution of
initial costates (and of ``t_f`` when it is free). Everything else is found:

0. **Check the statement.** :func:`~auto_optimal_control.policy.analyze`
   reads whether the optimal motion is unique (it is not when some
   controlled part of the problem is in no cost term, as in minimum time
   on several axes). If it is not, a policy chooses among the equally good
   motions: by default a small secondary cost, with a warning (see
   :mod:`~auto_optimal_control.policy` and ``Homotopy(policy=...)``).

1. **Regularize.** :func:`regularize` adds a smoothing term
   ``eps ((u - mid) / half)^2 / 2`` to the running cost for each bang-bang
   control (its law becomes clipped-linear), and for each path constraint
   an exterior penalty ``rho / 2 max(0, g)^2`` and an offset (the limit
   becomes ``g - off <= 0``), all runtime parameters.
2. **Sample.** Single shooting from random costates on the regularized
   problem, at ``eps = 1``, with every limit off.
   A free final time with separate components needs no draws: each follows its
   costates from a long time down to its own minimum time, and they share ``t_f``.
3. **The active-set route** (problems with path constraints). Exact arcs on
   the smoothed problem, built up as the limits are tightened:

   - each limit's offset starts just above the unconstrained solution and
     falls to zero in adaptive steps (a secant predictor starts each solve);
   - when a free arc starts to violate a limit, the structure changes
     there: a newborn touch point (order 2 or more) or short boundary arc
     (order 1) with zero jump; a touch point violated beside it grows into a
     boundary arc or splits into two (order 3 or more: another touch point,
     since such limits have no arcs with a smooth control law); neighbouring arcs of one limit merge;
     an arc that shrinks to nothing, or a touch point whose jump turns
     negative, is retired;
   - then ``eps`` falls, in decades, with the structure following, and the
     *exact* problem is tried with the current structure at every step.

   Arcs are born where a limit first comes into play, small and with small
   jumps, which is where shooting with exact arcs is well conditioned. The
   route ends at the first exact solution accepted (step 6). It goes first
   unless the exact problem may have singular arcs (which only the penalty
   route reads); each route is the other's fallback, and the active-set
   route has a time budget, ``Homotopy.active_set_seconds``.
4. **The penalty route.** When a limit is first violated, ``eps`` is held
   while its penalty weight ramps up, in decades, from ``1e-6 rho_ref`` to
   ``1e4 rho_ref`` (``rho_ref`` makes the penalty of the violation it saw as
   large as the cost); then ``eps`` falls, in decades, with the penalties
   held. A ramp that stalls is held where it got to. The steps adapt: they
   grow after a success and halve after a failure, and a secant predictor
   starts each solve.
5. **Read the structure and jump** (penalty route). After each step the
   regularized solution is read: the intervals where each limit is violated
   become boundary arcs (or touch points, for order 2 or more), and stretches where
   a bang-bang control stays strictly between its bounds become singular
   arcs (or, when short, the ramps of ordinary switches). Each reading
   gives candidate structures for
   :class:`~auto_optimal_control.shooting.MultiArcShooting` on the *exact*
   problem, seeded from the regularized costates, junction times and
   fitted jump multipliers, plus a few seeds with jittered times. This is
   the route that finds singular arcs.
   **The barrier route** (rule R104, off by default; :meth:`Homotopy._barrier`)
   goes first when on, with the other two as its fallback. Each limit gets the
   interior penalty ``delta (off - g)^-2`` in place of the exterior one
   (:func:`barrier`), which keeps every solution strictly inside the limits
   (Lemma IP), so no structure is needed along the way: the offsets fall from
   just above the unconstrained solution to zero with ``delta`` held, then
   ``delta`` and ``eps`` fall together, on multiple shooting. The structure is
   read where the margins are small, and its candidates go to step 6.
   Work in progress: it solves Bryson–Denham and the S-curve, not yet the arm
   (Observation O23); it is kept as a baseline for the other routes.
6. **Accept.** A candidate is accepted when the exact solve converges and
   passes the necessary conditions it can check (no violation on free arcs,
   controls within bounds on special arcs, ``mu >= 0`` on boundary arcs,
   ``nu >= 0`` at touch points, Legendre-Clebsch, the held bounds agreeing
   with the switching function). Among the candidates accepted at one step,
   the cheapest wins.

Bang-bang switches need no reading at all: on free arcs they are events of
the integration. Without bang-bang controls or path constraints the
regularized problem is the exact one and step 2 is the whole solve.

When no candidate is accepted (a limit of order 4 or more, a structure outside
what :class:`MultiArcShooting` represents, a search out of time),
:func:`solve` returns the last regularized solution with ``exact = False``. A
fixed end state that already violates a limit is reported the same way, at once.
"""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Sampler, SolveScope
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.policy import Lexicographic
from auto_optimal_control.route.active_set import ActiveSetRun
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.penalty_route import PenaltyRoute
from auto_optimal_control.route.results import (
    Costates,
    FinalTime,
    HomotopyFailure,
    HomotopyResult,
    HomotopySuccess,
    Regularized,
    Solved,
    SolveOptions,
    Step,
)

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.symbolic.certificates import Certificates


def active_set(
    self: "Homotopy",
    sol: "ShootingSolution",
    eps0: float | None,
    s_max: float,
    steps: list[Step],
    tol: float,
    max_solves: int = 1500,
) -> "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None":
    """The active-set route from the unconstrained regularized solution ``sol`` at ``eps0``
    (:class:`~auto_optimal_control.route.active_set.ActiveSetRun`): ``(J, shoot, sol)`` or None.

    Parameters
    ----------
    sol : ShootingSolution
        The solution.
    eps0 : float | None
        The smoothing weight ``sol`` was solved at.
    s_max : float
        Decades the smoothing weight falls.
    steps : list[Step]
        The route's log, which this adds to.
    tol : float
        The residual's norm at convergence.
    max_solves : int, default 1500
        The most solves.

    Returns
    -------
    tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None
        The cost, the shooting problem and the solution; or ``None``.
    """
    return ActiveSetRun(self, sol, eps0, s_max, steps, tol, max_solves).run()


def solve_problem(
    self: "Homotopy",
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None = None,
    *,
    start: "HomotopyResult | Sequence[HomotopyResult | None] | None" = None,
    start_least: bool = False,
    start_only: bool = False,
    **options: Unpack[SolveOptions],
) -> HomotopyResult:
    """From a costate distribution to the exact extremal.

    ``params`` are the values of the stated problem's parameters; the
    policy, if one applies, is handled here (see :class:`Homotopy`).
    ``start``, an exact result of this problem at other parameters (or a list of
    them, tried in order), is continued to these first (:meth:`_from_neighbour`); the
    first that continues is the answer, or with ``start_least=True`` the one of least
    objective among all that do (each may reach another extremal); with
    ``start_only=True`` no costate draws follow when none continues. The rest of the
    options are those of :meth:`_solve`. Returns a :class:`HomotopyResult`.

    Parameters
    ----------
    params : ArrayLike
        Parameter values of the stated problem.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None, default None
        Distribution of the final time, when that is free.
    start : HomotopyResult | Sequence[HomotopyResult | None] | None, default None
        Exact results to continue from first.
    start_least : bool, default False
        Take the least objective among the continued ones.
    start_only : bool, default False
        Do not search when none continues.
    **options : Unpack[SolveOptions]
        Options of :func:`find_extremal`.

    Returns
    -------
    HomotopyResult
        The extremal, or why none was found.
    """
    params = np.asarray(params, dtype=float).reshape(-1)
    if len(params) != len(self.stated.params):
        raise ValueError(f"expected {len(self.stated.params)} parameters "
                         f"{[str(p) for p in self.stated.params]}, got {len(params)}")
    self.diagnostics = Diagnostics()
    self._ties = set()                 # R39's hand-overs belong to one solve
    self._crossed = set()               # R101's evidence and decisions, too
    self._meetings_decided = set()
    sink, SolveScope.sink = SolveScope.sink, self.diagnostics.evaluations
    deadline = SolveScope.deadline
    budget = self.active_set_seconds
    if self.solve_seconds is not None:
        self._solve_end = time.perf_counter() + self.solve_seconds
        self.active_set_seconds = min(budget, self.solve_seconds)
        # Every propagation fails past the budget, so one long draw or root-find
        # cannot carry the solve far beyond it (a 300 s cap ran to 551 s).
        SolveScope.deadline = self._solve_end
    least, only = start_least, start_only
    starts = ([] if start is None else [start] if isinstance(start, HomotopyResult)
              else list(start))
    try:
        best: HomotopySuccess | None = None
        for s in starts if self._stages is None else ():
            got = self._from_neighbour(s, params, options.get("tol", 1e-10))
            if got is not None and (best is None or got.objective < best.objective):
                best = got
            if best is not None and not least:
                break
        r: HomotopyResult | None = best
        if r is None and starts and self.neighbour_route and self._stages is None:
            # Rule R102: one route from each neighbour in turn, its structure free to
            # change on the way (the fixed-structure continuation above failed).
            for s in starts:
                saved = self.portfolio
                self._route_start, self.portfolio = s, []
                try:
                    got = self._solve(params, costates, final_time, **options)
                finally:
                    self._route_start, self.portfolio = None, saved
                if got.exact:
                    r = got
                    break
        if r is not None:
            pass
        elif only:
            r = HomotopyFailure(last=None, steps=[], tries=0, message="no neighbour continued")
        elif self._stages is None:
            r = self._solve(params, costates, final_time, **options)
            left = None if self._solve_end is None else self._solve_end - time.perf_counter()
            if not r.exact and self.reversal and (left is None or left > 0):
                if left is not None:
                    self.active_set_seconds = min(budget, left)
                back = self._through_reversal(params, costates, final_time, **options)
                if back is not None:
                    self.diagnostics.fired("R4")
                    r = back
        else:
            r = self._lexicographic(params, costates, final_time, **options)
    finally:
        SolveScope.sink = sink
        SolveScope.deadline = deadline
        self.active_set_seconds = budget
        self._solve_end = None
    r.policy = self.policy_text
    r.diagnostics = self.diagnostics.summary()
    return r


def certificates(self: "Homotopy") -> "Certificates":
    """The certificates of the problem solved (:func:`~auto_optimal_control.symbolic.certificates.certify`).

    Returns
    -------
    Certificates
        The certificates.
    """
    if self._certificates is None:
        from auto_optimal_control.symbolic.certificates import certify
        self._certificates = certify(self.problem)
    return self._certificates


def lexicographic(
    self: "Homotopy",
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None,
    **options: Unpack[SolveOptions],
) -> HomotopyResult:
    """Each component's minimum time, then minimum effort at ``(1 + delta) T*``.

    Parameters
    ----------
    params : ArrayLike
        Parameter values of the stated problem.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None
        Distribution of the final time, when that is free.
    **options : Unpack[SolveOptions]
        Options of :func:`find_extremal`.

    Returns
    -------
    HomotopyResult
        The result of the last stage.
    """
    policy = self.policy
    if self._stages is None or not isinstance(policy, Lexicographic):
        raise RuntimeError("the lexicographic solve needs the lexicographic policy")
    stages: list[HomotopyResult] = []
    times: list[float] = []
    for h, idx in self._stages:
        part: Costates
        if callable(costates):
            def drawn(rng: "Generator", f: Sampler = costates, idx: Sequence[int] = idx) -> NDArray[np.float64]:
                return np.asarray(f(rng))[idx]
            part = drawn
        else:
            lo, hi = (np.asarray(b, dtype=float)[idx] for b in costates)
            part = ([float(x) for x in lo], [float(x) for x in hi])
        r = h.solve(params, part, final_time, **options)
        stages.append(r)
        if isinstance(r, HomotopyFailure):
            return HomotopyFailure(last=r.last, steps=r.steps, tries=r.tries,
                                   message=f"the minimum time of component {len(stages)} was not found: "
                                           f"{r.message}", stages=stages)
        times.append(r.solution.tf)
    tf = (1.0 + policy.delta) * max(times)
    self._say(f"lexicographic: component minimum times {times}, t_f = {tf}")
    r = self._solve(np.append(params, tf), costates, None, **options)
    r.stages = stages
    r.message = (f"t_f = (1 + {policy.delta}) * {max(times):.12g}; " + r.message)
    return r


def extremal(
    self: "Homotopy", hit: Solved, steps: list[Step], tries: int, how: str = "",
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
        arcs=self._entries(xs),
        objective=cost, params=xs.params,
        steps=steps,
        tries=tries,
        message=f"exact after {len(steps)} steps" + (f" ({how})" if how else ""),
    )


def find_extremal(
    self: "Homotopy",
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None = None,
    *,
    n_tries: int = 200,
    seed: "int | Generator" = 0,
    eps0: float | None = None,
    s_max: float = 10.0,
    max_steps: int = 300,
    n_jitter: int = 6,
    tol: float = 1e-10,
) -> HomotopyResult:
    """The automatic solve of ``self.problem`` (the stated problem with its policy).

    ``params`` are the values of ``problem.params``; penalty weights the
    problem defines are not used (:func:`regularize` replaces them), so
    any value will do for them. ``costates`` is ``(low, high)`` (uniform
    per component) or a function ``rng -> lam0``; ``final_time``
    likewise for ``t_f`` (required when it is free). At most ``n_tries``
    random draws are made, from ``seed`` (an int or a
    ``numpy.random.Generator``). ``eps0`` is the first smoothing weight
    (by default :meth:`_first_eps`) and ``s_max`` how many decades ``eps`` may
    fall; ``n_jitter`` is the
    number of extra seeds, with perturbed junction times, per candidate
    structure. Returns a :class:`HomotopyResult`.

    Parameters
    ----------
    params : ArrayLike
        Parameter values.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None, default None
        Distribution of the final time, when that is free.
    n_tries : int, default 200
        The most random draws.
    seed : int | Generator, default 0
        Seed of the draws, or their generator.
    eps0 : float | None, default None
        The first smoothing weight (default: from the problem).
    s_max : float, default 10.0
        Decades the smoothing weight falls.
    max_steps : int, default 300
        The most steps of the continuation.
    n_jitter : int, default 6
        How many times each candidate is retried with perturbed times.
    tol : float, default 1e-10
        The residual's norm at convergence.

    Returns
    -------
    HomotopyResult
        The extremal, or why none was found.
    """
    params = np.asarray(params, dtype=float).reshape(-1)
    self._carried = {}                 # R61: Jacobians are carried within a solve only
    if len(params) != len(self.problem.params):
        raise ValueError(f"expected {len(self.problem.params)} parameters "
                         f"{[str(p) for p in self.problem.params]}, got {len(params)}")
    self.params = params
    if eps0 is None:
        eps0 = self._first_eps(params)
    if self.kr.FREE_FINAL_TIME and final_time is None:
        raise ValueError("the final time is free: give a final_time distribution")
    broken = self._limits_broken_at_the_ends()
    if broken:
        return HomotopyFailure(last=None, steps=[], tries=0, message=f"infeasible: {'; '.join(broken)}")
    rng = np.random.default_rng(seed)
    shoot, sol, eps0, tries = self._first_solution(costates, final_time, rng, eps0, n_tries, tol)
    if sol is None or not sol.success or shoot is None:
        return HomotopyFailure(
            last=None if sol is None else Regularized(sol, None),
            steps=[],
            tries=tries,
            message="no random draw solved the regularized problem",
        )
    self._say(f"regularized solve after {tries} draws, eps = {eps0}")

    if not self.bang_bang and not self.nc:
        # The regularized problem is the exact one.
        cost = self.objective(shoot, sol.v)
        return HomotopySuccess(
            solution=sol,
            shooting=shoot,
            arcs=(),
            objective=cost, params=shoot.params,
            steps=[Step(0.0, np.nan, np.zeros(0), sol.residual_norm)],
            tries=tries,
            message="exact: no bang-bang controls or path constraints",
        )
    steps: list[Step] = []
    # The active-set route goes first unless the exact problem may have
    # singular arcs, which only the penalty route reads; each route gets
    # the other as its fallback.
    first = sol
    kx = self.exact_kernels
    # The active-set route needs every limit to have exact arcs (order 1 or 2).
    can_activate = self.nc and all(self.kr.EXACT_ARCS)
    active_first = can_activate and not any(kx.SINGULAR_ARCS)

    if self.barrier_route and self.nc:
        self.diagnostics.fired("R104")
        hit = self._barrier(first, eps0, s_max, steps, tol, n_jitter, rng)
        if hit is not None:
            return self._extremal(hit, steps, tries, "barrier")
        self._say("barrier route: no exact structure; trying the other routes")

    if active_first:
        out = self._active_routes(first, eps0, s_max, steps, tol, tries)
        if out is not None:
            return out
        if self.kr.system.riding is not None:
            # A stiff penalty on limits this large takes minutes per step, and
            # reads back the structures the active-set route has already tried.
            return HomotopyFailure(
                last=Regularized(sol, shoot),
                steps=steps,
                tries=tries,
                message="no exact structure: the active-set route stalled",
            )
        self._say("active set: no exact structure; trying the penalty route")
    penalty = PenaltyRoute(self, shoot, first, eps0 if self.bang_bang else None, s_max, steps, tol, n_jitter, rng)
    accepted = penalty.run(max_steps)
    if accepted:
        return self._extremal(min(accepted, key=lambda a: a[0]), steps, tries)
    if can_activate and not active_first:
        self._say("penalty route: no exact structure; trying the active-set route")
        out = self._active_routes(first, eps0, s_max, steps, tol, tries)
        if out is not None:
            return out
    shoot, sol = penalty.last
    return HomotopyFailure(
        last=Regularized(sol, shoot),
        steps=steps,
        tries=tries,
        message="no exact structure accepted before the continuation ended",
    )
