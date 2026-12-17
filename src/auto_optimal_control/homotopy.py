"""From a costate distribution to the exact extremal, with no other input.

:func:`solve` (or :class:`Homotopy`, to keep the compiled kernels for several
solves) takes the problem, its parameter values and a distribution of
initial costates (and of ``t_f`` when it is free). Everything else is found:
how, step by step, is described in :mod:`auto_optimal_control.route.extremals`.

The solver's parts are in :mod:`auto_optimal_control.route`, one topic per module.
:class:`Homotopy` holds what outlives a solve (the problem's kernels, the settings, the
log), and each solve is a :class:`~auto_optimal_control.route.solve.Solve` of its own.
"""

import time
import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import Sampler, SolveScope, Tolerances
from auto_optimal_control.policy import Lexicographic, SecondaryCost, analyze, resolve
from auto_optimal_control.pontryagin import OUTLINE_ABOVE_OPS
from auto_optimal_control.problem import OptimalControlProblem
from auto_optimal_control.route import extremals, neighbours, reversal
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.family import ProblemFamily
from auto_optimal_control.route.log import Log
from auto_optimal_control.route.memory import SeedCache
from auto_optimal_control.route.pipeline import default_pipelines
from auto_optimal_control.route.regularization import barrier, exact, regularize
from auto_optimal_control.route.results import (
    Costates,
    FinalTime,
    HomotopyFailure,
    HomotopyResult,
    HomotopySuccess,
    Regularized,
    SolveOptions,
    Step,
    reached,
)
from auto_optimal_control.route.settings import Settings
from auto_optimal_control.route.solve import Solve

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.random import Generator

__all__ = [
    "Costates", "FinalTime", "Homotopy", "HomotopyFailure", "HomotopyResult", "HomotopySuccess", "Regularized",
    "Settings", "SolveOptions", "Step", "barrier", "exact", "reached", "regularize", "solve",
]


class Homotopy:
    """The regularized and exact kernels of one problem, and the automatic solve.

    The kernels do not depend on the parameter values, so one instance
    serves every :meth:`solve`.

    Parameters
    ----------
    problem : OptimalControlProblem
    cache_dir : path, optional
        Where the compiled kernels are cached.
    rtol, atol : float
        Integration tolerances of the shooting.
    verbose : bool or int
        Print each step; 2 also prints every solve of the active-set route.
    policy : str or policy object
        What to do when the problem's optimal motion is not unique as stated
        (:mod:`~auto_optimal_control.policy`): ``"auto"`` (a
        :class:`~auto_optimal_control.policy.SecondaryCost` when needed),
        ``"as_stated"``, ``"strict"`` (raise), or a ``SecondaryCost`` or
        ``Lexicographic``. ``analysis`` holds what was found and
        ``problem`` the problem actually solved.
    outline_above : int or None
        Path constraints with more operations than this go on a tape and
        their arcs are solved at run time (:func:`~auto_optimal_control.pontryagin.derive`).
    """

    def __init__(
        self,
        problem: OptimalControlProblem,
        *,
        cache_dir: "Path | None" = None,
        rtol: float = 1e-12,
        atol: float = 1e-12,
        verbose: bool = False,
        policy: str | Lexicographic | SecondaryCost = "auto",
        outline_above: int = OUTLINE_ABOVE_OPS,
    ) -> None:
        self.stated = problem
        self.analysis = analyze(problem)
        self.policy = resolve(policy, self.analysis)
        self.policy_text = "" if self.policy is None else self.policy.describe(self.analysis)
        #: With the lexicographic policy, each component's own solver and its states' indices.
        self.stages: list[tuple[Homotopy, list[int]]] = []
        if isinstance(self.policy, SecondaryCost):
            problem = self.policy.apply(problem, self.analysis)
        elif isinstance(self.policy, Lexicographic):
            parts, problem = self.policy.stages(problem, self.analysis)
            self.stages = [(Homotopy(sub, cache_dir=cache_dir, rtol=rtol, atol=atol,
                                     verbose=verbose, policy="as_stated",
                                     outline_above=outline_above), idx)
                           for sub, idx in parts]
        if self.policy is not None and policy == "auto":
            name = self.stated.name or "problem"
            warnings.warn(f"{name}: {self.analysis}\nApplied the default policy, "
                          f"{self.policy_text}. Pass policy= to choose another.", stacklevel=2)
        self.problem = problem
        self.options = Tolerances(rtol=rtol, atol=atol)
        self.log = Log(verbose)
        #: The problem's regularized, exact and barrier versions, and their kernels.
        self.family = ProblemFamily(self.stated, problem, self.policy, self.analysis, cache_dir, outline_above)
        #: Budgets and the switch of every rule (``route.rules.RULES`` specifies each).
        self.settings = Settings(path_options=self.options)
        if self.family.kr.system.riding is not None:
            self.settings.active_set_seconds = 300.0     # many arcs, and no penalty route to fall back on
        #: The path step's rules at each hook (``route.pipeline``): a hook's behaviour is the composition of its
        #: pipeline's rules that are on.
        self.pipelines = default_pipelines()
        self.seeds = SeedCache()
        #: The last solve (None before one).
        self.last: Solve | None = None
        self.family.prepare()

    @property
    def diagnostics(self) -> Diagnostics:
        """What the last solve ran into (nothing before one)."""
        return Diagnostics() if self.last is None else self.last.diagnostics

    def at(self, params: ArrayLike) -> Solve:
        """A solve at ``params``, not yet run: what the route's functions take.

        Parameters
        ----------
        params : ArrayLike
            Values of ``problem.params``.

        Returns
        -------
        Solve
            The solve, with a memory and counters of its own.
        """
        return Solve(family=self.family, settings=self.settings, options=self.options,
                     params=np.asarray(params, dtype=float).reshape(-1), pipelines=self.pipelines, log=self.log,
                     seeds=self.seeds)

    def solve(
        self,
        params: ArrayLike,
        costates: Costates,
        final_time: FinalTime | None = None,
        *,
        start: HomotopyResult | Sequence[HomotopyResult | None] | None = None,
        start_least: bool = False,
        start_only: bool = False,
        **options: Unpack[SolveOptions],
    ) -> HomotopyResult:
        """From a costate distribution to the exact extremal.

        ``params`` are the values of the stated problem's parameters; the
        policy, if one applies, is handled here (see :class:`Homotopy`).
        ``start``, an exact result of this problem at other parameters (or a list of
        them, tried in order), is continued to these first
        (:func:`~auto_optimal_control.route.neighbours.from_neighbour`); the
        first that continues is the answer, or with ``start_least=True`` the one of least
        objective among all that do (each may reach another extremal); with
        ``start_only=True`` no costate draws follow when none continues. The rest of the
        options are those of :func:`~auto_optimal_control.route.extremals.find_extremal`.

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
            Options of :func:`~auto_optimal_control.route.extremals.find_extremal`.

        Returns
        -------
        HomotopyResult
            The extremal, or why none was found.
        """
        params = np.asarray(params, dtype=float).reshape(-1)
        if len(params) != len(self.stated.params):
            raise ValueError(f"expected {len(self.stated.params)} parameters "
                             f"{[str(p) for p in self.stated.params]}, got {len(params)}")
        run = self.at(params)
        seconds = self.settings.solve_seconds
        if seconds is not None:
            run = replace(run, end=time.perf_counter() + seconds, settings=replace(
                self.settings, active_set_seconds=min(self.settings.active_set_seconds, seconds)))
        self.last = run
        sink, deadline = SolveScope.sink, SolveScope.deadline
        SolveScope.sink = run.diagnostics.evaluations
        if run.end is not None:
            # Every propagation fails past the budget, so one long draw or root-find
            # cannot carry the solve far beyond it (a 300 s cap ran to 551 s).
            SolveScope.deadline = run.end
        starts = [start] if isinstance(start, HomotopySuccess | HomotopyFailure) else list(start or ())
        try:
            if self.stages:
                r = self._lexicographic(run, costates, final_time, **options)
            else:
                r = _from_starts(run, starts, start_least, costates, final_time, **options)
                if r is None and start_only:
                    r = HomotopyFailure(last=None, steps=[], tries=0, message="no neighbour continued")
                elif r is None:
                    r = _either_way(run, costates, final_time, **options)
        finally:
            SolveScope.sink, SolveScope.deadline = sink, deadline
        r.policy = self.policy_text
        r.diagnostics = run.diagnostics.summary()
        return r

    def _lexicographic(
        self, run: Solve, costates: Costates, final_time: FinalTime | None, **options: Unpack[SolveOptions],
    ) -> HomotopyResult:
        """Each component's minimum time, then minimum effort at ``(1 + delta) T*``."""
        policy = self.policy
        if not isinstance(policy, Lexicographic):
            raise RuntimeError("the lexicographic solve needs the lexicographic policy")
        stages: list[HomotopyResult] = []
        times: list[float] = []
        for h, idx in self.stages:
            part: Costates
            if callable(costates):
                def drawn(rng: "Generator", f: Sampler = costates, idx: Sequence[int] = idx) -> NDArray[np.float64]:
                    return np.asarray(f(rng))[idx]
                part = drawn
            else:
                lo, hi = (np.asarray(b, dtype=float)[idx] for b in costates)
                part = ([float(x) for x in lo], [float(x) for x in hi])
            r = h.solve(run.params, part, final_time, **options)
            stages.append(r)
            if isinstance(r, HomotopyFailure):
                return HomotopyFailure(last=r.last, steps=r.steps, tries=r.tries,
                                       message=f"the minimum time of component {len(stages)} was not found: "
                                               f"{r.message}", stages=stages)
            times.append(r.solution.tf)
        tf = (1.0 + policy.delta) * max(times)
        self.log.say(f"lexicographic: component minimum times {times}, t_f = {tf}")
        r = extremals.find_extremal(run.at(np.append(run.params, tf)), costates, None, **options)
        r.stages = stages
        r.message = (f"t_f = (1 + {policy.delta}) * {max(times):.12g}; " + r.message)
        return r


def _from_starts(
    run: Solve, starts: Sequence[HomotopyResult | None], least: bool, costates: Costates,
    final_time: FinalTime | None, **options: Unpack[SolveOptions],
) -> HomotopyResult | None:
    """The exact extremal continued from a neighbour's answer, or ``None``."""
    best: HomotopySuccess | None = None
    for s in starts:
        got = neighbours.from_neighbour(run, s, options.get("tol", 1e-10))
        if got is not None and (best is None or got.objective < best.objective):
            best = got
        if best is not None and not least:
            break
    if best is not None or not run.settings.neighbour_route:
        return best
    # Rule R102: one route from each neighbour in turn, its structure free to
    # change on the way (the fixed-structure continuation above failed).
    for s in starts:
        route = replace(run, start=s, settings=replace(run.settings, portfolio=[]))
        r = extremals.find_extremal(route, costates, final_time, **options)
        if r.exact:
            return r
    return None


def _either_way(
    run: Solve, costates: Costates, final_time: FinalTime | None, **options: Unpack[SolveOptions],
) -> HomotopyResult:
    """The automatic solve, and where it fails the time-reversed problem's (rule R4)."""
    r = extremals.find_extremal(run, costates, final_time, **options)
    left = None if run.end is None else run.end - time.perf_counter()
    if r.exact or not run.settings.reversal or (left is not None and left <= 0):
        return r
    if left is not None:
        run = run.with_settings(replace(
            run.settings, active_set_seconds=min(run.settings.active_set_seconds, left)))
    back = reversal.through_reversal(run, costates, final_time, **options)
    if back is None:
        return r
    run.diagnostics.fired("R4")
    return back


def solve(
    problem: OptimalControlProblem,
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None = None,
    *,
    cache_dir: "Path | None" = None,
    verbose: bool = False,
    policy: str | Lexicographic | SecondaryCost = "auto",
    **options: Unpack[SolveOptions],
) -> HomotopyResult:
    """:meth:`Homotopy.solve` in one call: see :class:`Homotopy` and the module docs.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem to solve.
    params : ArrayLike
        Its parameter values.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None, default None
        Distribution of the final time, when that is free.
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    verbose : bool, default False
        Log each step.
    policy : str | Lexicographic | SecondaryCost, default 'auto'
        What to do when the optimal motion is not unique (:mod:`~auto_optimal_control.policy`).
    **options : Unpack[SolveOptions]
        Options of :meth:`Homotopy.solve`.

    Returns
    -------
    HomotopyResult
        The extremal found, or why none was.
    """
    return Homotopy(problem, cache_dir=cache_dir, verbose=verbose, policy=policy).solve(
        params, costates, final_time, **options)
