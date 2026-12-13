"""From a costate distribution to the exact extremal, with no other input.

:func:`solve` (or :class:`Homotopy`, to keep the compiled kernels for several
solves) takes the problem, its parameter values and a distribution of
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

import itertools
import logging
import math
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeVar, Unpack

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.build import build_kernels, running_cost
from auto_optimal_control.diagnostics import Diagnostics, DiagnosticsSummary
from auto_optimal_control.expressions import substitute
from auto_optimal_control.pipeline import (
    Accept,
    ExactContext,
    Fold,
    Leg,
    LegMemory,
    Reject,
    Rescued,
    Retry,
    RouteState,
    Settle,
    SettleContext,
    SolveStructure,
    StepContext,
    Turn,
    default_pipelines,
)
from auto_optimal_control.policy import Lexicographic, SecondaryCost, _effort, _penalized, analyze, resolve
from auto_optimal_control.pontryagin import BARRIER_POWER, OUTLINE_ABOVE_OPS, bang_bang_controls, derive
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.rules import Route
from auto_optimal_control.shooting import (
    ArcEntry,
    ArcTrajectory,
    ArcValues,
    HybrBudget,
    LmBudget,
    MultiArcOptions,
    MultiArcShooting,
    NamedEntry,
    RootBudget,
    Sampler,
    Shooting,
    ShootingError,
    SingleShooting,
    Tolerances,
    _chains_of,
    sample_segment,
)

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from pathlib import Path

    from numpy.random import Generator

    from auto_optimal_control.build import Kernels, Trajectory
    from auto_optimal_control.certificates import Certificates
    from auto_optimal_control.shooting import ShootingSolution

logger = logging.getLogger(__name__)

# The path of the continuation is followed to 1e-6: a rough Jacobian steers Newton as well.
PATH_JACOBIAN_RTOL = 1e-7
SEED_ACCEPT = 100.0                # a seed is a guess: how far above tol a stalled Newton may stop

#: Where the smoothing starts for a bang-bang control with a cost of its own, ``a u``:
#: this fraction of ``|a| half`` (:meth:`Homotopy._first_eps`), so that at zero
#: costates the control is past its bound (below 1 is enough). On nine minimum-fuel
#: raises of the orbit census, 0.06 solved all nine and 0.5 seven (Observation O14).
FIRST_EPS_FRACTION = 0.06

#: A reading is ready for exact candidates when the stretches of a bang-bang control
#: strictly between its bounds, other than those read as singular, take at most this
#: share of the horizon; READY_EARLY with rule R91 (Lemma FX: what such a candidate
#: converges to is an extremal however early it is tried).
READY_RAMPS = 0.05
READY_EARLY = 0.3

#: The tolerance of a continuation's intermediate steps from a neighbour
#: (:meth:`Homotopy._from_neighbour`); its last step is solved to the solve's own.
NEIGHBOUR_PATH_TOL = 1e-8

#: An exact answer with bang-bang controls is rejected when its residual, evaluated
#: again without the STM, exceeds this (or a hundred times the solve's own).
REPLAY_TOLERANCE = 1e-6

#: The barrier route (rule R104, Lemma IP): each limit's interior penalty is
#: ``delta (off - g)^(-BARRIER_POWER)`` (:data:`~auto_optimal_control.pontryagin.BARRIER_POWER`).
#: Where the route starts: each limit's offset this share of its scale above the
#: unconstrained solution's peak, and its barrier weight this share of the cost there.
BARRIER_CLEARANCE = 0.1
BARRIER_START = 1e-2
#: Shooting nodes of the barrier route's multiple shooting (segments of the horizon).
BARRIER_NODES = 24
#: The barrier weights are brought up to BARRIER_START over this many decades, from
#: where they hardly act (a step that fails holds them where they got to).
BARRIER_RAMP = 6.0
#: How a barrier solution is read: a limit whose smallest margin is within BARRIER_NEAR
#: of its scale is on its limit where the margin is within BARRIER_BAND times that
#: smallest margin.
BARRIER_NEAR = 5e-2
BARRIER_BAND = 3.0

EPS = "eps_reg"
RHO = "rho_reg_"
OFF = "off_reg_"
BAR = "bar_reg_"
WEIGHT = "w_secondary"
_FAILURES = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


# =============================================================================
# The regularized and exact problems
# =============================================================================

def _copy(
    problem: OptimalControlProblem,
    *,
    name: str,
    running_cost: sp.Expr,
    params: Sequence[sp.Symbol],
    path_constraints: Sequence[PathConstraint],
) -> OptimalControlProblem:
    return OptimalControlProblem(
        name=name, time=problem.time, states=problem.states, controls=problem.controls,
        dynamics=problem.dynamics, running_cost=running_cost,
        terminal_cost=problem.terminal_cost, initial_state=dict(problem.initial_state),
        terminal_constraints=problem.terminal_constraints, initial_time=problem.initial_time,
        final_time=problem.final_time, params=params, control_sets=problem.control_sets,
        path_constraints=path_constraints, kinks=problem.kinks, certified=problem.certified)


def regularize(
    problem: OptimalControlProblem, bang_bang: Sequence[sp.Symbol] | None = None,
) -> tuple[OptimalControlProblem, sp.Symbol | None, tuple[sp.Symbol, ...]]:
    """The problem with a smoothing weight, and a penalty weight and an offset per path constraint.

    Each bang-bang control ``u`` in ``[lo, hi]`` gets
    ``eps ((u - mid) / half)^2 / 2`` in the running cost (``mid`` and
    ``half`` the middle and half-width of its range), so its law becomes
    ``clip(mid - half^2 S / eps)``. Each path constraint ``g <= 0`` gets the
    exterior penalty weight ``rho_reg_<name>`` and becomes
    ``g - off_reg_<name> <= 0``: an offset loosens the limit, and tightening
    it back to zero is how :class:`Homotopy` brings a limit into play. All
    are runtime parameters, appended to ``problem.params`` in that order
    (``eps_reg`` first, when there are bang-bang controls, then the weights,
    then the offsets). Penalty weights the problem gives itself are replaced.
    ``bang_bang`` defaults to :func:`bang_bang_controls`.

    Returns ``(problem, eps, rhos)``: the regularized problem, the ``eps``
    symbol (``None`` without bang-bang controls) and the ``rho`` symbols.
    """
    if bang_bang is None:
        bang_bang = bang_bang_controls(problem)
    params, cost, eps = list(problem.params), problem.running_cost, None
    if bang_bang:
        eps = sp.Symbol(EPS, positive=True)
        params.append(eps)
        boxes = {cs.control: cs for cs in problem.control_sets if isinstance(cs, Box)}
        for u in bang_bang:
            lo, hi = boxes[u].lower, boxes[u].upper
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            cost = cost + eps * ((u - mid) / half) ** 2 / 2
    rhos = tuple(sp.Symbol(RHO + c.name, nonnegative=True) for c in problem.path_constraints)
    offs = tuple(sp.Symbol(OFF + c.name, real=True) for c in problem.path_constraints)
    limits = [PathConstraint(c.expr - o, c.name, penalty=r)
              for c, r, o in zip(problem.path_constraints, rhos, offs, strict=True)]
    reg = _copy(problem, name=(problem.name or "problem") + "_regularized", running_cost=cost,
                params=params + list(rhos) + list(offs), path_constraints=limits)
    return reg, eps, rhos


def exact(problem: OptimalControlProblem) -> OptimalControlProblem:
    """The problem with its path-constraint penalties removed."""
    return _copy(problem, name=problem.name or "problem", running_cost=problem.running_cost,
                 params=problem.params,
                 path_constraints=[PathConstraint(c.expr, c.name)
                                   for c in problem.path_constraints])


def barrier(
    problem: OptimalControlProblem, bang_bang: tuple[sp.Symbol, ...] | None = None,
) -> tuple[OptimalControlProblem, sp.Symbol | None, tuple[sp.Symbol, ...]]:
    """The problem with a smoothing weight, and a barrier weight and an offset per path constraint.

    As :func:`regularize`, with each limit's exterior penalty replaced by the interior
    penalty ``bar_reg_<name> (off_reg_<name> - g)^(-BARRIER_POWER)``
    (:class:`~auto_optimal_control.problem.PathConstraint`'s ``barrier``): the limit's
    barrier weight in the penalty weight's place in the parameter vector, so
    :meth:`Homotopy.regularized_params` builds both. The kernels still locate each
    limit's crossings, which a solution of the barrier problem must not have (Lemma IP).

    Returns ``(problem, eps, deltas)``.
    """
    reg, eps, rhos = regularize(problem, bang_bang)
    deltas = tuple(sp.Symbol(BAR + c.name, nonnegative=True) for c in problem.path_constraints)
    swap = dict(zip(rhos, deltas, strict=True))
    bar = _copy(reg, name=(problem.name or "problem") + "_barrier", running_cost=reg.running_cost,
                params=[swap.get(q, q) for q in reg.params],
                path_constraints=[PathConstraint(c.expr, c.name, barrier=d)
                                  for c, d in zip(reg.path_constraints, deltas, strict=True)])
    return bar, eps, deltas


# =============================================================================
# Results
# =============================================================================


#: The initial costates' distribution: a box ``(low, high)``, or a function of a generator.
Costates: TypeAlias = tuple[Sequence[float], Sequence[float]] | Sampler
#: The final time's distribution: an interval ``(low, high)``, or a function of a generator.
FinalTime: TypeAlias = tuple[float, float] | Sampler


class SolveOptions(TypedDict, total=False):
    """The keyword options of :meth:`Homotopy.solve` (see :meth:`Homotopy._solve`)."""

    n_tries: int
    seed: "int | Generator"
    eps0: float | None
    s_max: float
    max_steps: int
    n_jitter: int
    tol: float


@dataclass(frozen=True, eq=False)
class Reading:
    """A regularized solution as :meth:`Homotopy._read` labels it: the samples ``t``,
    ``z``, ``u``, the duration ``T`` from ``t0`` to ``tf``, the start ``z0``, per limit
    its violated intervals, and per bang-bang control its bound labels (1, 0, -1)."""

    t: NDArray[np.float64]
    z: NDArray[np.float64]
    u: NDArray[np.float64]
    T: float
    t0: float
    tf: float
    z0: NDArray[np.float64]
    violated: list[list[tuple[float, float]]]
    labels: dict[sp.Symbol, NDArray[np.int64]]


#: A candidate structure's event, by time: ``(kind, limit or control, start, end, joined)``;
#: a boundary arc or touch names its limit, a singular arc or switch its control (a switch
#: has ``start == end``), and ``joined`` marks a singular arc that follows a boundary arc.
Event = tuple[str, "int | sp.Symbol", float, float, bool]
#: A candidate structure's special arcs and switches: ``(kind, limit or control, start, end)``.
Candidate = list[tuple[str, "int | sp.Symbol", float, float]]
#: A candidate's guess for one arc, by kind: ``[t_in, t_out, None]`` for a boundary arc,
#: ``[t_c, None]`` for a touch (their jumps fitted later), ``(t_in, t_out)`` for a singular
#: arc, ``t_out`` for a joined one and ``t_s`` for a switch.
Guess = float | tuple[float, float] | list[float | None]
#: The fixed initial or final state as a function of the parameters.
EndFn = Callable[[Sequence[float]], Sequence[float]]
#: A structure solved at a smoothing weight: ``(cost or weight, shooting, solution)``.
Solved = tuple[float, MultiArcShooting | SingleShooting, "ShootingSolution"]
#: A structure as given (its arcs and values) and its solve.
Speculated = tuple[
    tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]],
    MultiArcShooting | SingleShooting,
    "ShootingSolution",
]


#: Either kind of shooting, kept through a method that copies one.
ShootingT = TypeVar("ShootingT", bound=Shooting)


def _arc_id(aid: int | None) -> int:
    """A held segment's arc id (a free segment has none)."""
    if aid is None:
        raise ValueError("a held segment names its arc")
    return aid


def _control_of(named: "int | sp.Symbol") -> sp.Symbol:
    """The control a singular arc or switch of a candidate structure names."""
    if not isinstance(named, sp.Symbol):
        raise TypeError(f"limit {named} where a control was expected")
    return named

#: A newborn arc and its values: ``((kind, limit), (entry, exit, jumps))`` for a boundary
#: arc, ``((kind, limit), (time, jump))`` for a touch.
Born = tuple[tuple[str, int], tuple[float, float] | tuple[float, float, NDArray[np.float64]]]
#: Equations' residual ``R``, or ``(R, J)`` with their Jacobian.
Equations = NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]


class BlockSystem(Protocol):
    """One component's equations in its costates at ``t_f`` (and in ``t_f`` when
    ``free``): ``R``, or ``(R, J)`` with the Jacobian."""

    def __call__(
        self, lam: NDArray[np.float64], tf: float, free: bool, with_jacobian: bool = True, /,
    ) -> "Equations": ...


#: A structure: its arcs ``(kind, limit)`` and their values.
Structure = tuple[list[tuple[str, int]], list[ArcValues]]


@dataclass
class Step:
    """One continuation step: the weights, the residual and what was tried.

    ``s`` is how many decades ``eps`` has fallen from its start (0 without
    bang-bang controls), ``rho`` the penalty weights, ``candidates`` how many
    exact solves were tried from this step's reading, ``accepted`` whether
    one passed. On the active-set route ``structure`` is the set of arcs
    the smoothed solution has at that step.
    """

    s: float
    eps: float
    rho: NDArray[np.float64]
    residual: float
    candidates: int = 0
    accepted: bool = False
    structure: tuple[ArcEntry, ...] = ()



@dataclass
class _PenaltyState:
    """The penalty route's last solution: ``(le, m)`` and ``(v, sol)`` there, and the
    one before (``(v, step)``) for the secant guess; ``deadline`` its time budget."""

    le: float
    m: NDArray[np.float64]
    v: NDArray[np.float64]
    sol: "ShootingSolution"
    prev: tuple[NDArray[np.float64], float] | None = None
    deadline: float = math.inf


@dataclass
class _BarrierState:
    """The barrier route's last solution ``v`` and the one before (``(v, step)``)."""

    v: NDArray[np.float64]
    prev: tuple[NDArray[np.float64], float] | None = None


@dataclass(eq=False)
class HomotopySuccess:
    """:meth:`Homotopy.solve` found an exact extremal.

    ``solution`` solves the exact problem with ``shooting``, a :class:`SingleShooting`
    or :class:`MultiArcShooting` on the exact kernels, at ``params``. ``arcs`` is
    the structure found, as :class:`MultiArcShooting` entries (empty: free arcs only,
    bang-bang switches included), and ``objective`` the exact cost ``phi + int L``.
    ``steps`` logs the continuation, ``tries`` the random draws of the first solve, and
    ``message`` says how it ended. ``policy`` describes the policy applied to a
    degenerate problem (empty: solved as stated); with
    :class:`~auto_optimal_control.policy.Lexicographic`, ``stages`` holds the
    minimum-time result of each component.
    """

    solution: "ShootingSolution"
    shooting: MultiArcShooting | SingleShooting
    arcs: "tuple[NamedEntry, ...]"
    objective: float
    #: The parameters the exact problem was solved at (a neighbour's start may carry
    #: more: :meth:`Homotopy.solve` reads its own leading ones).
    params: NDArray[np.float64]
    steps: list[Step] = field(default_factory=list)
    tries: int = 0
    message: str = ""
    policy: str = ""
    stages: list["HomotopyResult"] = field(default_factory=list)
    #: What the solve ran into (:class:`~auto_optimal_control.diagnostics.Diagnostics`).
    diagnostics: DiagnosticsSummary = field(default_factory=DiagnosticsSummary)

    @property
    def exact(self) -> bool:
        return True


@dataclass(frozen=True, eq=False)
class Regularized:
    """The last regularized solution a failed solve reached: ``shooting`` on the
    regularized kernels, or None for the best of the first random draws, none of which
    solved."""

    solution: "ShootingSolution"
    shooting: MultiArcShooting | SingleShooting | None


@dataclass(eq=False)
class HomotopyFailure:
    """:meth:`Homotopy.solve` found no exact extremal: the last regularized solution it
    reached (None if none), and the log and fields of :class:`HomotopySuccess`."""

    last: Regularized | None
    steps: list[Step] = field(default_factory=list)
    tries: int = 0
    message: str = ""
    policy: str = ""
    stages: list["HomotopyResult"] = field(default_factory=list)
    diagnostics: DiagnosticsSummary = field(default_factory=DiagnosticsSummary)

    @property
    def exact(self) -> bool:
        return False


#: What :meth:`Homotopy.solve` returns.
HomotopyResult: TypeAlias = HomotopySuccess | HomotopyFailure


def reached(result: HomotopyResult) -> "ShootingSolution | None":
    """The exact solution of a success, or the last regularized one a failure reached
    (None if it reached none)."""
    if isinstance(result, HomotopySuccess):
        return result.solution
    return None if result.last is None else result.last.solution


# =============================================================================
# The solver
# =============================================================================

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

    #: The route's integration tolerance (Rule R74), None for the shooting's own.
    path_rtol: float | None = None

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
        self._stages: list[tuple[Homotopy, list[int]]] | None = None
        if isinstance(self.policy, SecondaryCost):
            problem = self.policy.apply(problem, self.analysis)
        elif isinstance(self.policy, Lexicographic):
            parts, problem = self.policy.stages(problem, self.analysis)
            self._stages = [(Homotopy(sub, cache_dir=cache_dir, rtol=rtol, atol=atol,
                                      verbose=verbose, policy="as_stated",
                                      outline_above=outline_above), idx)
                            for sub, idx in parts]
        if self.policy is not None and policy == "auto":
            name = self.stated.name or "problem"
            warnings.warn(f"{name}: {self.analysis}\nApplied the default policy, "
                          f"{self.policy_text}. Pass policy= to choose another.", stacklevel=2)
        self.problem = problem
        #: The problem's parameters of the current solve (none before one).
        self.params: NDArray[np.float64] = np.zeros(0)
        self.cache_dir = cache_dir
        self.options = Tolerances(rtol=rtol, atol=atol)
        self.verbose = verbose
        self.attempt_evaluations = 60      # MINPACK evaluations per exact attempt
        self.attempt_nfev = 50000          # right-hand-side evaluations per arc
        #: Right-hand-side evaluations per boundary arc solved at run time. A riding that
        #: can be held needs a few dozen to a few thousand (the census's arm, measured on
        #: five hard cases: medians 14 to 42, at most 610 with the STM and 3914 without);
        #: one that cannot runs away with ever shorter steps until a cap stops it, which
        #: at ``attempt_nfev`` cost 4 to 5 s per failed seed with the STM.
        self.riding_nfev = 10000
        #: The same with the STM, where each evaluation is dearer: holdable ridings needed
        #: at most 610 there, and a runaway costs about 0.1 ms per evaluation.
        self.riding_stm_nfev = 2000
        self.active_set_seconds = 60.0     # time budget of the active-set route (see below)
        #: Wall-clock budget of a whole solve, the reversed problem (rule R4) and the
        #: parallel routes' grace included; None leaves each route its own budget.
        self.solve_seconds: float | None = None
        self._solve_end = None
        self.active_set_backtracks = 8     # structures the active-set route may back out of
        # Where the limit offsets start: "together" (just above every peak) or "staggered"
        # (rule R1: a random head start per limit, drawn with offset_seed).
        self.offset_start = "together"
        self.offset_seed = 0
        # Rule R4: when a solve fails and the problem is certified time-reversible, solve
        # the reversed problem and map its extremal back (Lemma F).
        self.reversal = True
        self.split_rising = True
        self.holdable_births = True
        self.width_steps = False
        self.merge_touching = True
        self.offset_order = "joint"
        #: Rule R15: routes to try after the first fails, as attribute settings (each
        #: gets an equal share of the time left); empty for one route.
        self.portfolio: list[Route] = []
        self.stall_seconds = 60.0
        #: The path step's rules at each hook (``pipeline.py``): a hook's behaviour is
        #: the composition of its pipeline's rules that are on.
        self.pipelines = default_pipelines()
        #: Run the portfolio's routes at once in forked processes (one core each).
        self.parallel_routes = False
        #: Rule R72 (Observation O7): with parallel routes, the first ``route_width`` start
        #: at once and the rest join after ``route_delay`` seconds.
        self.staged_routes = False
        #: Rule R75 (Lemma DT): riding arcs' STMs in path problems from FNI's decoupled
        #: tangent propagator at this tolerance (None: integrated with the state).
        self.tangent_rtol = None
        #: Rule R78 (Lemma HE): held-set guards also tested at this many points inside
        #: each step of a riding arc (0: at the step's end only).
        self.held_interior = 0
        #: With parallel routes, the answer a route accepted is taken as it is (its exact
        #: shooting rebuilt here), not solved again in the parent.
        self.trust_routes = True
        #: Rule R74 (Lemma TB): the active-set route integrates to this tolerance (None:
        #: path_options as given); 1e-10 when the rule is on.
        self.path_rtol = None
        self.route_width = 4
        self.route_delay = 6.0
        #: R72: which routes (1-based) start first (None: the first ``route_width``); chosen
        #: by Observation O7's schedule model on the routes measured with R74 and R75.
        self.route_first = (1, 2, 5, 6)
        self.corner_touches = False         # rule R12: refuted by Lemma L (see the note)
        self.corner_rel = 1e-2              # R12: how near the edge a peak must be
        #: Rule R16: after a step that overshoots a birth, place the next one at the
        #: birth by a secant on the peak excess (Lemma N), not by halving.
        self.locate_births = False
        #: Rule R25: after a step that crosses a split (an order-1 arc's density turns
        #: negative inside it), place the next one at the split by a secant on the
        #: density (V2), not by settling the split far from it.
        self.locate_splits = False
        #: How large an event inside a step may be and still be repaired where the step
        #: landed (relative: a birth's peak excess to the limit's scale, a split's rise
        #: to max(1, |mu|)); a larger one is located first (R16, R25).
        self.locate_tol = 1e-3
        #: Rule R26: a violation near an arc of its limit is born as a new arc when the
        #: limit is strictly below its level somewhere between them (event E1, Lemma E),
        #: rather than widening the arc over it.
        self.separate_births = False
        #: Rule R27: R5's split is offered first with the gap of Lemma E3's moment
        #: conditions: mu equal at its ends, and D (mu - mu(a)) integrating to zero.
        self.split_normal_form = False
        #: Rule R28: a split R5 or R27 offers is taken only if the limit's multiplier no
        #: longer rises on the solution and no piece or gap has zero width (V4).
        self.split_must_resolve = False
        #: Rule R29 (Lemma U): when an arc's multiplier starts to rise where the limit's
        #: own control joins the held set, the piece is offered first leaving just
        #: before that moment.
        self.exit_before_saturation = False
        #: Rule R30 (V1's order monitor on the route): a solution whose junctions have
        #: crossed is not accepted. A crossing larger than ``locate_tol`` (of T) in one
        #: step means a shorter step; a smaller one is the reorder (E5), and a reorder
        #: that crosses back again has not continued the event.
        self.watch_order = False
        #: Rule R38: junctions of different limits that cross by less than
        #: ``coincide_tol`` of T are coincident, not crossed: the order monitor (R30), the
        #: retiring of arcs and acceptance read them as in order. Symmetry makes events
        #: coincide exactly (rest-to-rest rate peaks at T/2), and Newton then leaves
        #: them crossed by rounding, which R30 chased step after step.
        self.coincident_junctions = False
        self.coincide_tol = 1e-8
        #: Rule R39 (a hand-over, Lemma K's forced exit): when R30's reorder of two
        #: junctions of different limits crosses back, each order's solution pushes
        #: them past each other, so they are one junction. They are tied: the earlier
        #: event's own row gives way to its time equal to the next one's, and the tie
        #: stays wherever the two events are adjacent. Acceptance judges the result.
        self.handover_ties = False
        self._ties = set()
        #: Rule R31 (V1's jump monitor on the route): an order-1 arc whose entry
        #: multiplier pi is negative goes. By Lemma H, 0 <= mu <= pi on the arc, so at
        #: pi = 0 the multiplier vanishes on it and the arc dies without moving the motion.
        self.retire_negative = False
        #: Rule R33: R5 splits the arc whose multiplier rises most relative to its own
        #: largest value on the arc. Scaling a limit's function by k scales its
        #: multiplier by 1/k, so only the relative rise compares limits; a rise one arc
        #: induces in another (Lemma P: eta jumps where the held set changes) is small
        #: relative to that arc's multiplier.
        self.relative_rise = False
        #: Rule R34: R5's split is also offered seeded by continuity (the first piece
        #: keeps the arc's entry jump) with the gap wider, by half and twice the rise's
        #: stretch on each side: Lemma E3's gap contains the held-set window, and the
        #: arc held there widens once the split relieves it (a seed, not a structure).
        self.wide_gaps = False
        #: Rule R35 (Bonnans & Hermant's touch that becomes an arc): at a touch point of
        #: an order-2 limit the limit has a local maximum, so ``g'' <= 0`` there (the
        #: control is continuous). A touch with ``g'' > 0`` is a local minimum, with the
        #: limit violated on both sides: it has become an arc, which takes its place,
        #: short and centred on it, the touch's jump as its entry jump.
        self.touch_curvature = False
        #: Rule R36 (Lemma H2): on an order-2 arc the multiplier of ``g''`` is convex and
        #: falls to zero at the exit, so it must not rise either. Acceptance checks it at
        #: order 2 too, and R5 splits an order-2 arc where it rises, the second piece
        #: entering with the jump that continues the arc's costate there.
        self.order2_rise = False
        #: Rule R37 (Deuflhard's adaptive pathfollowing): Newton's first contraction
        #: theta from a step's predictor sets the step. A theta above
        #: ``contraction_reject`` ends that solve at once (the step is too long for
        #: Newton, and no fallback solver is spent on it), and the next step, after a
        #: success or such a rejection, is ``h * (contraction_target / theta)^(1/p)``:
        #: theta grows like ``h^p`` (p = 2 from the secant predictor, 1 from the last
        #: solution). Steers only; acceptance is unchanged. Below ``contraction_floor``
        #: (in the leg's fraction) a step is solved as without the rule.
        self.contraction_steps = False
        self.contraction_target = 0.25
        self.contraction_reject = 0.5
        self.contraction_floor = 1e-3
        #: Rule R44: a fold of Lemma X (both orders of a crossed pair crossed, at a regular
        #: point with alpha * beta < 0) is passed by arclength: the route turns back on the
        #: other order's branch until the structure changes, then goes on to its target.
        self.fold_turns = False
        self.fold_condition = 1e8          # the largest equilibrated condition of J taken as regular
        self.fold_turn_limit = 4           # turn-backs per route
        #: Rule R45: "corner" tightens the limits at R24's larger weight and then lowers the
        #: weight; "diagonal" lowers it together with the offsets.
        self.weight_path = "corner"
        #: Rule R47: when R24's walk of the weight stalls within ``walk_exact_gap`` decades
        #: of the policy's weight, the exact problem is solved from where it stalled.
        self.walk_exact = False
        self.walk_exact_gap = 0.3
        #: Rule R48: a quadratic predictor through the last three solutions of one
        #: structure, tried before the secant.
        self.quadratic_predictor = False
        #: Rule R46 (Lemma S): after a failed step, the steps grow to at most 0.9 of it
        #: for three successes before probing larger again.
        self.step_memory = False
        #: Rule R41: an exact solution rejected because junctions of different limits
        #: crossed is solved again with the events in the order of their times (E5).
        self.exact_reorders = False
        #: Rule R17: when a step fails while an arc shrinks, extrapolate w^2 (linear
        #: in s by Lemma E) to the arc's death and step past it without the arc.
        self.locate_deaths = False
        #: Rule R54: R25's location is not repeated at a density that jumps (Lemma P).
        self.density_jumps = False
        #: Rule R55 (Lemma AC): path solves judge Newton's steps by the natural
        #: monotonicity test, not by the residual's norm.
        self.natural_monotonicity = False
        #: Rule R61 (Lemma AC): a path solve's chord starts from the last Jacobian of the
        #: same structure instead of a fresh one.
        self.carry_jacobian = False
        #: Rule R63 (Lemma AC 5): a path solve whose first Newton step contracts by more
        #: than 12 ends at once, where its backtracking cannot pass.
        self.hopeless_newton = False
        #: Rule R64 (Lemma V6): an accepted step's successor ends just past the predicted
        #: birth of a limit (the secant of its margin).
        self.births_ahead = False
        #: Rule R65 (Lemma S): after a step cut for an event, resume half the step before.
        self.resume_steps = False
        #: Rule R66 (Lemma IT): a touch point of a limit inside (or at an end of) an arc
        #: of that limit is absorbed into the arc, its jump carried to the arc's entry.
        self.absorb_touches = False
        #: The free-violation checks read the densities' trajectory instead of sampling
        #: the solution again: one integration of each accepted solution for both
        #: (Lemma V1's monitors are functionals of one sampled extremal).
        self.one_sampling = True
        #: Rule R50: an order-2 arc whose width crosses zero inside a step dies there
        #: into a touch (Lemmas E'' and Z): the death is located by the secant and the
        #: touch solved just past it.
        self.order2_deaths = False
        #: Rule R18: an arc whose multiplier rises from its entry (to its exit) is
        #: trimmed to where the rise ends (starts), before any split is tried.
        self.trim_rising = False
        #: Rule R20: an order-1 arc that collapses to zero width with a positive jump is
        #: carried on as an order-1 touch point, and an order-1 birth is offered as a
        #: touch too (after the arc). By Jacobson, Lele & Speyer an order-1 touch is not
        #: an extremal with a strictly convex Hamiltonian; it stands in for an arc too
        #: short to solve, and grows back into one when a violation appears beside it.
        self.collapsed_touches = False
        #: Rule R90: a path solve whose chord fails close to the solution (below
        #: ``path_fallback``) tries Newton with fresh Jacobians and a line search before
        #: MINPACK.
        self.path_newton = False
        #: R90 also tries its Newton on chords that fail with a residual below this
        #: (MINPACK still only below ``path_fallback``).
        self.path_newton_reach = 0.0
        #: Rule R93: after a change of structure, the Euler predictor along the tangent.
        self.tangent_predictor = False
        #: Rule R94: a settle that reaches one structure a third time stops.
        self.settle_cycles = False
        #: Rule R95 (Lemma WS): the predictor from exact tangents dv/ds (Hermite through
        #: the last two solutions of a structure, Euler after a change).
        self.exact_tangents = False
        #: Rule R96 (Kantorovich, with R95): R37's contraction steps with the order of
        #: R95's predictor, steering down to ``contraction_floor``.
        self.kantorovich_steps = False
        #: Rule R97 (with R95): an accepted step's successor ends just past the first
        #: junction coincidence, arc death or birth that the exact tangent puts inside it.
        self.events_ahead = False
        #: R97 also predicts births by the envelope theorem (an extra sampling per step;
        #: R64's secant does without).
        self.events_ahead_births = False
        #: Rule R98: a settle whose rounds alternate two orders of adjacent junctions of
        #: different limits ties them to one instant (R39's rows).
        self.cycle_ties = False
        #: Rule R99: a step whose guess converged and overshot an event is shortened
        #: without trying its other guesses.
        self.one_converged = False
        #: Rule R100: the continuation from a neighbour predicts each step from exact
        #: tangents in the parameters, dv/ds = -J^-1 dR/dp dp/ds (single shooting's
        #: generated sensitivities), Hermite through the last two answers, before the
        #: secant.
        self.neighbour_tangents = False
        #: Rule R101: two junctions the exact tangent brings together within the next step
        #: are decided at their meeting, from first-order conditions: the swapped order
        #: where its gap opens, else one instant (tied, R39's rows).
        self.degenerate_points = False
        #: Rule R102: given a neighbour's answer whose limits are looser (its limits' values
        #: differ by constants), the active-set route starts from it, at offsets that make
        #: this problem the neighbour's, and lowers them to zero with every rule of the
        #: route (births, splits, deaths): a continuation that may change the structure.
        self.neighbour_route = False
        #: Rule R103: an exact answer whose only fault is a rising multiplier on an order-1
        #: arc is split there (the route's split candidates, offered to the exact problem).
        self.exact_splits = False
        self._route_start: HomotopyResult | None = None
        #: The contraction above which the current step's chord gives up (R37), while
        #: a steered step is being solved.
        self._reject_theta: float | None = None
        #: The exact solve starts with Newton steps (fresh Jacobians) from the path
        #: solution, and falls back to MINPACK only if they do not reach the tolerance.
        self.exact_newton = True
        #: The separate seed traces all moving components at once (one integration per
        #: step) rather than one at a time.
        self.joint_seed = True
        #: Rule R21: an exact solution rejected because an order-1 arc's multiplier
        #: rises (Lemma H) is split there, settled on the route at the end of the
        #: offsets (new violations brought in), and solved exactly again.
        self.exact_splits = False
        #: Rule R32: an exact solution rejected because a limit is violated off its
        #: arcs, by less than the route sees (its threshold is 1e-6 of the limit's
        #: scale, the exact check's 1e-7), gets the birth there (E1, Lemma E), settled
        #: on the route at the end of the offsets and solved exactly again, as R21.
        self.exact_births = False
        self._last_rejected = None
        #: Diagnostics of the last solve; snapshots of failed steps go to ``snapshot_dir``
        #: (None: none), named by ``snapshot_tag``; ``check_lemmas`` runs the lemma
        #: oracles on every path solution (slow: for development).
        self.diagnostics = Diagnostics()
        self.snapshot_dir: str | None = None
        self.snapshot_tag: str | None = None
        self.check_lemmas = False
        #: Path solves the active-set route may make (a budget that does not depend on
        #: the machine; ``active_set_seconds`` is the wall-clock one).
        self.max_path_solves = 1500        # rule R2: neutral on the census (see the note)
        self.edge_exits = False         # rule R8: tried, no gain (see the note)
        self._certificates: Certificates | None = None
        self.penalty_seconds = 300.0       # time budget of the penalty route
        #: Rule R104 (Lemma IP): the barrier route goes first, with the other routes as
        #: its fallback, within this budget.
        self.barrier_route = False
        self.barrier_seconds = 60.0
        self.path_options = Tolerances(rtol=rtol, atol=atol)    # along the active-set route
        self.path_evaluations = 240        # MINPACK evaluations per solve on that route
        self.path_fallback = 1e-2          # a chord step that ends below this earns MINPACK
        # Picking a new structure: with parallel > 1, each candidate and `variants` jittered
        # copies of it are solved at once in forked processes, each stopped after
        # candidate_seconds, and the first candidate (in order) that converged is taken.
        self.parallel = 0
        self.variants = 3
        self.candidate_seconds = 2.0
        #: Rule R91: exact candidates from readings whose ramps take up to READY_EARLY of
        #: the horizon, not READY_RAMPS (see :meth:`_candidates`).
        self.early_candidates = False
        #: The shortest continuation step from a neighbour (:meth:`_from_neighbour`), as a
        #: share of the way.
        self.neighbour_min_step = 1.0 / 64
        self.bang_bang = bang_bang_controls(problem)
        # A numeric secondary weight is a runtime parameter of the kernels, after the
        # problem's own: rule R24 walks it down to its value along the route.
        self.weight_symbol, self.weight_value = None, None
        kernel_problem = problem
        if isinstance(self.policy, SecondaryCost) and sp.sympify(self.policy.weight).is_number:
            w = sp.Symbol(WEIGHT, positive=True)
            controls = (_penalized(self.analysis) if self.policy.controls is None
                        else tuple(self.policy.controls))
            kernel_problem = _copy(self.stated, name=problem.name,
                                   running_cost=self.stated.running_cost
                                   + w * _effort(self.stated, controls),
                                   params=[*self.stated.params, w],
                                   path_constraints=self.stated.path_constraints)
            self.weight_symbol, self.weight_value = w, float(self.policy.weight)
        #: Lemma WS: the running cost is L0 + w L1 with L0 free of the states and the
        #: controls (and w nowhere else), so with the costates and multipliers scaled by
        #: 1/w the extremal field does not depend on w (rule R95's exact tangent in w).
        primary = sp.sympify(self.stated.running_cost)
        self.weight_scales = (self.weight_symbol is not None and not self.bang_bang
                              and not (primary.free_symbols
                                       & (set(self.stated.states) | set(self.stated.controls))))
        #: Rule R24: the active-set route brings the limits in with the secondary weight
        #: this many times its value, then walks it down to its value (Lemma W); None
        #: or 1: at its value throughout.
        self.weight_start: int | None = None
        self.regularized_source = kernel_problem
        self.regularized, self.eps_symbol, self.rho_symbols = regularize(kernel_problem,
                                                                        self.bang_bang)
        # Limits ridden at run time have no penalty route, and a penalty's tape in every
        # kernel takes most of the compile.
        self.outline_above = outline_above
        self.kr = build_kernels(derive(self.regularized, penalties_when_riding=False,
                                       outline_above=outline_above), cache_dir=cache_dir)
        if self.kr.system.riding is not None:
            self.active_set_seconds = 300.0     # many arcs, and no penalty route to fall back on
        self.nc = len(problem.path_constraints)
        self._kx = None
        self._kb = None
        self._ends: tuple[EndFn | None, EndFn | None] | None = None
        self._seed_key = self._seed = None
        t, x, p = problem.time, problem.states, problem.params
        self._terminal = sp.lambdify((t, x, p), problem.terminal_cost, "numpy")
        # The symbolic work that depends on the problem alone, not on a solve's parameters,
        # is done here with the kernels: the ends' functions, and R23's closed-form
        # certificate of the free arcs (Lemma T). On first use it fell inside the first
        # solve, about 1.5 s on the arm.
        self._end_functions()
        if MultiArcShooting.closed_free_default:
            _chains_of(self.kr)

    def _say(self, *args: str) -> None:
        if self.verbose:
            logger.info(' '.join(map(str, args)))

    def _detail(self, *args: str) -> None:
        if self.verbose and self.verbose > 1:
            logger.info(' '.join(map(str, args)))

    # -- kernels and parameters ---------------------------------------------

    @property
    def exact_kernels(self) -> "Kernels":
        """Kernels of the exact problem: singular arcs derived when there are
        bang-bang controls; otherwise the regularized kernels (at ``rho = 0``
        they are the exact ones)."""
        if self._kx is None:
            if self.bang_bang:
                self._kx = build_kernels(derive(exact(self.problem), singular=True,
                                                outline_above=self.outline_above),
                                         cache_dir=self.cache_dir)
            else:
                self._kx = self.kr
        return self._kx

    @property
    def barrier_kernels(self) -> "Kernels":
        """Kernels of the barrier problem (:func:`barrier`), built on first use: the
        barrier route's (rule R104)."""
        if self._kb is None:
            problem = barrier(self.regularized_source, self.bang_bang)[0]
            self._kb = build_kernels(derive(problem, penalties_when_riding=False,
                                            outline_above=self.outline_above),
                                     cache_dir=self.cache_dir)
        return self._kb

    def exact_params(self) -> NDArray[np.float64]:
        if self.bang_bang:
            return self.params.copy()
        return self.regularized_params(None, np.zeros(self.nc))

    def regularized_params(
        self, eps: float | None, rho: NDArray[np.float64], off: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """The regularized problem's parameter vector at smoothing ``eps``, penalty
        weights ``rho`` and limit offsets ``off`` (default zero: the exact limits)."""
        p = list(self.params)
        if self.weight_symbol is not None:
            # On a problem without bang-bang controls ``eps`` is the secondary weight
            # (rule R24); None is its value.
            p.append(self.weight_value if self.bang_bang or eps is None else eps)
        if self.bang_bang:
            p.append(eps)
        off = np.zeros(self.nc) if off is None else off
        return np.array(p + list(rho) + list(off), dtype=float)

    def _weight_route(self) -> bool:
        """Rule R24 applies: a numeric secondary weight and no bang-bang smoothing (with
        smoothing the route walks eps, and a weight route would repeat the first)."""
        return self.weight_symbol is not None and not self.bang_bang

    def _eps_at(self, le: float) -> np.float64 | None:
        """The ``eps`` argument of :meth:`regularized_params` at route coordinate ``le``:
        the smoothing weight, the secondary weight while rule R24 has it away from its
        value, else None."""
        if self.bang_bang:
            return 10.0 ** le
        if self.weight_symbol is not None and abs(le - np.log10(self.weight_value)) > 1e-12:
            return 10.0 ** le
        return None

    def _weight_moved(
        self, sol: "ShootingSolution", le_from: float, le_to: float, tol: float = 1e-10,
    ) -> "tuple[ShootingSolution, float] | None":
        """Rule R24: the unconstrained solution ``sol`` at secondary weight ``10^le_from``
        carried to ``10^le_to`` by Newton steps along ``log w`` (halved on failure):
        ``(sol, le_to)``, or None. Off the limits the path is smooth in ``w``."""
        le, v, ds, r = le_from, np.asarray(sol.v, dtype=float), le_to - le_from, sol
        while abs(le_to - le) > 1e-12:
            if abs(ds) < 1e-3:
                return None
            nxt = le_to if abs(ds) >= abs(le_to - le) else le + ds
            shoot = self._smoothed([], self._eps_at(nxt), np.zeros(self.nc))
            try:
                attempt = shoot.solve_newton(v, tol=tol, max_iterations=12)
            except _FAILURES:
                attempt = None
            if attempt is None or not attempt.success:
                ds *= 0.5
                continue
            le, v, r = nxt, attempt.v, attempt
        return r, le_to

    def objective(self, shooting: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> float:
        """``phi(t_f, x(t_f)) + int L`` of the exact problem at ``v``."""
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

    def _end_functions(self) -> tuple[EndFn | None, EndFn | None]:
        """``(start, at_end)``: the fixed initial and final states as functions of the
        parameters, each None where an end is not fixed in every state, or both None if
        some limit depends on time. Built once per problem."""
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

    def _limits_broken_at_the_ends(self) -> list[str]:
        """Path constraints the fixed initial or final state already violates.

        No motion can satisfy them, whatever the search does; finding that
        out by searching takes minutes on a large problem. Only ends with
        every state fixed are checked, and only time-invariant limits.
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

    # -- step 2: sampling -----------------------------------------------------

    def _free_arc_params(self) -> list[int]:
        """Indices of the parameters that matter off the path constraints."""
        problem = self.problem
        exprs = [*problem.dynamics, problem.running_cost, problem.terminal_cost,
                 *problem.terminal_constraints, *problem.initial_state.values(),
                 problem.initial_time]
        for cs in problem.control_sets:
            exprs += [cs.lower, cs.upper] if isinstance(cs, Box) else []
        used = set().union(*(sp.sympify(e).free_symbols for e in exprs))
        return [i for i, s_ in enumerate(problem.params) if s_ in used]

    def _separate_blocks(self, shoot: SingleShooting) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]] | None:
        """Per controlled component, its state indices and its terminal rows, or None.

        Only for a free final time with no terminal cost, each component fixing its
        own final state: then, with the penalties off, a component with the other
        costates at zero is its own minimum-time problem inside the whole one.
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

    def _block_system(
        self, shoot: SingleShooting, states: NDArray[np.int64], rows: NDArray[np.int64],
    ) -> "BlockSystem":
        """One component's equations ``(R, J)`` in its costates, and ``t_f`` when it is free."""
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

    def _separate_seed(
        self, shoot: SingleShooting, final_time: FinalTime | None, tol: float,
    ) -> NDArray[np.float64] | None:
        """A first guess from the components solved one at a time: ``v``, or None.

        Random draws must land every component at once, and a nearly bang-bang
        control gives Newton little to work with. But given plenty of time a
        component's cost is nearly quadratic and its bounds are idle, so Newton needs no
        guess there. From that end each component follows its costates as its time
        shrinks, until ``H`` reaches zero: its own minimum time. The slowest sets
        ``t_f``, and the others take their costates from their paths at that time.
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
        start = max(float(_draw(final_time, rng)) for _ in range(8)) if callable(final_time) \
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
                except _FAILURES:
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
            lam = _newton(lambda w, jac, tf=duration, system=system: system(w, tf, False, jac), at, tol,
                          accept=SEED_ACCEPT * tol)
            if lam is None:
                self._say("separate seed: a component did not reach the common time")
                return None
            lam0[states] = lam
        try:
            r = whole._propagate(np.concatenate([whole.x0, lam0]), duration, stm=False)
        except _FAILURES:
            return None
        return whole.pack(lam0, r.z[n:n + k.N_MULTIPLIERS], duration)

    @staticmethod
    def _common_time(paths: Sequence[Sequence[tuple[float, None, float]]]) -> float:
        """The ``t_f`` where the components' Hamiltonians add up to zero.

        Each path's ``H`` is one (the cost of time) plus that component's own part, so the
        sum is one plus the parts. It is positive with time to spare, and each part
        falls to minus one at the component's own minimum time. Several components that
        need nearly the same time share the one between them, so ``t_f`` sits above
        them all, and Newton does not have to find that from a long way off.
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

    def _shrink(
        self,
        shoot: SingleShooting,
        system: "BlockSystem",
        states: NDArray[np.int64],
        start: float,
        tol: float,
        floor: float = 0.0,
    ) -> list[tuple[float, NDArray[np.float64], float]] | None:
        """``[(T, lam, H)]`` from a long time down to the component's minimum time, or to
        ``floor`` if that comes first; or None."""
        lam = _newton(lambda w, jac: system(w, start, False, jac), np.zeros(len(states)), tol)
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
            found = _newton(lambda w, jac, tf=to: system(w, tf, False, jac), guess, tol)
            if found is None and previous is not None:
                found = _newton(lambda w, jac, tf=to: system(w, tf, False, jac), lam, tol)
            if found is None:
                step *= 0.5
                continue
            try:
                ham = hamiltonian(found, to)
            except _FAILURES:
                step *= 0.5
                continue
            if ham < 0.0:
                # Between T and to: solve for the time as well.
                w = np.append(found, to)
                root = _newton(lambda v, jac: system(v[:-1], v[-1], True, jac), w, tol,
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

    def _sampler(
        self,
        shoot: SingleShooting,
        costates: Costates,
        final_time: FinalTime | None,
    ) -> Sampler:
        n = self.kr.N_STATES

        def sample(rng: "Generator") -> NDArray[np.float64]:
            lam0 = np.asarray(_draw(costates, rng), dtype=float).reshape(-1)
            if lam0.shape != (n,):
                raise ValueError(f"the costate sample must have {n} entries")
            tf = None
            if self.kr.FREE_FINAL_TIME:
                if final_time is None:
                    raise ValueError("the final time is free: give a final_time distribution")
                tf = float(_draw(final_time, rng))
            return shoot.guess_multipliers(lam0, tf=tf)

        return sample

    # -- step 4: reading the structure ----------------------------------------

    def _read(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        n_points: int = 2001,
        barrier_scale: NDArray[np.float64] | None = None,
    ) -> Reading:
        """Labels of a regularized solution: time, states, violated intervals
        per constraint, and per bang-bang control its bound labels.

        With ``barrier_scale`` (per limit, the scale of its ``g``) the solution is the
        barrier problem's, which never violates a limit (Lemma IP): a limit whose
        smallest margin is within ``BARRIER_NEAR`` of its scale is read as on its
        limit where the margin is within ``BARRIER_BAND`` times that smallest margin.
        """
        kr, p = shoot.kernels, shoot.params
        x0, lam0, _, tf = shoot.unpack(v)
        z0 = np.concatenate([x0, lam0])
        crossings = None
        if isinstance(shoot, MultiArcShooting):
            tr: ArcTrajectory | Trajectory = shoot.trajectory(v, n_points)   # stitched across its nodes
        else:
            single = kr.trajectory(shoot.t0, z0, tf, p, n_points=n_points,
                                   rtol=self.options.rtol, atol=self.options.atol)
            tr, crossings = single, (single.constraint_times, single.constraint_index)
        t, zs, us = tr.t, tr.z, tr.u
        duration = tf - shoot.t0
        out = Reading(t=t, z=zs, u=us, T=duration, t0=shoot.t0, tf=tf, z0=z0, violated=[], labels={})
        if barrier_scale is not None:
            for c in range(self.nc):
                g = tr.g[:, c]
                margin = -float(g.max())
                spans = []
                if margin < BARRIER_NEAR * barrier_scale[c]:
                    spans = self._runs(t, g >= -BARRIER_BAND * max(margin, 0.0))
                merged = []
                for a, b in spans:
                    if merged and a - merged[-1][1] < 0.02 * duration:
                        merged[-1] = (merged[-1][0], b)
                    else:
                        merged.append((a, b))
                out.violated.append(merged)
        # Violated intervals, from the located crossings and g between them.
        if crossings is None and barrier_scale is None and self.nc:
            raise ValueError("a multi-arc solution is read with barrier_scale (no crossings are located on it)")
        times, index = crossings if crossings is not None else (np.zeros(0), np.zeros(0, dtype=np.intp))
        for c in range(self.nc if barrier_scale is None else 0):
            cross = np.sort(times[index == c])
            ts = np.concatenate([[shoot.t0], cross, [tf]])
            mids = 0.5 * (ts[:-1] + ts[1:])
            gm = np.interp(mids, t, tr.g[:, c])
            spans = [(a, b) for a, b, g in zip(ts[:-1], ts[1:], gm, strict=True) if g > 0 and b > a]
            merged = []
            for a, b in spans:
                if merged and a - merged[-1][1] < 0.02 * duration:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            out.violated.append(merged)
        controls = list(kr.system.controls)
        for u in self.bang_bang:
            j = controls.index(u)
            lo_, hi_ = kr.control_bounds_batch(t, zs, p)
            lo, hi = lo_[:, j], hi_[:, j]
            tol = 1e-9 * np.maximum(hi - lo, 1e-300)
            lab = np.zeros(len(t), dtype=int)
            lab[us[:, j] >= hi - tol] = 1
            lab[us[:, j] <= lo + tol] = -1
            out.labels[u] = lab
        return out

    @staticmethod
    def _runs(t: NDArray[np.float64], mask: NDArray[np.bool_]) -> list[tuple[np.float64, np.float64]]:
        """``[(start, end)]`` of the runs where ``mask`` holds, in time."""
        edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
        out = []
        for a, b in zip(edges[0::2], edges[1::2], strict=True):
            ta = t[a] if a == 0 else 0.5 * (t[a - 1] + t[a])
            tb = t[b - 1] if b == len(t) else 0.5 * (t[b - 1] + t[b])
            out.append((ta, tb))
        return out

    def _candidates(self, read: Reading, max_candidates: int = 24) -> tuple[list[Candidate], bool]:
        """Candidate structures from a reading: ``(items, held)`` per candidate.

        ``items`` are ``(kind, index, a, b)`` in time order with kind
        ``boundary``, ``touch``, ``singular``; ``held`` gives, per control
        with a singular arc, the bound labels of its free arcs. The second
        return value is whether any candidate could be built (``False``
        while a limit without exact arcs is violated).
        """
        kx = self.exact_kernels
        t, duration = read.t, read.T
        options = []                       # per violated interval: kinds to try
        for c, spans in enumerate(read.violated):
            for a, b in spans:
                if not kx.EXACT_ARCS[c]:
                    return [], False
                kinds = ["boundary"]
                if kx.CONSTRAINT_ORDERS[c] == 2:
                    kinds = ["touch", "boundary"] if b - a < 0.05 * duration else ["boundary", "touch"]
                elif kx.CONSTRAINT_ORDERS[c] >= 3:
                    kinds = ["touch"]          # no arcs at order 3 or more
                options.append([(k, c, a, b) for k in kinds])
        limited = [(a, b) for spans in read.violated for a, b in spans]

        def on_limit(a: float, b: float) -> float:
            return sum(max(0.0, min(b, y) - max(a, x)) for x, y in limited)

        names = [sw.control for sw in kx.system.switching_functions]
        singular_choices = []              # per control: list of run subsets
        ramps = {}                         # per control: pieces that count against readiness
        near = 0.02 * duration
        for u, lab in read.labels.items():
            # Stretches strictly between the bounds, cut where a limit is
            # violated (the control there is the one riding the limit).
            pieces = []
            for a, b in self._runs(t, lab == 0):
                cuts = [(a, b)]
                for x, y in limited:
                    cuts = [(p, q) for (p0, q0) in cuts
                            for p, q in ((p0, min(q0, x)), (max(p0, y), q0)) if q > p]
                pieces += cuts
            # A piece that runs onto a limit is the smoothed approach to it;
            # one that leaves a limit may be a joined singular arc.
            onto = [any(abs(b - x) < near for x, _ in limited) for a, b in pieces]
            ramps[u] = [r for r, o in zip(pieces, onto, strict=True)
                        if not o and not any(abs(r[0] - y) < near for _, y in limited)]
            sw = names.index(u)
            if not kx.SINGULAR_ARCS[sw]:
                singular_choices.append([(u, ())])
                continue
            long = sorted([r for r, o in zip(pieces, onto, strict=True) if not o and r[1] - r[0] >= 0.02 * duration],
                          key=lambda r: r[0] - r[1])[:3]
            subsets = [()]
            for k in range(1, len(long) + 1):
                subsets += [tuple(sorted(c)) for c in itertools.combinations(long, k)]
            singular_choices.append([(u, s) for s in subsets[::-1]])   # most singular first

        out = []
        for limits in itertools.product(*options) if options else [()]:
            for sing in itertools.product(*singular_choices) if singular_choices else [()]:
                # Ready: the ramps not read as singular are short.
                rest = sum(b - a for u, subset in sing for a, b in ramps[u]
                           if (a, b) not in subset)
                if rest > (READY_EARLY if self.early_candidates else READY_RAMPS) * duration:
                    continue
                if rest > READY_RAMPS * duration and getattr(self, "diagnostics", None) is not None:
                    self.diagnostics.fired("R91")      # ready only by its threshold
                items = sorted(list(limits) + [("singular", u, a, b) for u, subset in sing
                                               for a, b in subset], key=lambda it: it[2])
                out.append(items)
                if len(out) >= max_candidates:
                    return out, True
        return out, True

    def _structure(
        self, items: Sequence[tuple[str, int | sp.Symbol, float, float]], read: Reading,
    ) -> tuple[list[tuple[float, Event]], list[tuple[int | None, int | None]]] | None:
        """``(arcs, values)`` for MultiArcShooting from candidate items, or None.

        Adds the joins, the bounds held next to singular arcs and the
        switches of controls with singular arcs on free arcs.
        """
        t, duration = read.t, read.T
        special = [(a, b) for kind, _, a, b in items]
        for (_a1, b1), (a2, _b2) in pairwise(special):
            if a2 < b1 - 0.02 * duration:
                return None                # two special arcs at once
        frozen = {_control_of(it[1]) for it in items if it[0] == "singular"}
        # Per frozen control: (time, label) of its free-arc samples.
        free = np.ones(len(t), dtype=bool)
        for a, b in special:
            free &= ~((t >= a) & (t <= b))
        events = []                        # (time, entry)
        for i, (kind, c, a, b) in enumerate(items):
            if kind != "singular":
                events.append((a, (kind, c, a, b, False)))
                continue
            prev = items[i - 1] if i else None
            joined = prev is not None and prev[0] == "boundary" and a - prev[3] < 0.02 * duration
            nxt = items[i + 1] if i + 1 < len(items) else None
            if nxt is not None and nxt[2] - b < 0.02 * duration:
                return None                # singular -> boundary joins are not supported
            events.append((a, ("singular", c, a, b, joined)))
        # Labels on free arcs for frozen controls: segments and switches.
        held = {}
        for u in frozen:
            lab = read.labels[u]
            segs = []                      # (start, end, label) of free labeled stretches
            for value in (1, -1):
                for a, b in self._runs(t, free & (lab == value)):
                    segs.append((a, b, value))
            segs.sort()
            held[u] = segs
        timeline = sorted(events, key=lambda e: e[0])
        # Switch events for frozen controls: label flips between consecutive
        # free segments with no singular arc of that control in between.
        for u in frozen:
            segs = held[u]
            sing = [(e[1][2], e[1][3]) for e in timeline if e[1][0] == "singular" and e[1][1] == u]
            for (_a1, b1, l1), (a2, _b2, l2) in pairwise(segs):
                if l1 != l2 and not any(b1 - 1e-12 <= x <= a2 + 1e-12 or b1 <= y <= a2
                                        for x, y in sing):
                    ts = 0.5 * (b1 + a2)
                    inside = [(x, y) for kind, c, x, y in items if kind != "singular"
                              and x <= ts <= y]
                    if inside:
                        ts = inside[0][1] + 1e-3 * duration
                    timeline.append((ts, ("switch", u, ts, ts, False)))
        timeline.sort(key=lambda e: e[0])

        def label_near(u: sp.Symbol, time: float, before: bool) -> int | None:
            segs = held[u]
            if before:
                cand = [s for s in segs if s[1] <= time + 1e-12]
                return cand[-1][2] if cand else None
            cand = [s for s in segs if s[0] >= time - 1e-12]
            return cand[0][2] if cand else None

        sides = []
        for _, ev in timeline:
            if ev[0] == "singular":
                _, u, a, b, joined = ev
                start = a
                if joined:
                    start = [x for kind, c, x, y in items if kind == "boundary" and y <= a + 0.02 * duration][-1]
                before = label_near(u, start, True)
                after = label_near(u, b, False)
                sides.append((before, after))
        return timeline, sides

    def _assemble(
        self,
        timeline: Sequence[tuple[float, Event]],
        sides_choice: Sequence[tuple[str, str]],
        read: Reading,
        base: NDArray[np.float64],
        jitter_rng: "Generator | None" = None,
    ) -> tuple[list[ArcEntry], list[Guess]] | None:
        """Arc entries and their values; ``jitter_rng`` perturbs the times."""
        duration, t0, tf = read.T, read.t0, read.tf
        times = []
        for _, ev in timeline:
            if ev[0] in ("boundary", "touch"):
                times += [ev[2], ev[3]] if ev[0] == "boundary" else [0.5 * (ev[2] + ev[3])]
            elif ev[0] == "singular":
                times += [ev[3]] if ev[4] else [ev[2], ev[3]]
            else:
                times.append(ev[2])
        times = np.array(times, dtype=float)
        lo, hi = t0 + 0.01 * duration, tf - 0.01 * duration
        times = np.clip(times, lo, hi)
        if jitter_rng is not None and len(times):
            grid = np.concatenate([[t0], times, [tf]])
            gaps = np.minimum(np.diff(grid)[:-1], np.diff(grid)[1:])
            times = times + jitter_rng.uniform(-0.5, 0.5, len(times)) * np.maximum(gaps, 0.02 * duration)
            times = np.clip(times, lo, hi)
        if np.any(np.diff(times) <= 0):
            return None
        arcs, values, k = [], [], 0
        si = 0
        for _, ev in timeline:
            kind = ev[0]
            if kind == "boundary":
                a, b = times[k], times[k + 1]
                k += 2
                arcs.append(("boundary", ev[1]))
                values.append([a, b, None])
            elif kind == "touch":
                arcs.append(("touch", ev[1]))
                values.append([times[k], None])
                k += 1
            elif kind == "singular":
                before, after = sides_choice[si]
                si += 1
                name = _control_of(ev[1]).name
                if ev[4]:
                    arcs.append(("singular", name, before, after, "joined"))
                    values.append(times[k])
                    k += 1
                else:
                    arcs.append(("singular", name, before, after))
                    values.append((times[k], times[k + 1]))
                    k += 2
            else:
                arcs.append(("switch", _control_of(ev[1]).name))
                values.append(times[k])
                k += 1
        return arcs, values

    def _fit_jumps(
        self, shoot: MultiArcShooting, values: Sequence[Guess], read: Reading,
    ) -> list[ArcValues | float]:
        """Fill in boundary ``pi`` and touch ``nu`` from the regularized costates."""
        kx, p, n = shoot.kernels, shoot.params, shoot.kernels.N_STATES
        t, zs = read.t, read.z

        def z_at(ti: float) -> NDArray[np.float64]:
            return np.array([np.interp(ti, t, zs[:, i]) for i in range(zs.shape[1])])

        out: list[ArcValues | float] = []
        for (kind, c, _), val in zip(shoot.arcs, values, strict=True):
            if kind == "boundary":
                assert isinstance(val, list), "a boundary arc's guess is [t_in, t_out, None]"
                a, b, _ = val
                assert a is not None and b is not None, "a boundary arc's guess has its times"
                q = kx.CONSTRAINT_ORDERS[c]
                pi = np.zeros(q)
                try:
                    za = z_at(a)
                    back = kx.propagate_boundary(c, b, z_at(b), a, p, rtol=self.options.rtol, atol=self.options.atol).z
                    _, n_x, _, _ = kx.tangency_gradient(c, a, za, p)
                    pi = np.linalg.lstsq(n_x.T, za[n:] - back[n:], rcond=None)[0]
                except _FAILURES:
                    pass
                out.append((a, b, pi))
            elif kind == "touch":
                assert isinstance(val, list), "a touch's guess is [t_c, None]"
                tc = val[0]
                assert tc is not None, "a touch's guess has its time"
                nu = 0.0
                try:
                    _, n_x, _, _ = kx.tangency_gradient(c, tc, z_at(tc), p)
                    w = 0.02 * read.T
                    jump = z_at(tc - w)[n:] - z_at(tc + w)[n:]
                    nu = float(np.linalg.lstsq(n_x[:1].T, jump, rcond=None)[0][0])
                except _FAILURES:
                    pass
                out.append((tc, nu))
            else:
                assert not isinstance(val, list), "only a boundary arc or touch has its jump fitted"
                out.append(val)
        return out

    def _accept(self, shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution", tol: float) -> bool:
        """Whether an exact solution passes the checks it can make. A converged one
        that does not is counted in ``diagnostics.rejected`` by the check it failed."""
        reason = self._verdict(shoot, sol)
        if reason is not None and sol.success and np.isfinite(sol.residual_norm):
            self.diagnostics.reject(reason)
            self._last_rejected = (shoot, sol, reason)
        return reason is None

    def _verdict(self, shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution") -> str | None:
        """None if an exact solution passes every check, else the check it fails."""
        if not sol.success or not np.isfinite(sol.residual_norm):
            return "not converged"
        if getattr(shoot.kernels, "N_SWITCHING", 0):
            # The solve's propagations carry the STM, whose error control takes shorter
            # steps; the residual alone is what the answer is replayed with. A switch
            # pair one of them steps over gives two different extremals (Observation O14).
            try:
                again = float(np.linalg.norm(shoot.residual(sol.v)))
            except _FAILURES:
                again = np.inf
            if not again <= max(REPLAY_TOLERANCE, 100 * sol.residual_norm):
                return "replay disagrees"
        if sol.max_violation > 1e-7:
            return "limit violated off its arcs"
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return None
        if not shoot.in_order(sol.v, self._coincide()):
            return "junctions out of order"
        try:
            d = shoot.diagnostics(sol.v)
        except _FAILURES:
            return "diagnostics failed"
        small = 1e-7
        if any(nu < -small for nu in d.touch_nu):
            return "touch jump negative"
        if any(lo < -small * max(1.0, abs(hi)) for lo, hi in d.boundary_mu):
            return "mu negative (Lemma H)"
        # Order 1: mu = int_t^{t_out} eta with eta >= 0, so mu must not rise along an arc
        # (docs/notes/structure_certificates.md, Lemma H).
        # Order 2 (R36): mu is convex and ends at 0 with slope <= 0 (Lemma H2): the same.
        rising = (1, 2) if getattr(self, "order2_rise", False) else (1,)
        order1 = [q in rising for kind, _, q in shoot.arcs if kind == "boundary"]
        if any(o and rise > 1e-6 * max(1.0, abs(hi))
               for o, rise, (_, hi) in zip(order1, d.boundary_mu_rise, d.boundary_mu, strict=True)):
            return "mu rises (Lemma H)"
        if any(lo < -small * max(1.0, abs(hi)) for lo, hi in d.singular_legendre):
            return "Legendre condition"
        if any(w > 1e-6 for w in d.held_sign_violation.values()):
            return "held control sign"
        return None

    def _attempt(
        self, read: Reading, base: NDArray[np.float64], n_jitter: int, rng: "Generator", tol: float,
    ) -> tuple[list[Solved], int, bool]:
        """Exact solves of every candidate from one reading: ``[(J, shoot, sol)]``."""
        kx, px = self.exact_kernels, self.exact_params()
        candidates, possible = self._candidates(read)
        tried, accepted = 0, []
        seen = set()
        for items in candidates:
            built = self._structure(items, read)
            if built is None:
                continue
            timeline, sides = built
            if any(before is None and after is None for before, after in sides):
                continue                   # the control never reaches a bound: not ready
            side_options = []
            for before, after in sides:
                b_opts = ["upper", "lower"] if before is None else [
                    "upper" if before > 0 else "lower"]
                a_opts = ["lower", "upper"] if after is None else [
                    "upper" if after > 0 else "lower"]
                side_options.append([(b, a) for b in b_opts for a in a_opts])
            for sides_choice in itertools.product(*side_options) if side_options else [()]:
                for j in range(n_jitter + 1):
                    made = self._assemble(timeline, sides_choice, read, base,
                                          None if j == 0 else rng)
                    if made is None:
                        continue
                    arcs, values = made
                    try:
                        if arcs:
                            shoot = self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev,
                                                     rtol=self.options.rtol, atol=self.options.atol)
                            vals = self._fit_jumps(shoot, values, read)
                            guess = shoot.pack_arcs(base, vals)
                            method = "lm" if kx.N_SWITCHING else "hybr"
                        else:
                            key = ("free",)
                            if key in seen:
                                continue
                            seen.add(key)
                            shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
                            guess = np.asarray(base, dtype=float)
                            method = "hybr"
                        sol = shoot.solve(guess, method=method, tol=_scaled(tol, guess),
                                          budget=_budget(method, self.attempt_evaluations))
                    except _FAILURES:
                        continue
                    tried += 1
                    if self._accept(shoot, sol, _scaled(tol, guess)):
                        try:
                            cost = self.objective(shoot, sol.v)
                        except _FAILURES:
                            continue
                        accepted.append((cost, shoot, sol))
                        break              # this structure is solved; next candidate
        return accepted, tried, possible

    # -- the active-set route ---------------------------------------------------

    def _multi_arc(
        self, kernels: "Kernels", params: ArrayLike, arcs: Sequence[ArcEntry],
        **options: Unpack[MultiArcOptions],
    ) -> MultiArcShooting:
        """A :class:`MultiArcShooting`, with :attr:`riding_nfev` on its boundary arcs when
        they are solved at run time."""
        shoot = MultiArcShooting(kernels, params, arcs, **options)
        if getattr(self, "held_interior", 0):
            shoot.held_interior = int(self.held_interior)     # rule R78 (Lemma HE)
        if ((getattr(self, "handover_ties", False) or getattr(self, "cycle_ties", False)
             or getattr(self, "degenerate_points", False)) and self._ties):
            shoot.tied = self._tied_events(shoot)
        system = getattr(kernels, "system", None)
        if getattr(system, "riding", None) is not None and self.riding_nfev:
            shoot.boundary_max_nfev = int(self.riding_nfev)
            if self.riding_stm_nfev:
                shoot.boundary_stm_max_nfev = int(self.riding_stm_nfev)
        return shoot

    def _smoothed(
        self, arcs: Sequence[ArcEntry], eps: float | None, off: NDArray[np.float64],
    ) -> MultiArcShooting | SingleShooting:
        """Shooting on the regularized kernels with exact arcs ``arcs`` and penalties off."""
        p = self.regularized_params(eps, np.zeros(self.nc), off)
        opts = self.path_options
        if self.path_rtol:
            # Rule R74 (Lemma TB): the route's solves stop at a residual of 1e-6 and its
            # monitors judge at 1e-6 of a scale, so integrating to path_rtol (1e-10) keeps
            # two orders below both; the exact solve keeps its own tolerance.
            opts = Tolerances(rtol=float(self.path_rtol), atol=float(self.path_rtol))
        shoot = (self._multi_arc(self.kr, p, arcs, max_nfev=self.attempt_nfev, open_end=True,
                                  order1_touches=True if self.collapsed_touches else None,
                                  rtol=opts.rtol, atol=opts.atol)
                 if arcs else SingleShooting(self.kr, p, rtol=opts.rtol, atol=opts.atol))
        shoot.jacobian_rtol = PATH_JACOBIAN_RTOL
        shoot.tangent_rtol = getattr(self, "tangent_rtol", None)
        shoot.fast_residuals = True
        shoot.tangent_junctions = self.kr.system.riding is not None
        shoot.natural_monotonicity = getattr(self, "natural_monotonicity", False)
        shoot.theta_abort = 12.0 if getattr(self, "hopeless_newton", False) else None
        return shoot

    def _costate_mask(self, shoot: MultiArcShooting | SingleShooting) -> NDArray[np.float64]:
        """Lemma WS: 1 on the unknowns of ``shoot`` that scale with the secondary weight
        (the costates, the boundary multipliers ``nu``, the entries' jumps ``pi``, the
        touches' multipliers, the nodes' costates), 0 on the states and the times."""
        k = shoot.kernels
        n, m = k.N_STATES, shoot.n_free
        mask = np.zeros(shoot.n_unknowns)
        mask[m:m + n + k.N_MULTIPLIERS] = 1.0
        if isinstance(shoot, MultiArcShooting):
            for i, ((kind, _, q), sl) in enumerate(zip(shoot.arcs, shoot._arc_slices, strict=True)):
                if kind == "boundary" and i not in shoot._started:
                    mask[sl.stop - q:sl.stop] = 1.0
                elif kind == "touch":
                    mask[sl.start + 1] = 1.0
            for j in range(shoot.n_nodes):
                a = shoot.n_arcs_end + 2 * n * j
                mask[a + n:a + 2 * n] = 1.0
        return mask

    def _moved(self, shoot: ShootingT, dle: float, doff: NDArray[np.float64]) -> ShootingT:
        """A copy of ``shoot`` with its weight moved by ``dle`` decades and its offsets by
        ``doff`` (its parameters only: the evaluation at a ``v`` is otherwise the same)."""
        import copy
        p = np.array(shoot.params, dtype=float)
        if dle:
            p[len(self.params)] *= 10.0 ** dle
        p[len(p) - self.nc:] += doff
        out = copy.copy(shoot)
        out.params = p
        return out

    def _offset_rows(
        self,
        shoot: MultiArcShooting,
        v: NDArray[np.float64],
        zf: NDArray[np.float64],
        doff: NDArray[np.float64],
        n_rows: int,
    ) -> NDArray[np.float64]:
        """``dR/d off . doff`` of the multi-arc residual at ``v`` (Lemma OF), from the
        evaluation that set ``shoot.limit_rows`` and ended at ``zf``; no integration.

        The regularized limit is ``g_c - off_c``, its penalty weight is zero in the exact
        problem, and a riding arc follows ``g_c^(q) = 0``, so neither the flow nor the
        multipliers move with the offsets: only the rows holding ``g_c - off_c`` itself
        (an entry's or a touch's first tangency row), with coefficient -1, and the
        boundary kernel's rows, through its ``dR/dp``."""
        x0, lam0, nu, tf = shoot.unpack(np.asarray(v, dtype=float))
        p = np.asarray(shoot.params, dtype=float)
        r_p = shoot.kernels.residual_jacobian(np.concatenate([x0, lam0]), zf, nu, tf,
                                              p).p[shoot._rows]
        out = np.zeros(n_rows)
        out[:len(r_p)] = r_p[:, len(p) - self.nc:] @ doff
        for r, c in shoot.limit_rows:
            out[r] -= doff[c]
        return out

    def _route_dq(
        self, shoot: MultiArcShooting | SingleShooting, dle: float, doff: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``dq/ds``: the rate of ``shoot``'s parameter vector (:meth:`regularized_params`)
        along a route moving ``log10`` of the moving weight by ``dle`` (the smoothing
        weight of a bang-bang problem, else the secondary weight) and the offsets by
        ``doff`` per unit ``s``."""
        q = np.asarray(shoot.params, dtype=float)
        dq = np.zeros(len(q))
        if dle:
            i = len(self.params) + (1 if self.bang_bang and self.weight_symbol is not None
                                    else 0)
            dq[i] = np.log(10.0) * q[i] * dle
        dq[len(q) - self.nc:] = doff
        return dq

    def _route_rows_p(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float, doff: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``dR/ds = dR/dp dq/ds``, exact (``parameter_jacobian``), or ``ValueError``."""
        try:
            _, _, r_p = shoot.parameter_jacobian(v)
        except _FAILURES as exc:
            raise ValueError(f"no parameter Jacobian: {exc}") from exc
        return r_p @ self._route_dq(shoot, dle, doff)

    def _route_rows(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        dle: float,
        doff: NDArray[np.float64],
        res: NDArray[np.float64],
        jac: NDArray[np.float64],
        zf: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``dR/ds`` of ``shoot``'s residual at ``v`` along a route that moves ``log10 w``
        by ``dle`` and the offsets by ``doff`` per unit ``s``, exact, from the evaluation
        that gave ``R``, ``J`` and the final state ``zf``: no integration.

        The weight's part is Lemma WS (3), ``w dR/dw = -(J P v + c)``. It is exact at a
        solution; off one (Newton's iterates) its error is ``W' R``, of the order of the
        residual, which keeps Newton's rate. The offsets' part is Lemma OF. Where Lemma WS
        does not apply (the smoothing weight of a bang-bang problem, a secondary cost of the
        states) it is the exact ``dR/dp dq/ds`` (Lemmas PS and RP: one more evaluation, with
        the parameters' sensitivities); ``ValueError`` where that is not had either."""
        k = shoot.kernels
        v = np.asarray(v, dtype=float)
        doff = np.asarray(doff, dtype=float)
        n = k.N_STATES
        if dle and not getattr(self, "weight_scales", False):
            return self._route_rows_p(shoot, v, dle, doff)
        out = np.zeros(len(res))
        if dle:
            x0, lam0, nu, tf = shoot.unpack(v)
            p = np.array(shoot.params, dtype=float)
            iw = len(self.params)

            def bound(a: float) -> NDArray[np.float64]:
                pa = p.copy()
                pa[iw] *= a
                za = np.array(zf, dtype=float)
                za[n:] *= a
                return np.asarray(k.residual(np.concatenate([x0, a * lam0]), za,
                                             a * np.asarray(nu), tf, pa),
                                  dtype=float)[shoot._rows]
            c = np.zeros(len(res))
            cb = 2.0 * bound(1.0) - bound(2.0)
            c[:len(cb)] = cb
            mask = self._costate_mask(shoot)
            # dR/ds of the weight, per decade: -ln 10 (J P v + c).
            out -= np.log(10.0) * dle * (jac @ (mask * v) + c)
        if np.any(doff != 0.0) and isinstance(shoot, MultiArcShooting):
            # Lemma OF: the offsets enter only the rows holding a limit's value,
            # g_c - off_c, and the boundary kernel's own rows.
            out += self._offset_rows(shoot, v, zf, doff, len(res))
        return out

    def _exact_tangent(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float, doff: NDArray[np.float64],
    ) -> NDArray[np.float64] | None:
        """Rule R95: ``dv/ds`` at the solution ``v`` of ``shoot`` along a leg that moves
        ``log10 w`` by ``dle`` and the offsets by ``doff``; None where it cannot.

        ``dv/ds = -J^{-1} dR/ds`` (the implicit function theorem) with the exact ``J``.
        The weight's part is exact by Lemma WS: every row of the residual is of degree 0
        or 1 in the costates, the multipliers and ``w`` jointly, but for a constant
        ``c`` (H(t_f)'s 1 of the minimum time), so at a solution ``w dR/dw = -(J P v + c)``
        and ``dv/d log10 w = ln 10 (P v + J^{-1} c)``; ``c = 2 R_b(1) - R_b(2)`` of the
        boundary kernel at the costates scaled by 1 and 2 (the flow of the states is the
        same: no integration). The offsets' part is exact by Lemma OF
        (:meth:`_offset_rows`): they move only the rows holding a limit's value, with
        coefficient -1, and the boundary kernel's rows; no integration either.

        Where Lemma WS does not apply (a bang-bang problem's smoothing weight, a secondary
        cost of the states), ``dR/ds = dR/dp dq/ds`` from one evaluation with the
        parameters' sensitivities (``parameter_jacobian``, Lemmas PS and RP)."""
        v = np.asarray(v, dtype=float)
        doff = np.asarray(doff, dtype=float)
        if dle and not getattr(self, "weight_scales", False):
            try:
                _, jac, r_p = shoot.parameter_jacobian(v)
                rhs = -(r_p @ self._route_dq(shoot, dle, doff))
                try:
                    t = np.linalg.solve(jac, rhs)
                except np.linalg.LinAlgError:
                    t = np.linalg.lstsq(jac, rhs, rcond=None)[0]
            except _FAILURES:
                return None
            return t if np.all(np.isfinite(t)) else None
        try:
            if isinstance(shoot, MultiArcShooting):
                res, jac, segs = shoot._evaluate(v, jac=True)
                zf = np.asarray(segs[-1][-1].z, dtype=float)
                # Kept for the margins' rates at this solution (R64, Lemma MR).
                self._jac_eval = (shoot.memo_key(v), segs, list(shoot.segment_starts))
            else:
                res, jac = shoot.residual_jacobian(v)
                x0, lam0, _, tf = shoot.unpack(v)
                zf = np.asarray(shoot._propagate(np.concatenate([x0, lam0]), tf, stm=False).z)
            rhs = -self._route_rows(shoot, v, dle, doff, res, jac, zf)
            try:
                t = np.linalg.solve(jac, rhs)
            except np.linalg.LinAlgError:
                t = np.linalg.lstsq(jac, rhs, rcond=None)[0]
        except _FAILURES:
            return None
        return t if np.all(np.isfinite(t)) else None

    def _free_samples(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int = 801,
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
        """``[(t, g, active)]`` sampled on every segment of ``shoot`` at ``v``:
        free arcs (``active`` empty) and boundary arcs (the limits ridden)."""

        k = shoot.kernels
        if not isinstance(shoot, MultiArcShooting):
            x0, lam0, _, tf = shoot.unpack(v)
            z0 = np.concatenate([x0, lam0])
            chains = shoot._closed_chains()
            if chains is not None:
                # R23 (Lemma T): the free arc's closed form at the samples.
                t = np.linspace(shoot.t0, tf, n_points)
                z, _ = chains.sample(shoot.t0, z0, t, shoot.params)
                return [(t, k.constraint_batch(t, z, shoot.params), ())]
            tr = k.trajectory(shoot.t0, z0, tf, shoot.params,
                              n_points=n_points, constraint_events=False, rtol=self.options.rtol,
                              atol=self.options.atol)
            return [(tr.t, tr.g, ())]
        if getattr(self, "one_sampling", False):
            # The trajectory that R25's densities sample (memoized), split where the arc
            # changes: one integration of the solution serves both checks.
            return self._samples_of(shoot.trajectory(v, n_points))
        key = shoot.memo_key(v, n_points, (self.options.rtol, self.options.atol))
        return list(shoot.memoized("free_samples", key,
                                   lambda: self._sample_segments(shoot, v, n_points)))

    @staticmethod
    def _samples_of(
        tr: ArcTrajectory,
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
        """``_free_samples`` from a trajectory: its runs of one arc, each with the limits
        it rides (none on a free arc)."""
        a_mat, act = tr.arc, tr.active
        cuts = [0] + [i for i in range(1, len(a_mat)) if a_mat[i] != a_mat[i - 1]] + [len(a_mat)]
        out = []
        for a, b in pairwise(cuts):
            active = tuple(int(c) for c in np.flatnonzero(act[a])) if a_mat[a] >= 0 else ()
            out.append((tr.t[a:b], tr.g[a:b], active))
        return out

    def _sample_segments(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], n_points: int,
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
        """``_free_samples`` for a multi-arc structure, without reuse."""
        _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False)
        span = segs[-1][3] - shoot.t0
        out = []
        for kind, aid, ta, tb, za, flags, _ in segs:
            sample = self._segment_sample(shoot, kind, aid, ta, tb, za, flags,
                                          max(int(n_points * (tb - ta) / span), 3))
            if sample is not None:
                out.append(sample)
        return out

    def _birth_fraction(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        overshoot: Mapping[int, float] | None,
        scale: NDArray[np.float64],
        target: float = 2e-4,
        exact: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
        span: float | None = None,
    ) -> float | None:
        """Rule R16: the fraction of an overshooting step at which the first limit's
        peak excess reaches ``target`` (relative to ``scale``), by a secant between the
        consistent solution ``v`` and the overshooting one, or None.

        Before a birth the structure is fixed, and the peak excess is a C^1 function of
        the route parameter with derivative the explicit one at the peak (Lemma N), so
        the secant puts the step within O(ds^2) of the birth. Only the step length
        changes; the step is solved and judged as any other.

        With ``exact`` (:meth:`_margin_rates` at ``v``, R95) and the step's ``span`` in the
        route parameter, the margin's exact rate at the start joins the two values: the
        quadratic through the start's value and slope and the end's value, within O(ds^3)."""
        if not overshoot:
            return None
        try:
            samples = self._free_samples(shoot, v)
        except _FAILURES:
            return None
        best = None
        for c, p1 in overshoot.items():
            vals = [g[:, c] for t, g, active in samples if c not in active]
            if not vals:
                continue
            p0 = float(max(np.max(x) for x in vals)) / scale[c]
            if not p1 > target > p0:
                continue
            theta = (target - p0) / (p1 - p0)
            if exact is not None and span and np.isfinite(exact[1][c]):
                # q(theta) = p0 + b theta + a theta^2 with q'(0) = b, q(1) = p1.
                b = float(exact[1][c]) * span / scale[c]
                a = p1 - p0 - b
                roots = np.roots([a, b, p0 - target]) if abs(a) > 1e-14 else (
                    [(target - p0) / b] if b else [])
                inside = [float(r.real) for r in np.atleast_1d(roots)
                          if abs(complex(r).imag) < 1e-12 and 0.0 < r.real < 1.0]
                if inside:
                    theta = min(inside)
            best = theta if best is None else min(best, theta)
        return None if best is None else float(np.clip(best, 0.05, 0.9))

    def _densities(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int=801,
    ) -> list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]]:
        """Per order-1 boundary arc, its measure's density along it:
        ``[(c, t, eta, rise, mu_max)]``, with ``eta = -dmu/dt`` at the samples ``t`` on
        the arc, exact from the multiplier's generated gradient on the riding flow
        (Lemma H: ``mu(t) = int_t^{t_out} eta``),
        and ``rise`` the largest rise of ``mu`` along it (0 when ``eta >= 0``)."""
        if not isinstance(shoot, MultiArcShooting):
            return []
        k, p = shoot.kernels, shoot.params
        arcs, values = self._arcs_of(shoot, v)
        tr = shoot.trajectory(v, n_points)
        out = []
        for (kind, c), val in zip(arcs, values, strict=True):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] != 1:
                continue
            on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
            if len(on) < 3:
                continue
            mu, eta = np.empty(len(on)), np.empty(len(on))
            arc_ids = tr.arc[on]
            for aid in np.unique(arc_ids):
                sel = arc_ids == aid
                rows = on[sel]
                m = k.boundary_multiplier_batch(int(aid), tr.t[rows], tr.z[rows], p)
                col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(int(aid))).index(c)
                mu[sel] = m[:, col]
                # eta = -dmu/dt along the riding flow, exactly: the multiplier's own
                # gradient (generated with it) on the arc's dynamics.
                eta[sel] = -k.boundary_multiplier_rate_batch(int(aid), tr.t[rows], tr.z[rows],
                                                             p)[:, col]
            t = tr.t[on]
            dt = np.diff(t)
            keep = dt > 0
            # The rise of the continuous part of mu: a jump between two samples at one
            # time (another limit's junction) is not the density's doing.
            cont = np.concatenate([[0.0], np.cumsum(np.diff(mu)[keep])])
            rise = float(np.max(cont - np.minimum.accumulate(cont)))
            first = np.concatenate([[True], keep])       # one sample per time
            out.append((c, t[first], eta[first], rise, float(np.abs(mu).max())))
        return out

    def _split_fraction(
        self, shoot0: MultiArcShooting | SingleShooting, v0: NDArray[np.float64],
        shoot1: MultiArcShooting | SingleShooting, v1: NDArray[np.float64], too_far: float = 1e-3, target: float = 0.1,
    ) -> float | None:
        """Rule R25: the fraction of a step at which an order-1 arc's density first
        reaches zero inside the arc, or None.

        The step ends at ``(shoot1, v1)``, where the density ``eta`` of some arc is
        negative enough that ``mu`` rises by more than ``too_far`` (relative to
        ``max(1, |mu|)``, the scale of ``_verdict``'s check) along the arc; it started
        at ``(shoot0, v0)``, where an arc of the same limit covered that time with
        ``eta > 0`` there. So the event (V4's E3, a split) is inside the step.

        At a fixed time ``t*`` the density is a C^1 function of the route parameter
        while the structure is fixed (V2), so the secant on ``eta(t*)`` between the
        two ends places the step where ``eta(t*) = target * eta_1(t*)``: just past
        the zero, to O(ds^2), with a small rise for Rule R5 to split. Only the
        step length changes; the step is solved and judged as any other."""
        try:
            new = self._densities(shoot1, v1)
        except _FAILURES:
            return None
        worst = None
        for c, t, eta, rise, mu_max in new:
            if len(eta) == 0 or rise <= too_far * max(1.0, mu_max):
                continue
            j = int(np.argmin(eta))
            if worst is None or rise > worst[0]:
                worst = (rise, c, float(t[j]), float(eta[j]))
        if worst is None:
            return None
        _, c, t_star, eta1 = worst
        if not eta1 < 0.0:
            return None
        try:
            old = self._densities(shoot0, v0)
        except _FAILURES:
            return None
        for c0, t, eta, _, _ in old:
            if c0 != c or len(t) < 2 or not (t[0] <= t_star <= t[-1]):
                continue
            eta0 = float(np.interp(t_star, t, eta))
            if not eta0 > 0.0:
                return None                # the step starts past the event: R5 splits
            memo = getattr(self, "_split_memo", None)
            self._split_memo = (c, t_star, eta1)
            if (getattr(self, "density_jumps", False) and memo is not None and memo[0] == c
                    and abs(memo[1] - t_star) < 1e-3 * (shoot1.unpack(v1)[3] - shoot1.t0)
                    and eta1 < 0.5 * memo[2]):
                # Rule R54: the last location put the step where eta(t*) is a tenth of its
                # end value, if eta(t*) is continuous in s. It is not smaller by half: eta
                # jumps at t* where a held-set change sweeps through it (Lemma P), at the
                # base. No shorter step reaches the zero; R5 splits from here.
                self.diagnostics.fired("R54")
                self._split_memo = None
                self._detail(f"    {self.kr.CONSTRAINT_NAMES[c]}: density at t = {t_star:.5f} "
                             f"jumps at the base ({memo[2]:.2e}, then {eta1:.2e}): no location")
                return None
            theta = (eta0 - target * eta1) / (eta0 - eta1)
            self._detail(f"    {self.kr.CONSTRAINT_NAMES[c]}: density at t = {t_star:.5f} "
                         f"falls from {eta0:.2e} to {eta1:.2e} over the step")
            return float(np.clip(theta, 0.05, 0.9))
        return None

    def _margins(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], arcs: Sequence[tuple[str, int]]=(),
    ) -> NDArray[np.float64]:
        """Per limit, its largest ``g`` off its arcs (``-inf`` where it has no such
        samples, or is in the structure ``arcs``): the margin to a birth (R64)."""
        out = np.full(self.nc, -np.inf)
        own = {c for _, c in arcs}
        for _t, g, active in self._free_samples(shoot, v):
            for c in range(self.nc):
                if c in active or c in own or not len(g):
                    continue
                out[c] = max(out[c], float(g[:, c].max()))
        return out

    def _margin_rates(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        arcs: Sequence[tuple[str, int]],
        tangent: NDArray[np.float64],
        dle: float,
        doff: NDArray[np.float64],
        n_points: int = 801,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Per limit, its margin (its largest ``g`` off its arcs, as :meth:`_margins`) and
        the margin's exact rate along the route, ``(m, rate)``; ``rate`` is NaN where it
        cannot be had, and None is returned where nothing can.

        ``tangent`` is ``dv/ds`` (R95's), on a leg that moves ``log10 w`` by ``dle`` and
        the offsets by ``doff`` per unit ``s``. At the peak time ``t*`` the margin's rate
        is ``g_x(z*) dx*/ds - doff_c`` (the envelope theorem: ``dg/dt = 0`` there, so the
        peak's own motion drops out). ``dx*/ds`` is the sensitivity at ``t*``, integrated
        from its segment's start: ``D* (t - ln 10 dle P v)``, the weight's part by Lemma WS
        (scaling the multipliers and ``w`` together leaves the states' flow unchanged), the
        offsets' by Lemma OF (they do not move the flow). One evaluation with the
        Jacobian, and one more integration of the segments that hold a peak, up to it."""
        if not isinstance(shoot, MultiArcShooting) or tangent is None:
            return None
        if dle and not getattr(self, "weight_scales", False):
            return None
        k, p = shoot.kernels, shoot.params
        n = k.N_STATES
        v = np.asarray(v, dtype=float)
        doff = np.asarray(doff, dtype=float)
        direction = np.asarray(tangent, dtype=float)
        if dle:
            direction = direction - np.log(10.0) * dle * (self._costate_mask(shoot) * v)
        # The evaluation with the Jacobian: R95's own at this solution when it is the last.
        key = shoot.memo_key(v)
        last = getattr(self, "_jac_eval", None)
        if last is not None and last[0] == key:
            segs, starts = last[1], last[2]
        else:
            _, _, segs = shoot._evaluate(v, jac=True)
            starts = list(shoot.segment_starts)
        if len(starts) != len(segs):
            return None
        own = {c for _, c in arcs}
        duration = segs[-1][3] - shoot.t0
        tiny = 1e-12 * max(duration, 1.0)
        # The peak of each limit off its arcs, on the samples the checks take (memoized).
        peaks = {}
        for ts, g, active in self._free_samples(shoot, v, n_points):
            for c in range(self.nc):
                if c in active or c in own or not len(g):
                    continue
                i = int(np.argmax(g[:, c]))
                if c not in peaks or g[i, c] > peaks[c][0]:
                    where = 0 if i == 0 else 2 if i == len(ts) - 1 else 1
                    t_hat = float(ts[i])
                    if where == 1:
                        t_hat = _vertex(ts[i - 1:i + 2], g[i - 1:i + 2, c])
                    peaks[c] = (float(g[i, c]), t_hat, where, set(active))
        # Each peak's segment of the evaluation: the one that holds its time and rides
        # its samples' limits (at an end, the one that ends or starts there).
        def held(kind: str | None, aid: int | None) -> set[int]:
            return set(k.arc_constraints(aid)) if kind == "boundary" and aid is not None else set()

        for c, (gmax, t_hat, where, active) in list(peaks.items()):
            found = None
            for j, (kind, aid, ta, tb, *_rest) in enumerate(segs):
                if kind not in (None, "boundary") or held(kind, aid) != active:
                    continue
                if ((where == 0 and abs(ta - t_hat) <= tiny) or (where == 2 and abs(tb - t_hat) <= tiny)
                        or (where == 1 and ta - tiny <= t_hat <= tb + tiny)):
                    found = j
                    break
            if found is None and where != 1:
                # An end sample short of its event: the sample itself, inside a segment.
                for j, (kind, aid, ta, tb, *_rest) in enumerate(segs):
                    if (kind in (None, "boundary") and held(kind, aid) == active
                            and ta - tiny <= t_hat <= tb + tiny):
                        found, where = j, 3
                        break
            if found is None:
                del peaks[c]
            else:
                peaks[c] = (gmax, found, t_hat, where)
        m = np.full(self.nc, -np.inf)
        rate = np.full(self.nc, np.nan)
        by_segment = {}
        for c, (gmax, j, t_star, where) in peaks.items():
            m[c] = gmax
            by_segment.setdefault(j, []).append((where, t_star, c))
        n_vec = len(v)
        for j, items in by_segment.items():
            kind, aid, ta, tb, za, flags, _ = segs[j]
            d, dt, dt_end = starts[j]
            if d is None:
                continue
            # A peak inside the segment is a stationary point of g (the envelope theorem):
            # its time is held. A peak at the segment's start or end is at an event and
            # moves with it: the sensitivity there is the moving end's (dt/dv of the end).
            t_cur, z_cur, d_cur, dt_cur = ta, np.asarray(za, dtype=float), d, dt
            order = {0: 0, 2: 2}                 # the start first, the end last, by time
            for where, t_star, c in sorted(items, key=lambda it: (order.get(it[0], 1), it[1])):
                if (where in (1, 3) and t_star > t_cur) or (where == 2 and dt_cur is not dt_end):
                    t_to, d_to = (tb, dt_end) if where == 2 else (t_star, np.zeros(n_vec))
                    try:
                        r, d_cur = shoot._segment(kind, aid, t_cur, dt_cur, z_cur, d_cur, t_to,
                                                  d_to, True, False, flags or {})
                    except _FAILURES:
                        break
                    t_cur, z_cur, dt_cur = t_to, np.asarray(r.z, dtype=float), d_to
                gx = np.asarray(k.tangency_first(c, t_cur, z_cur, p)[1], dtype=float)[0]
                rate[c] = float(gx @ (np.asarray(d_cur)[:n] @ direction)) - doff[c]
                if where == 1:
                    # From the vertex to the peak by one exact Newton step on dg/dt = 0
                    # (the generated rates): the value to second order, and the rate
                    # moved by delta d(dg/dt)/ds, with d(dg/dt)/ds = (dg/dt)_z D direction.
                    # The weight's part holds too: dg/dt is unchanged when the costates
                    # and w scale together (Lemma WS), which cancels its own w-dependence.
                    try:
                        m[c], delta, gdz = self._peak_value(shoot, kind, aid, c, t_cur, z_cur,
                                                            flags)
                        rate[c] += delta * float(gdz @ (np.asarray(d_cur) @ direction))
                    except _FAILURES:
                        pass
        return m, rate

    def _peak_value(
        self, shoot: MultiArcShooting, kind: str | None, aid: int | None, c: int, t: float,
        z: NDArray[np.float64], flags: Mapping[int, int] | None,
    ) -> tuple[float, float, NDArray[np.float64]]:
        """``(g_c at its peak near (t, z), delta, d(dg/dt)/dz)``: one Newton step on
        ``gd = dg/dt = 0``, ``delta = -gd / gdd``, and the value to second order,
        ``g + gd delta / 2``, with ``gdd = d^2g/dt^2`` along the segment's flow, exact
        from the generated rates (no step where the curvature is not negative)."""
        k, p = shoot.kernels, shoot.params
        arc = aid if kind == "boundary" else None
        gd, gt, gz = shoot._rate_of(c, arc, t, z, flags or {}, grad=True)
        if arc is None:
            f = (k.rhs_arc(t, z, p, shoot._free_arc(t, z, flags or {})) if k.N_MODES
                 else k.rhs(t, z, p))
        else:
            f = k.boundary_rhs(arc, t, z, p)
        gdd = float(gt + np.asarray(gz, dtype=float) @ np.asarray(f, dtype=float))
        g = float(np.atleast_1d(k.constraint(t, z, p))[c])
        delta = -gd / gdd if gdd < 0.0 else 0.0
        return g + 0.5 * gd * delta, delta, np.asarray(gz, dtype=float)

    def _segment_sample(
        self, shoot: MultiArcShooting, kind: str | None, aid: int | None, ta: float, tb: float,
        za: NDArray[np.float64], flags: Mapping[int, int] | None, m: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]] | None:
        """``(t, g, active)`` at ``m`` points of one segment of a multi-arc evaluation (None
        for a singular arc), as :meth:`_sample_segments` samples it."""
        k = shoot.kernels
        if kind is None:
            tr = k.trajectory(ta, za, tb, shoot.params, n_points=m, constraint_events=False,
                              arc=shoot._free_arc(ta, za, flags or {}), frozen=sorted(flags or {}),
                              rtol=self.options.rtol, atol=self.options.atol)
            return tr.t, tr.g, ()
        if kind == "boundary":
            assert aid is not None, "a boundary segment names its limit"
            ts, zs = sample_segment(k.BoundaryDynamics(aid, shoot.params), ta, tb, za, m,
                                    method="DOP853", rtol=self.options.rtol,
                                    atol=self.options.atol)
            g = np.array([k.constraint(ti, zi, shoot.params)
                          for ti, zi in zip(ts, zs, strict=True)]).reshape(len(ts), -1)
            return ts, g, tuple(k.arc_constraints(aid))
        return None

    def _free_violations(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        scale: NDArray[np.float64],
        floor: float | None = None,
    ) -> list[tuple[int, np.float64, np.float64, float]]:
        """``[(c, start, end, peak)]``: where each limit is violated while it is not ridden
        (by more than ``floor``, by default 1e-6 of its scale)."""
        out = []
        for t, g, active in self._free_samples(shoot, v):
            for c in range(self.nc):
                if c in active:
                    continue
                # Above rounding at tangential junctions.
                bad = g[:, c] > (1e-6 * scale[c] if floor is None else floor)
                if not bad.any():
                    continue
                idx = np.flatnonzero(bad)
                for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                    a, b = run[0], run[-1]
                    # Widen to the neighbouring samples, where g was still <= 0.
                    ta, tb = t[max(a - 1, 0)], t[min(b + 1, len(t) - 1)]
                    out.append((c, ta, tb, float(g[run, c].max())))
        # One violation can run across a junction of other limits: it is one, not two.
        merged = []
        for c, ta, tb, peak in sorted(out, key=lambda v: (v[0], v[1])):
            if merged and merged[-1][0] == c and ta <= merged[-1][2]:
                merged[-1] = (c, merged[-1][1], max(tb, merged[-1][2]), max(peak, merged[-1][3]))
            else:
                merged.append((c, ta, tb, peak))
        return merged

    def _merge_touching(
        self, arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
    ) -> tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]:
        """Rule R11: boundary arcs of one limit that touch or overlap are one arc.

        When the gap between two arcs of a limit closes (a split whose stretch off the
        limit dies, or a predictor carrying one arc into the next), their union is the
        set of times on the limit, so they are one arc. Its entry jump carries both,
        since mu = int d eta adds over the pieces (the convention of ``_activate``)."""
        arcs, values = list(arcs), list(values)
        merged = self.merge_touching
        while merged:
            merged = False
            # Consecutive arcs of the same limit, whatever other limits' arcs start between
            # them (Lemma E4: a gap of width <= 0 is the merged arc).
            order = sorted((i for i, (kind, _) in enumerate(arcs) if kind == "boundary"),
                           key=lambda i: (arcs[i][1], float(values[i][0])))
            for i, j in pairwise(order):
                if arcs[i][1] != arcs[j][1]:
                    continue
                (a0, a1, pa), (b0, b1, pb) = values[i], values[j]
                if b0 <= a1:
                    keep = (a0, max(a1, b1), np.asarray(pa, dtype=float) + np.asarray(pb, dtype=float))
                    values[i] = keep
                    del arcs[j], values[j]
                    self.diagnostics.fired("R11")
                    merged = True
                    break
        if getattr(self, "absorb_touches", False):
            arcs, values = self._absorb_touches(arcs, values)
        return arcs, values

    def _absorb_touches(
        self, arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
    ) -> tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]:
        """Rule R66 (Lemma IT): a touch point of a limit that lies on an arc of that limit
        (its closure) is no event of its own: its two conditions hold identically there
        and its jump only shifts the arc's multiplier. It joins the arc, its jump ``nu``
        carried to the entry: ``pi_1 += nu`` and, at order 2, ``pi_2 += nu (t_c - t_in)``
        (E4's shift). An arc ridden from the start has no entry jump and keeps it."""
        spans = [(i, c, float(val[0]), float(val[1])) for i, ((kind, c), val)
                 in enumerate(zip(arcs, values, strict=True)) if kind == "boundary"]
        drop = {}
        for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
            if kind != "touch":
                continue
            t = float(val[0])
            for j, cj, a, b in spans:
                if cj == c and np.isfinite(a) and a <= t <= b:
                    drop[i] = j
                    break
        if not drop:
            return list(arcs), list(values)
        self.diagnostics.fired("R66")
        values = list(values)
        for i, j in drop.items():
            a, b, pi = values[j]
            pi = np.atleast_1d(np.array(pi, dtype=float, copy=True))
            nu = float(np.ravel(values[i][1])[0])
            pi[0] += nu
            if pi.size > 1:
                pi[1] += nu * (float(values[i][0]) - a)
            values[j] = (a, b, pi)
        keep = [i for i in range(len(arcs)) if i not in drop]
        return [arcs[i] for i in keep], [values[i] for i in keep]

    def _mas_entries(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        names: bool = False,
    ) -> tuple[list[ArcEntry], list[Sequence[float | NDArray[np.float64]]]]:
        """MultiArcShooting entries for arcs that may overlap: ``(entries, values)``.

        The events (entries, exits, touches) are ordered by their times, so a
        limit that comes into play while another is ridden becomes an arc
        inside or across that one; the values follow the order of entry.
        """
        arcs, values = self._merge_touching(arcs, values)
        # A predictor can carry a short arc past zero length: it stays an arc, just
        # barely, and the solve or the retirement rule decides what becomes of it.
        values = [(v[0], max(v[1], v[0] + 1e-10 * max(1.0, abs(v[0]))), *v[2:])
                  if kind == "boundary" and np.isfinite(v[0]) else v
                  for (kind, _), v in zip(arcs, values, strict=True)]
        events = []
        for i, ((kind, _c), val) in enumerate(zip(arcs, values, strict=True)):
            if kind == "touch":
                events.append((float(val[0]), 1, "touch", i))
            else:
                events.append((float(val[0]), 1, "enter" if np.isfinite(val[0]) else "start", i))
                if np.isfinite(val[1]):
                    events.append((float(val[1]), 0, "exit", i))
        events.sort(key=lambda e: (e[0], e[1]))
        label = (lambda c: self.kr.CONSTRAINT_NAMES[c]) if names else (lambda c: c)
        depth, overlap = 0, False
        for _, _, ev, _ in events:
            if ev != "exit" and depth > 0:
                overlap = True             # an entry or touch while an arc is ridden
            depth += 1 if ev in ("enter", "start") else -1 if ev == "exit" else 0
        if any(ev == "start" for _, _, ev, _ in events) or depth > 0:
            overlap = True                 # only the event list can say "start" or leave one open
        order = [i for _, _, ev, i in events if ev != "exit"]
        if not overlap:
            # Plain sequence: the compact entries.
            entries = [("boundary" if arcs[i][0] == "boundary" else "touch", label(arcs[i][1]))
                       for i in order]
        else:
            entries = [(ev, label(arcs[i][1])) for _, _, ev, i in events]
        return entries, [values[i] for i in order]

    @staticmethod
    def _arcs_of(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure:
        """The structure and its values, as MultiArcShooting entries (``[]`` for none)."""
        if not isinstance(shoot, MultiArcShooting):
            return [], []
        # An arc ridden from the start has t_in = -inf, one ridden to the end t_out = inf.
        values: list[ArcValues] = []
        for i, val in enumerate(shoot.unpack_arcs(v)):
            if not isinstance(val, tuple):
                val = (val,)               # a switch's lone time: (t_s,), packed back the same
            elif shoot.arcs[i][0] == "boundary":
                val = (-np.inf if i in shoot._started else val[0],
                       np.inf if np.isnan(val[1]) else val[1], val[2])
            values.append(val)
        return [(kind, c) for kind, c, _ in shoot.arcs], values

    def _activate(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        violations: Sequence[tuple[int, float, float, float]],
    ) -> list[Structure]:
        """Structures that bring the violated limits in, most likely first.

        A violation away from the limit's arcs becomes a newborn touch point
        (order 2; always for order 3 or more, which has no arcs) or a short
        boundary arc (order 1), with zero jump. A
        violation beside arcs of the same limit widens them into one
        boundary arc that covers it: a boundary arc widens, a touch point
        grows into a boundary arc (its jump kept as the first ``pi``), and
        neighbouring arcs with the violation between them merge. A touch
        point violated on both sides may instead split into two touch points
        that share its jump; that structure is offered second. Returns a list
        of ``(arcs, values)``.
        """
        kr = self.kr
        arcs, values = self._arcs_of(shoot, v)
        duration = shoot.unpack(v)[3] - shoot.t0
        near = 0.05 * duration
        t_start = shoot.t0

        def on_limit(c: int, which: int) -> bool:
            return self._on_limit(shoot, v, c, which)

        def span(i: int) -> tuple[float, float]:
            kind, val = arcs[i][0], values[i]
            return (float(val[0]), float(val[0])) if kind == "touch" else (float(val[0]), float(val[1]))

        groups, born = [], []              # groups: [set of arc indices, [(a, b), ...]]
        touch_born = {}                    # R20: index in born -> the birth as a touch
        split_off = getattr(self, "separate_births", False)
        samples = self._free_samples(shoot, v) if split_off else []

        def separated(c: int, lo: float, hi: float) -> bool:
            """Rule R26: the limit is strictly below its level somewhere in the free
            time between ``lo`` and ``hi``, so a violation there is its own peak."""
            if not hi > lo:
                return False
            gs = [g[(t > lo) & (t < hi), c] for t, g, active in samples if c not in active]
            gs = [x for x in gs if len(x)]
            if not gs:
                return False
            reach = max(float(np.abs(g[:, c]).max()) for t, g, active in samples if c not in active)
            return float(min(x.min() for x in gs)) < -1e-6 * max(reach, 1e-300)

        for c, a, b, _ in violations:
            hits = {i for i, (_, cc) in enumerate(arcs)
                    if cc == c and a - near <= span(i)[1] and b + near >= span(i)[0]}
            if split_off:
                # Lemma E (event E1): a violation is a birth unless the limit stays at its
                # level between it and the arc; only then does the arc widen over it.
                kept = {i for i in hits
                        if not (separated(c, span(i)[1], a) or separated(c, b, span(i)[0]))}
                if kept != hits:
                    self.diagnostics.fired("R26")
                hits = kept
            q = kr.CONSTRAINT_ORDERS[c]
            if q == 1 and not hits:
                # On the limit at an end of the motion: the arc reaches that end.
                if a <= t_start + near and on_limit(c, 0):
                    born.append((("boundary", c), (-np.inf, b, np.zeros(1))))
                    continue
                if b >= t_start + duration - near and on_limit(c, -1):
                    born.append((("boundary", c), (a, np.inf, np.zeros(1))))
                    continue
            if q >= 3:
                # Order 3 or more: touch points only (no boundary arcs with a smooth
                # control law; Jacobson, Lele & Speyer 1971), so each violation is one more.
                born.append((("touch", c), (0.5 * (a + b), 0.0)))
                continue
            if not hits:
                if q == 2:
                    born.append((("touch", c), (0.5 * (a + b), 0.0)))
                else:
                    w = max(b - a, 1e-3 * duration) / 2
                    mid = 0.5 * (a + b)
                    lo, hi = mid - w, mid + w
                    t_edge = (self._corner_peak(shoot, v, c, lo, hi, rel=self.corner_rel)
                              if self.corner_touches else None)
                    if t_edge is not None:
                        # Lemma L: a peak on the edge is born as a touch point, not an arc.
                        self.diagnostics.fired("R12")
                        born.append((("touch", c), (t_edge, 0.0)))
                        continue
                    if self.holdable_births:
                        lo, hi = self._holdable(shoot, v, c, lo, hi)
                    born.append((("boundary", c), (lo, hi, np.zeros(q))))
                    if self.collapsed_touches:
                        touch_born[len(born) - 1] = (("touch", c), (self._peak_time(shoot, v, c, a, b), 0.0))
                continue
            for g in groups:
                if g[0] & hits:
                    g[0] |= hits
                    g[1].append((a, b))
                    break
            else:
                groups.append([set(hits), [(a, b)]])

        def overlap(lo: float, hi: float) -> tuple[float, float] | None:
            """The span of the arc this one overlaps most, or None."""
            spans = [span(i) for i, (kind, _) in enumerate(arcs) if kind == "boundary"]
            best = max(spans, key=lambda y: min(hi, y[1]) - max(lo, y[0]), default=None)
            return best if best and min(hi, best[1]) > max(lo, best[0]) else None

        def placed(entry_in: bool, exit_in: bool) -> list[Born]:
            """The newborn arcs with their ends moved inside the arc they overlap."""
            out = []
            for entry, val in born:
                other = overlap(val[0], val[1]) if entry[0] == "boundary" else None
                if other is None:
                    out.append((entry, val))
                    continue
                inset = 1e-3 * min(other[1] - other[0], duration)
                lo = max(val[0], other[0] + inset) if entry_in else val[0]
                hi = min(val[1], other[1] - inset) if exit_in else val[1]
                out.append((entry, (lo, hi, val[2])))
            return out

        def build(split: bool, newborn: Sequence[Born] | None = None, narrow: bool = False) -> Structure:
            replaced = {}                  # arc index -> what stands in its place
            for idx, spans in groups:
                lo_i = min(idx)
                (kind, c), val = arcs[lo_i], values[lo_i]
                for i in idx:
                    replaced[i] = []
                if split and len(idx) == 1 and kind == "touch":
                    tc, nu = val
                    left = [s_ for s_ in spans if s_[1] <= tc + 1e-12 * duration]
                    right = [s_ for s_ in spans if s_[0] >= tc - 1e-12 * duration]
                    if left and right:
                        ta = 0.5 * (min(x for x, _ in left) + tc)
                        tb = 0.5 * (tc + max(y for _, y in right))
                        replaced[lo_i] = [(("touch", c), (ta, 0.5 * nu)),
                                          (("touch", c), (tb, 0.5 * nu))]
                        continue
                # The merged arc's entry jump carries the jumps of all it absorbs. Only
                # this limit's arcs go: another limit's arc may lie between them.
                pi = np.zeros(kr.CONSTRAINT_ORDERS[c])
                for i in idx:
                    if arcs[i][0] == "touch":
                        pi[0] += values[i][1]
                    else:
                        pi += np.asarray(values[i][2], dtype=float)
                lo = min([span(i)[0] for i in idx] + [x for x, _ in spans])
                hi = max([span(i)[1] for i in idx] + [y for _, y in spans])
                if narrow and len(idx) == 1 and kind == "touch":
                    # A touch point becomes a short arc about its time: at order 2 the
                    # arc born is much shorter than the stretch first violated.
                    tc = val[0]
                    w = 0.1 * max(min(tc - lo, hi - tc), 1e-6 * duration)
                    lo, hi = tc - w, tc + w
                replaced[lo_i] = [(("boundary", c), (lo, hi, pi))]
            out = []
            for i, item in enumerate(zip(arcs, values, strict=True)):
                out += replaced.get(i, [item])
            out += list(born if newborn is None else newborn)
            out.sort(key=lambda w: float(w[1][0]))
            return [a for a, _ in out], [w for _, w in out]

        # A limit that comes into play while another is ridden may enter and
        # leave during that arc, or cross either end. The events' order is
        # fixed in a solve, and a guess in the wrong order does not converge;
        # nested is the commonest, as two limits' peaks close in on each other.
        options = []
        if any(entry[0] == "boundary" and overlap(val[0], val[1]) for entry, val in born):
            options += [build(False, placed(True, True)), build(False),
                        build(False, placed(True, False)), build(False, placed(False, True))]
        else:
            options = [build(False)]
        if any(len(g[0]) == 1 and arcs[next(iter(g[0]))][0] == "touch" for g in groups):
            alternative = build(True)
            if alternative[0] != options[0][0]:
                options.append(alternative)
            narrow = build(False, narrow=True)
            convex = (self._touch_curvatures(shoot, v)
                      if getattr(self, "touch_curvature", False) else {})
            if any(len(g[0]) == 1 and next(iter(g[0])) in convex for g in groups):
                # Rule R35: the violated touch is convex, so it has become an arc: the
                # short arc about it first, before the split into two touches.
                self.diagnostics.fired("R35")
                options.insert(0, narrow)
            else:
                options.append(narrow)
        if touch_born:
            # Rule R20: the order-1 births as touch points, offered after the arcs.
            options.append(build(False, [touch_born.get(i, b) for i, b in enumerate(born)]))
        return options

    def _touch_arcs(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        widths: Sequence[float] = (1e-4, 1e-3, 1e-2),
    ) -> list[Structure]:
        """Rule R20: the structure with each order-1 touch point made a boundary arc
        centred on it, carrying its jump, for each relative width in ``widths``."""
        if not isinstance(shoot, MultiArcShooting):
            return []
        arcs, values = self._arcs_of(shoot, v)
        return self._touches_as_arcs(arcs, values, shoot.unpack(v)[3] - shoot.t0, widths)

    def _touches_as_arcs(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        duration: float,
        widths: Sequence[float] = (1e-4, 1e-3, 1e-2),
    ) -> list[Structure]:
        """Rule R20's conversion of the structure ``(arcs, values)`` (of duration ``T``)."""
        if not any(k_ == "touch" and self.kr.CONSTRAINT_ORDERS[c] == 1 for k_, c in arcs):
            return []
        out = []
        for rel in widths:
            new_v = []
            for (kind, c), val in zip(arcs, values, strict=True):
                if kind == "touch" and self.kr.CONSTRAINT_ORDERS[c] == 1:
                    w = 0.5 * rel * duration
                    new_v.append((float(val[0]) - w, float(val[0]) + w, np.array([float(val[1])])))
                else:
                    new_v.append(tuple(val))
            new_a = [("boundary", c) if kind == "touch" and self.kr.CONSTRAINT_ORDERS[c] == 1
                     else (kind, c) for kind, c in arcs]
            out.append((new_a, new_v))
        return out

    def _touch_curvatures(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], rel: float = 1e-3,
    ) -> dict[int, float]:
        """Rule R35: the order-2 touch points of ``v`` whose limit is convex there,
        ``{arc index: g''}``. At order 2 the control does not enter ``g'``, so
        ``g'' = grad(g') . (f0 + G u)`` is exact at a state: it is taken at the samples
        on either side of the touch (the control is continuous there) and averaged. A
        curvature counts when it exceeds ``rel`` times the largest ``|g'|`` over ``T``
        (``g''``'s own scale). The trajectory is R5's (801 points), so a route step
        samples ``v`` once for both."""
        if not isinstance(shoot, MultiArcShooting):
            return {}
        arcs, values = self._arcs_of(shoot, v)
        touches = [i for i, (kind, c) in enumerate(arcs)
                   if kind == "touch" and self.kr.CONSTRAINT_ORDERS[c] == 2]
        if not touches:
            return {}
        from auto_optimal_control.lemmas import LimitObjects
        try:
            obj = LimitObjects(shoot.kernels, shoot.params)
            tr = shoot.trajectory(v, n_points=801)
        except Exception:
            return {}
        duration = shoot.unpack(v)[3] - shoot.t0
        ts, zs, us = np.asarray(tr.t), tr.z, np.asarray(tr.u, dtype=float)
        out = {}
        for i in touches:
            c, tc = arcs[i][1], float(values[i][0])
            before = np.flatnonzero(ts <= tc)
            after = np.flatnonzero(ts >= tc)
            if not len(before) or not len(after):
                continue
            m0, m1 = before[-1], after[0]
            g2 = 0.5 * (obj.curvature(c, float(ts[m0]), zs[m0], us[m0])
                        + obj.curvature(c, float(ts[m1]), zs[m1], us[m1]))
            reach = max(abs(obj.rate_parts(c, float(ts[m]), zs[m])[1])
                        for m in range(0, len(ts), max(1, len(ts) // 200)))
            if g2 > rel * max(reach, 1e-300) / duration:
                out[i] = g2
        return out

    def _peak_time(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        c: int,
        a: float,
        b: float,
        n_points: int=2001,
    ) -> float:
        """The time of the largest value of limit ``c`` on ``[a, b]`` at ``v``."""
        best_t, best_g = 0.5 * (a + b), -np.inf
        try:
            samples = self._free_samples(shoot, v, n_points)
        except _FAILURES:
            return best_t
        for t, g, active in samples:
            inside = (t >= a) & (t <= b)
            if c in active or not inside.any():
                continue
            j = np.flatnonzero(inside)[int(np.argmax(g[inside, c]))]
            if g[j, c] > best_g:
                best_t, best_g = float(t[j]), float(g[j, c])
        return best_t

    def _on_limit(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], c: int, which: int) -> bool:
        """Whether the true limit ``c`` holds at the start (0) or the end (-1) of the motion."""
        p = np.array(shoot.params, dtype=float)
        p[len(p) - self.nc:] = 0.0                 # the offsets come last
        if isinstance(shoot, MultiArcShooting):
            _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False)
            t, z = (shoot.t0, segs[0][4]) if which == 0 else (segs[-1][3], segs[-1][-1].z)
        else:
            x0, lam0, _, tf = shoot.unpack(v)
            z0 = np.concatenate([x0, lam0])
            t, z = (shoot.t0, z0) if which == 0 else (tf, shoot._propagate(z0, tf, stm=False).z)
        return abs(float(shoot.kernels.constraint(t, z, p)[c])) < 1e-5

    def _end_structure(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure | None:
        """The structure with arcs next to an end of the motion running out to it.

        As the offsets reach zero with an end state on a limit, the free stretch
        between that arc and the end shrinks to nothing, which no step can
        cross: the arc must become one ridden from the start or to the end.
        Returns ``(arcs, values)``, or None if no arc qualifies."""
        if not isinstance(shoot, MultiArcShooting) or shoot.kernels.N_SWITCHING:
            return None
        arcs, values = self._arcs_of(shoot, v)
        tf = shoot.unpack(v)[3]
        near = 0.1 * (tf - shoot.t0)
        out: list[ArcValues] = []
        changed = False
        for (kind, c), val in zip(arcs, values, strict=True):
            if kind == "boundary" and shoot.kernels.CONSTRAINT_ORDERS[c] == 1:
                if np.isfinite(val[1]) and tf - val[1] < near and self._on_limit(shoot, v, c, -1):
                    val, changed = (val[0], np.inf, val[2]), True
                if np.isfinite(val[0]) and val[0] - shoot.t0 < near and self._on_limit(shoot, v, c, 0):
                    val, changed = (-np.inf, val[1], val[2]), True
            out.append(val)
        return (arcs, out) if changed else None

    def _bound_options(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64],
    ) -> list[Structure] | None:
        """Structures that undo an overlap of arcs whose riding control leaves its bounds.

        Riding as many limits as controls fixes every control, so a stretch that
        needs more than the bound allows cannot be ridden. One arc must then end
        before that stretch, or start after it; the junction there has a control
        at its bound, so ``H`` continuity holds at it. Returns a list of
        ``(arcs, values)``, or ``None`` when every riding control is in bounds."""
        if not isinstance(shoot, MultiArcShooting) or len(shoot.arcs) < 2:
            return None
        arcs, values = self._arcs_of(shoot, v)
        tr = shoot.trajectory(v, 801)
        k, p = shoot.kernels, shoot.params
        lo, hi = k.control_bounds_batch(tr.t, tr.z, p)
        over = np.maximum(tr.u - hi, lo - tr.u).max(axis=1)
        bad = (over > 1e-6 * np.maximum(hi - lo, 1e-12).max(axis=1)) & (tr.active.sum(axis=1) >= 2)
        if not bad.any():
            return None
        t_bad = tr.t[bad]
        ta, tb = float(t_bad[0]), float(t_bad[-1])
        margin = 1e-3 * (tr.t[-1] - tr.t[0])
        hit = [i for i, ((kind, _), val) in enumerate(zip(arcs, values, strict=True))
               if kind == "boundary" and val[0] <= tb and val[1] >= ta]
        options: list[Structure] = []
        for i in hit:
            a, b, pi = values[i]
            for new in ((a, ta - margin, pi), (tb + margin, b, pi)):
                if new[1] - new[0] > margin:
                    options.append((arcs, [new if j == i else w for j, w in enumerate(values)]))
        return options or None

    def _jittered(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        rng: 'Generator',
    ) -> list[ArcValues]:
        """A copy of a structure's values with junction times and jumps perturbed."""
        out = []
        for (kind, _), val in zip(arcs, values, strict=True):
            if kind == "boundary":
                a, b, pi = val
                width = (b - a) if np.isfinite(a) and np.isfinite(b) else 0.05
                a2 = a + rng.uniform(-0.25, 0.25) * width if np.isfinite(a) else a
                b2 = b + rng.uniform(-0.25, 0.25) * width if np.isfinite(b) else b
                out.append((a2, b2, np.asarray(pi, dtype=float) * rng.uniform(0.5, 1.5)))
            elif kind == "touch":
                t, nu = val
                out.append((t * (1 + rng.uniform(-0.01, 0.01)), nu * rng.uniform(0.5, 1.5)))
            else:
                out.append(tuple(val))
        return out

    def _routes_in_parallel(
        self,
        members: Sequence[Route],
        first: "ShootingSolution",
        eps0: float | None,
        s_max: float,
        steps: list[Step],
        tol: float,
    ) -> Solved | None:
        """Rule R15 in parallel: each route of the portfolio in a forked process with the
        whole time budget; the first exact answer is solved again here (and accepted or
        not by the same checks). ``(J, shoot, sol)`` or None."""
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

    def _speculate(
        self,
        options: Sequence[tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]]],
        base: NDArray[np.float64],
        le: float,
        off: NDArray[np.float64],
        solve_structure: SolveStructure,
        state: RouteState,
    ) -> Speculated | None:
        """Solve candidate structures at once in forked processes; the first in order
        that converges within ``candidate_seconds``, as ``((arcs, values), shoot, sol)``."""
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
                sh.solve(v, tol=1e-6, budget=_budget("hybr", self.path_evaluations))
            if r.success:
                return (arcs, values), sh, r
        return None

    @staticmethod
    def _event_labels(shoot: MultiArcShooting) -> list[tuple[str, int]]:
        """Each event of ``shoot`` as ``(kind, limit)``: ``("out", c)``, ``("in", c)``..."""
        return [(ev, shoot.arcs[i][1]) for ev, i in shoot.events]

    def _swapped_pairs(
        self, orders: Sequence[Sequence[tuple[str, int]]],
    ) -> list[tuple[tuple[str, int], tuple[str, int]]]:
        """Rule R98: when the last three event orders of a settle alternate (the latest
        equal to the one two rounds before, unlike the one between) and differ only by
        adjacent events of different limits (neither a touch) trading places, those
        pairs, not tied yet; else []."""
        if len(orders) < 3:
            return []
        ell, m = orders[-1], orders[-2]
        if orders[-3] != ell or ell == m or len(ell) != len(m):
            return []
        pairs, j = [], 0
        while j < len(ell):
            if ell[j] == m[j]:
                j += 1
                continue
            if (j + 1 < len(ell) and ell[j] == m[j + 1] and ell[j + 1] == m[j]
                    and ell[j][1] != ell[j + 1][1] and "touch" not in (ell[j][0], ell[j + 1][0])):
                pairs.append((ell[j], ell[j + 1]))
                j += 2
                continue
            return []
        return [p for p in pairs if p not in self._ties]

    def _tied_events(self, shoot: MultiArcShooting) -> set[int]:
        """Rule R39: the indices of ``shoot``'s events tied to the next one."""
        labels = self._event_labels(shoot)
        return {j for j in range(len(labels) - 1)
                if (labels[j], labels[j + 1]) in self._ties and labels[j][0] != "touch"}

    def _tie_locked(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], tol: float = 1e-5) -> bool:
        """Rule R39: tie the closest adjacent pair of junctions of different limits
        (neither a touch) that lie within ``tol`` of T, untied so far. True if one was."""
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return False
        times = shoot.event_times(v)
        labels = self._event_labels(shoot)
        duration = shoot.unpack(v)[3] - shoot.t0
        best = None
        for j in range(len(times) - 1):
            a, b = labels[j], labels[j + 1]
            gap = abs(times[j + 1] - times[j])
            if (a[1] != b[1] and "touch" not in (a[0], b[0]) and (a, b) not in self._ties
                    and gap <= tol * duration and (best is None or gap < best[0])):
                best = (gap, a, b)
        if best is None:
            return False
        _, a, b = best
        self._ties.add((a, b))
        self.diagnostics.fired("R39")
        n = self.kr.CONSTRAINT_NAMES
        self._detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} locked together at a "
                     f"failed step: one junction")
        return True

    def _event_time_gradient(self, shoot: MultiArcShooting, j: int) -> NDArray[np.float64]:
        """The gradient of event ``j``'s time in ``shoot``'s unknowns: one unit entry (the
        junction times are unknowns)."""
        ev, i = shoot.events[j]
        sl = shoot._arc_slices[i]
        at = (0 if i in shoot._started else 1) if ev == "out" else 0
        e = np.zeros(shoot.n_unknowns)
        e[sl.start + at] = 1.0
        return e

    def _event_near(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], label: tuple[str, int], t_star: float,
    ) -> int | None:
        """The index of the event of ``shoot`` labelled ``label`` nearest ``t_star`` (a
        limit can have several arcs), or None."""
        labels = self._event_labels(shoot)
        times = shoot.event_times(v)
        hits = [j for j, lab in enumerate(labels) if lab == label]
        return min(hits, key=lambda j: abs(times[j] - t_star)) if hits else None

    def _gap_rate(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], tangent: NDArray[np.float64], ia: int, ib: int,
    ) -> tuple[float, float]:
        """``(t(ib) - t(ia), its rate along tangent)``: the times are unknowns, so the rate
        is the tangent's own difference."""
        times = np.array(shoot.event_times(v))
        moved = np.array(shoot.event_times(np.asarray(v, dtype=float) + tangent))
        return (float(times[ib] - times[ia]),
                float((moved[ib] - times[ib]) - (moved[ia] - times[ia])))

    def _params_at(self, leg: Leg, s: float) -> NDArray[np.float64]:
        """The route's parameter vector at ``s`` on ``leg = (le0, off0, le1, off1)``."""
        le0, off0, le1, off1 = leg
        off = np.asarray(off0, dtype=float) + s * (np.asarray(off1, dtype=float) - off0)
        return np.asarray(self.regularized_params(self._eps_at(le0 + s * (le1 - le0)),
                                                  np.zeros(self.nc), off), dtype=float)

    def _land_on_meeting(
        self,
        shoot: MultiArcShooting,
        v: NDArray[np.float64],
        s: float,
        leg: Leg,
        ia: int,
        ib: int,
        tangent: NDArray[np.float64],
        ds: float,
        tol: float,
        iterations: int=8,
    ) -> tuple[NDArray[np.float64], float] | None:
        """Rule R101: the route's point where junctions ``ia`` and ``ib`` (adjacent, ``ia``
        first) of ``shoot`` meet, ``(v*, s*)`` with ``t(ib) = t(ia)`` and ``R(v*; s*) = 0``:
        Newton on ``[R; t(ib) - t(ia)]`` in ``(v, s)``, with ``J`` and ``dR/ds`` exact (Lemmas
        WS, OF and PM), from the exact tangent's prediction of the meeting. None if it does
        not converge within ``ds`` of ``s``."""
        le0, off0, le1, off1 = leg
        dle = le1 - le0
        doff = np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float)
        gap, rate = self._gap_rate(shoot, v, tangent, ia, ib)
        if not (gap > 0 and rate < 0):
            return None
        x = np.append(np.asarray(v, dtype=float) + (gap / -rate) * tangent, s + gap / -rate)
        n = len(v)
        row = self._event_time_gradient(shoot, ib) - self._event_time_gradient(shoot, ia)
        p_saved = shoot.params.copy()
        try:
            for _ in range(iterations):
                shoot.params = self._params_at(leg, x[-1])
                res, jac, segs = shoot._evaluate(x[:-1], jac=True)
                times = np.array(shoot.event_times(x[:-1]))
                f = np.append(res, times[ib] - times[ia])
                if float(np.linalg.norm(f)) < tol:
                    break
                col = self._route_rows(shoot, x[:-1], dle, doff, res, jac,
                                       np.asarray(segs[-1][-1].z, dtype=float))
                a = np.zeros((n + 1, n + 1))
                a[:n, :n], a[:n, n], a[n, :n] = jac, col, row
                x = x + np.linalg.solve(a, -f)
            else:
                return None
        except _FAILURES:
            return None
        finally:
            shoot.params = p_saved
        if not (s < x[-1] <= s + ds):
            return None
        return x[:-1], float(x[-1])

    def _tie_group(self, a: tuple[str, int], b: tuple[str, int]) -> None:
        """Rule R101: junctions ``a`` and ``b`` are one instant, and so is every junction
        already tied to either (the group, both ways): R39's rows hold for each adjacent
        pair of the group, whatever the order its members are listed in."""
        group = {a, b}
        for x, y in self._ties:
            if x in group or y in group:
                group.update((x, y))
        for x in group:
            for y in group:
                if x != y:
                    self._ties.add((x, y))

    def _crossing_evidence(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> None:
        """Rule R101: what a converged solve says about the order of its junctions.

        A solution of a structure that lists ``a`` before ``b`` and puts ``b`` before ``a``
        is evidence against that order; one of a structure listing ``b`` first and putting
        it after ``a`` is evidence against the other. With both, neither order is
        consistent: each order's solution puts the junctions the other way, so they are
        one instant, and are tied (with the junctions already tied to either). The
        evidence of every solve is kept, across the steps of a leg, so a junction crossing
        a tied group back and forth is caught as one crossing a single junction is."""
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return
        labels = self._event_labels(shoot)
        times = shoot.event_times(np.asarray(v, dtype=float))
        _x0, _lam0, _nu, tf = shoot.unpack(np.asarray(v, dtype=float))
        duration = tf - shoot.t0
        seen = self.__dict__.setdefault("_crossed", set())

        def members(label: tuple[str, int]) -> set[tuple[str, int]]:
            return {label} | {y for x, y in self._ties if x == label}

        for j in range(len(labels) - 1):
            a, b = labels[j], labels[j + 1]
            if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
                continue
            if not times[j + 1] < times[j] - 1e-9 * duration:
                continue
            for x in members(a):
                for y in members(b):
                    seen.add((x, y))
            against = [(x, y) for x in members(a) for y in members(b) if (y, x) in seen]
            if against:
                self._tie_group(a, b)
                self.diagnostics.fired("R101")
                n = self.kr.CONSTRAINT_NAMES
                self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]}: each order's "
                             "solution puts them the other way: one instant (tied)")

    def _degenerate_point(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        s: float,
        leg: Leg,
        ds: float,
        tol: float,
    ) -> tuple[float, str] | None:
        """Rule R101: at a meeting of two junctions, the structure beyond it from the
        first-order conditions there, not from trial and repair.

        Adjacent junctions of different limits (neither a touch, not tied) whose gap the
        exact tangent closes within the next step meet at ``s*``, found exactly
        (:meth:`_land_on_meeting`). There both orders are solutions (the gap has zero
        width), and each has its own exact tangent. If the current order's gap opens again,
        the junctions only touch in time: nothing is done. If the swapped order's opens,
        it is the continuation (Lemma E5), and the step ends just past ``s*`` for the settle
        to take it. If neither opens, each order's solution would put the junctions the
        other way: they are one instant, and are tied (R39's rows). Returns ``(cap, what)``
        with ``what`` in ("swap", "tie"), or None. A meeting is decided once."""
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return None
        le0, off0, le1, off1 = leg
        dle = le1 - le0
        doff = np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float)
        v = np.asarray(v, dtype=float)
        t = self._exact_tangent(shoot, v, dle, doff)
        if t is None:
            return None
        labels = self._event_labels(shoot)
        _x0, _lam0, _nu, tf = shoot.unpack(v)
        duration = tf - shoot.t0
        done = self.__dict__.setdefault("_meetings_decided", set())
        best = None
        for j in range(len(labels) - 1):
            a, b = labels[j], labels[j + 1]
            if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
                continue
            gap, rate = self._gap_rate(shoot, v, t, j, j + 1)
            if gap > 0 and rate < 0 and gap / -rate <= ds and (best is None or gap / -rate < best[0]):
                best = (gap / -rate, j)
        if best is None:
            return None
        j = best[1]
        a, b = labels[j], labels[j + 1]
        landed = self._land_on_meeting(shoot, v, s, leg, j, j + 1, t, ds, tol)
        if landed is None:
            return None
        v_star, s_star = landed
        key = (a, b, round(s_star, 6))
        if key in done:
            return None
        done.add(key)
        import copy
        here = copy.copy(shoot)
        here.params = self._params_at(leg, s_star)
        t_here = self._exact_tangent(here, v_star, dle, doff)
        if t_here is None:
            return None
        _, r_here = self._gap_rate(here, v_star, t_here, j, j + 1)
        cap = (s_star - s) + 1e-6 * duration / max(abs(r_here), 1e-12)
        if r_here >= 0:
            return None                    # the gap opens again: the junctions only touch
        # The swapped order: the same arcs with the two junctions a hair the other way.
        t_star = shoot.event_times(v_star)[j]
        arcs, values = self._arcs_of(here, v_star)
        eta = 1e-9 * max(duration, 1.0)
        values = [list(val) for val in values]
        for label, shift in ((a, eta), (b, -eta)):
            kind, c = label
            col = 0 if kind == "in" else 1
            cands = [i for i, (k_, c_) in enumerate(arcs) if c_ == c and k_ == "boundary"
                     and np.isfinite(values[i][col])]
            if not cands:
                return None
            i = min(cands, key=lambda i_: abs(values[i_][col] - t_star))
            values[i][col] = t_star + shift
        values = [tuple(val) for val in values]
        try:
            entries, vals = self._mas_entries(arcs, values)
            swapped = self._smoothed(entries, self._eps_at(le0 + s_star * dle),
                                     np.asarray(off0, dtype=float) + s_star * doff)
            v_sw = swapped.pack_arcs(v_star[:here.n_base], vals)
        except _FAILURES:
            return None
        if not isinstance(swapped, MultiArcShooting):
            return None                    # (its arcs make it one)
        ib_sw = self._event_near(swapped, v_sw, b, t_star)
        ia_sw = self._event_near(swapped, v_sw, a, t_star)
        t_sw = self._exact_tangent(swapped, v_sw, dle, doff)
        opens = False
        if t_sw is not None and ia_sw is not None and ib_sw is not None and ib_sw < ia_sw:
            _, r_sw = self._gap_rate(swapped, v_sw, t_sw, ib_sw, ia_sw)
            opens = r_sw > 0
        n = self.kr.CONSTRAINT_NAMES
        self.diagnostics.fired("R101")
        if opens:
            self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                         f"{s_star:.6f}; the swapped order opens: it continues")
            return cap, "swap"
        self._tie_group(a, b)
        self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                     f"{s_star:.6f}; neither order opens: one instant (tied)")
        return cap, "tie"

    def _tie_crossing(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> bool:
        """Rule R39: tie the two junctions that cross most in ``v`` (of different limits,
        neither a touch). True if a new tie was made."""
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return False
        times = shoot.event_times(v)
        labels = self._event_labels(shoot)
        if len(times) < 2:
            return False
        j = int(np.argmax([a - b for a, b in pairwise(times)]))
        a, b = labels[j], labels[j + 1]
        if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
            return False
        self._ties.add((a, b))
        self.diagnostics.fired("R39")
        n = self.kr.CONSTRAINT_NAMES
        self._detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} hand over: one junction")
        return True

    def _coincide(self) -> float:
        """The tolerance (of T) below which junctions of different limits coincide, in
        either order: Rule R38's ``coincide_tol`` when it is on, and never less than the
        integration's ``rtol``. Two junctions crossed by ``d`` leave a segment of width
        ``-d`` integrated backward, which moves the motion by ``O(d |f|)``: below
        ``rtol T`` that is inside the integration's own error, so no order of the two
        can be told from the other (by symmetry, rate arcs of a rest-to-rest motion
        enter and leave at one instant, and their computed times differ by rounding)."""
        options: Tolerances | None = getattr(self, "options", None)     # a stub may have none
        floor = 0.0 if options is None else float(options.rtol)
        if getattr(self, "coincident_junctions", False):
            return max(float(self.coincide_tol), floor)
        return floor

    def _turn_back(
        self, fold: Fold, frac: float, f: float, le0: float, off_start: NDArray[np.float64], target_le: float,
        target_off: NDArray[np.float64], solve_structure: SolveStructure, settle: Settle, state: RouteState,
    ) -> bool:
        """Rule R44: put the route on the other order's branch of a fold, at a point the
        route has already passed (the side of Lemma X's fold where both orders are
        valid). The seed moves along that branch's tangent from where it was solved.
        True if a solution of that order, in order, is settled there."""
        sh_b, v_b, tangent = fold.shoot, fold.v, fold.tangent
        for f_back in (frac, frac + 0.5 * (f - frac), frac + 0.75 * (f - frac)):
            le_b = le0 + f_back * (target_le - le0)
            off_b = off_start + f_back * (np.asarray(target_off, dtype=float) - off_start)
            seed = v_b + (f_back - f) * tangent
            arcs_b, vals_b = self._arcs_of(sh_b, seed)
            try:
                sh, r = solve_structure(arcs_b, vals_b, seed[:sh_b.n_base], le_b, off_b)
            except _FAILURES:
                continue
            if not (r.success and isinstance(sh, MultiArcShooting)
                    and sh.in_order(r.v, self._coincide())):
                continue
            state.backward = True       # no second fold test inside this settle
            try:
                done = settle(sh, r, le_b, off_b, changed=True)
            finally:
                state.backward = False
            if done is None:
                continue
            self._detail(f"    R44: the other order's branch at {f_back:.6f} of the leg "
                         f"(the fold at {f:.6f}); following it back")
            state.shoot, state.v, state.le, state.off = done[0], done[1].v, le_b, off_b
            return True
        self._detail("    R44: the other order's branch could not be taken")
        return False

    @staticmethod
    def _event_column(shoot: MultiArcShooting, j: int) -> int:
        """The column of ``v`` that holds event ``j``'s time."""
        ev, i = shoot.events[j]
        sl = shoot._arc_slices[i]
        return sl.start + ((0 if i in shoot._started else 1) if ev == "out" else 0)

    def _fold_rates(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], le: float, off: NDArray[np.float64],
        direction: tuple[float, NDArray[np.float64]], first: int, second: int,
    ) -> tuple[float, float, NDArray[np.float64], float]:
        """Lemma X's quantities for one order: the gap ``t(second) - t(first)`` between two
        events (given as indices in ``shoot.events``), its rate along the route's
        ``direction`` = (d le, d off) per unit step, from the branch's tangent
        ``-J^-1 dR/ds``, the tangent itself, and J's condition after row and column
        equilibration."""
        v = np.asarray(v, dtype=float)
        dle, doff = direction
        res, jac, segs = shoot._evaluate(v, jac=True)
        try:
            # dR/ds exact (Lemmas WS and OF, or PM), from this evaluation.
            r_s = self._route_rows(shoot, v, dle, np.asarray(doff, dtype=float), res, jac,
                                   np.asarray(segs[-1][-1].z, dtype=float))
        except ValueError as exc:
            # No exact dR/ds (Lemma PM does not cover the structure): no rates either.
            raise ShootingError(f"no exact route derivative: {exc}", "other") from exc
        rows = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
        a = jac * rows[:, None]
        cols = 1.0 / np.maximum(np.abs(a).max(axis=0), 1e-300)
        sv = np.linalg.svd(a * cols[None, :], compute_uv=False)
        tangent = -np.linalg.solve(jac, r_s)
        times = shoot.event_times(v)
        gap = float(times[second] - times[first])
        rate = float(tangent[self._event_column(shoot, second)] - tangent[self._event_column(shoot, first)])
        return gap, rate, tangent, float(sv[0] / max(sv[-1], 1e-300))

    def _fold_hypotheses(
        self, shoot: MultiArcShooting, v: NDArray[np.float64], t_star: float, window: float,
    ) -> tuple[bool, str]:
        """Whether Lemma X's hypotheses hold at ``t_star``: every arc within ``window`` of it
        rides with its control interior to the box, and the control gradients of the
        limits active there are independent (Lemma B's rank). ``(ok, why)``."""
        k, p = shoot.kernels, shoot.params
        g = shoot._control_matrix()
        if g is None:
            return False, "no constant control matrix"
        _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False, record=True)
        active = set()
        for kind, aid, ta, tb, za, _flags, rr in segs:
            if not (min(ta, tb) <= t_star + window and max(ta, tb) >= t_star - window):
                continue
            for tt, zz in ((ta, za), (tb, rr.z)):
                u = np.asarray(k.control(tt, zz, p) if kind is None
                               else k.boundary_control(_arc_id(aid), tt, zz, p), dtype=float)
                lo, hi = (np.asarray(x, dtype=float) for x in k.control_bounds(tt, zz, p))
                if np.any(np.minimum(u - lo, hi - u) <= 1e-9 * np.maximum(hi - lo, 1.0)):
                    return False, "a control at its bound at the junction (a corner)"
            if kind == "boundary":
                c_id = _arc_id(aid)
                active |= set(k.arc_constraints(c_id)) if c_id >= k.N_CONSTRAINTS else {c_id}
        z_star = None
        for _kind, _aid, ta, tb, za, _flags, _rr in segs:
            if min(ta, tb) <= t_star <= max(ta, tb):
                z_star = za
                break
        if z_star is None or not active:
            return True, ""
        grads = []
        for c in sorted(active):
            q = k.CONSTRAINT_ORDERS[c]
            n_x = np.asarray(k.tangency_gradient(c, t_star, z_star, p)[1])
            g_u = g.T @ n_x[q - 1][:k.N_STATES]
            grads.append(g_u / max(np.linalg.norm(g_u), 1e-300))
        sv = np.linalg.svd(np.array(grads), compute_uv=False)
        if len(grads) > g.shape[1] or sv[-1] < 1e-6:
            return False, "the active limits' control gradients are dependent (Lemma B)"
        return True, ""

    def _fold_check(
        self, history: "Sequence[tuple[MultiArcShooting | SingleShooting, ShootingSolution]]",
        shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution", le: float, off: NDArray[np.float64],
        direction: tuple[float, NDArray[np.float64]] | None,
    ) -> Fold | None:
        """Rule R44: whether the crossed solution ``sol`` and an earlier one in ``history``
        (this settle's solutions, same point) are the two orders of one pair of events,
        both crossed, at a fold of Lemma X. Returns the other order's branch to turn back
        on, or None."""
        if direction is None or not isinstance(shoot, MultiArcShooting):
            return None
        mine = self._event_labels(shoot)
        times = shoot.event_times(sol.v)
        by_time = [mine[j] for j in sorted(range(len(mine)), key=lambda j_: times[j_])]
        for sh_o, sol_o in reversed(history):
            if not isinstance(sh_o, MultiArcShooting):
                continue                   # no events
            theirs = self._event_labels(sh_o)
            if theirs != by_time:
                continue                   # not the order this solution's times ask for
            diff = [j for j in range(len(mine)) if mine[j] != theirs[j]]
            if not (len(diff) == 2 and diff[1] == diff[0] + 1
                    and mine[diff[0]] == theirs[diff[1]] and mine[diff[0]][1] != mine[diff[1]][1]):
                return None
            j = diff[0]
            if sh_o.in_order(sol_o.v, self._coincide()):
                return None                # the earlier order was not crossed: E5's reorder
            try:
                g_a, a_a, _t_a, c_a = self._fold_rates(sh_o, sol_o.v, le, off, direction, j, j + 1)
                g_b, a_b, t_b, c_b = self._fold_rates(shoot, sol.v, le, off, direction, j + 1, j)
            except _FAILURES:
                return None
            # Common coordinate: the gap t(theirs[j+1]) - t(theirs[j]); valid >= 0 for the
            # earlier order (A), <= 0 for this one (B).
            if max(c_a, c_b) > self.fold_condition:
                self._detail(f"    fold test: Jacobian condition {max(c_a, c_b):.1e} (not regular)")
                return None
            t_star = 0.5 * (shoot.event_times(sol.v)[j] + sh_o.event_times(sol_o.v)[j])
            duration = shoot.unpack(sol.v)[3] - shoot.t0
            ok, why = self._fold_hypotheses(shoot, sol.v, t_star, abs(g_a) + abs(g_b) + 1e-6 * duration)
            if ok:
                ok, why = self._fold_hypotheses(sh_o, sol_o.v, t_star, abs(g_a) + abs(g_b) + 1e-6 * duration)
            names = [self.kr.CONSTRAINT_NAMES[c] for _, c in theirs[j:j + 2]]
            if not ok:
                self._detail(f"    fold test at {names}: {why}")
                return None
            self._detail(f"    fold test at {[e for e, _ in theirs[j:j + 2]]} {names}: gap rates "
                         f"{a_a:+.2e} and {a_b:+.2e}" + (": a fold (Lemma X)" if a_a * a_b < 0 else ""))
            if a_a * a_b >= 0:
                return None
            return Fold(shoot=shoot, v=np.asarray(sol.v, dtype=float), tangent=t_b,
                        gap=g_b, rate=a_b, key=(tuple(names), round(float(t_star), 3)))
        return None

    def _retire(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure | None:
        """The structure without arcs that have died: a boundary arc shrunk to
        nothing becomes a touch point (order 2 or more) or goes (order 1), and a touch
        point whose jump has the wrong sign goes. ``None`` if nothing changes."""
        arcs, values = self._arcs_of(shoot, v)
        if not arcs:
            return None
        duration = shoot.unpack(v)[3] - shoot.t0
        # Junctions that crossed (rule R10 lets the residual through them): the same arcs,
        # with their events sorted again, is a structure change.
        crossed = isinstance(shoot, MultiArcShooting) and not shoot.in_order(v, self._coincide())
        out_a: list[tuple[str, int]] = []
        out_v: list[ArcValues] = []
        changed = crossed
        convex = self._touch_curvatures(shoot, v) if getattr(self, "touch_curvature", False) else {}
        for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
            if i in convex:
                # Rule R35: the touch has become an arc. Short, and inside its
                # neighbours' events, so that no two junctions coincide (Lemma D).
                self.diagnostics.fired("R35")
                changed = True
                others = [t_ for j, (k_, v_) in enumerate(zip(arcs, values, strict=True)) if j != i
                          for t_ in ((v_[0],) if k_[0] == "touch" else (v_[0], v_[1]))
                          if np.isfinite(t_)]
                # Events coincident with the touch (R38: other limits' touches at the
                # same instant, as by symmetry) bound no width: their arcs start and end
                # together with this one.
                same = self._coincide() * duration
                gap = min((abs(t_ - val[0]) for t_ in others if abs(t_ - val[0]) > same),
                          default=duration)
                w = min(1e-3 * duration, 0.25 * gap)
                out_a.append(("boundary", c))
                out_v.append((val[0] - w, val[0] + w, np.array([float(val[1]), 0.0])))
                continue
            if kind == "boundary" and val[1] - val[0] < 1e-6 * duration:
                changed = True
                if self.kr.CONSTRAINT_ORDERS[c] >= 2 or (
                        self.collapsed_touches and float(np.asarray(val[2])[0]) > 1e-12):
                    # Rule R20 at order 1: a collapsed arc that still carries a jump.
                    if self.kr.CONSTRAINT_ORDERS[c] == 1:
                        self.diagnostics.fired("R20 collapse")
                    out_a.append(("touch", c))
                    out_v.append((0.5 * (val[0] + val[1]), float(np.asarray(val[2])[0])))
                continue
            if kind == "touch" and val[1] < -1e-9:
                changed = True
                continue
            if (getattr(self, "retire_negative", False) and kind == "boundary"
                    and self.kr.CONSTRAINT_ORDERS[c] == 1
                    and float(np.atleast_1d(val[2])[0]) < -1e-7):
                # Rule R31: the jump monitor of an order-1 arc is negative.
                self.diagnostics.fired("R31")
                changed = True
                continue
            out_a.append((kind, c))
            out_v.append(val)
        return (out_a, out_v) if changed else None

    def _corner_peak(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        c: int,
        a: float,
        b: float,
        rel: float=1e-2,
    ) -> float | None:
        """The time of the peak of limit ``c`` on ``[a, b]`` if it lies on the edge of the
        holdable set (margin within ``rel`` of the jerks' reach there: the equality case
        of Lemma I'), else None."""
        from auto_optimal_control.lemmas import LimitObjects
        try:
            obj = LimitObjects(shoot.kernels, shoot.params)
            tr = shoot.trajectory(v, n_points=4001)
        except Exception:
            return None
        inside = np.flatnonzero((tr.t >= a) & (tr.t <= b))
        if len(inside) < 3:
            return None
        j0 = inside[int(np.argmax(tr.g[inside, c]))]
        t0, z0 = float(tr.t[j0]), tr.z[j0]
        a_, _d = obj.rate_parts(c, t0, z0)
        lo_, hi_ = (np.asarray(x, dtype=float) for x in shoot.kernels.control_bounds(t0, z0, shoot.params))
        reach = float(np.abs(a_) @ (0.5 * (hi_ - lo_)))
        m = obj.margin(c, t0, z0)
        return t0 if abs(m) <= rel * max(reach, 1e-300) else None

    def _holdable(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], c: int, a: float, b: float,
    ) -> tuple[float, float]:
        """The stretch of ``[a, b]`` about the peak of limit ``c`` on which it can be held.

        Where a limit of order 1 is reached at an interior time, its one-sided rates
        have opposite signs, so (the control set being convex) some admissible control
        makes the rate zero: every contact lies in the set where the riding problem is
        feasible (Lemma I of ``docs/notes/structure_certificates.md``). In particular the
        peak of a violation does, up to the sampling. A newborn arc seeded where the
        limit cannot be held fails to integrate, so its ends are pulled in to the
        stretch about the peak where the riding control exists (the kernel's riding
        solve is exact: it fails only when no admissible control holds the limit)."""
        k, p = shoot.kernels, shoot.params
        try:
            tr = shoot.trajectory(v, n_points=4001)
        except Exception:
            return a, b
        ts, zs = tr.t, tr.z
        inside = np.flatnonzero((ts >= a) & (ts <= b))
        if len(inside) < 3:
            return a, b
        g = tr.g[inside, c]
        j0 = int(np.argmax(g))

        def ok(j: int) -> bool:
            try:
                k.boundary_control(c, float(ts[inside[j]]), zs[inside[j]][:2 * k.N_STATES], p)
                return True
            except Exception:
                return False

        if not ok(j0):
            # The peak is on the edge (equality in Lemma I's corollary: the free control
            # is at the corner there), so the arc is born one-sided, on the side where
            # the limit becomes holdable: start from the nearest holdable sample.
            near = [j for j in sorted(range(len(inside)), key=lambda j: abs(j - j0)) if ok(j)]
            if not near:
                return a, b
            j0 = near[0]
            self.diagnostics.fired("R6 one-sided")
        lo = j0
        while lo > 0 and ok(lo - 1):
            lo -= 1
        hi = j0
        while hi < len(inside) - 1 and ok(hi + 1):
            hi += 1
        if lo == 0 and hi == len(inside) - 1:
            return a, b
        duration = shoot.unpack(v)[3] - shoot.t0
        lo_t, hi_t = float(ts[inside[lo]]), float(ts[inside[hi]])
        if hi_t - lo_t < 1e-4 * duration:
            mid = float(ts[inside[j0]])
            lo_t, hi_t = mid - 5e-5 * duration, mid + 5e-5 * duration
        self.diagnostics.fired("R6")
        self._detail(f"    {self.kr.CONSTRAINT_NAMES[c]}: held only on [{lo_t:.5f}, {hi_t:.5f}] "
                     f"of [{a:.5f}, {b:.5f}]: the newborn arc is placed there")
        return lo_t, hi_t

    def _solve_structure(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        base: NDArray[np.float64],
        le: float,
        off: NDArray[np.float64],
        path_tol: float,
        state: RouteState | None = None,
    ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution]":
        """The path problem at ``(le, off)`` with structure ``(arcs, values)``, solved
        from ``base``: ``(shoot, sol)``. ``state.solves`` counts the solves."""
        entries, values = self._mas_entries(arcs, values)
        sh = self._smoothed(entries, self._eps_at(le), off)
        guess = sh.pack_arcs(base, values) if arcs else np.asarray(base, dtype=float)
        if state is not None:
            state.solves += 1
        if isinstance(sh, MultiArcShooting) and (sh._open or sh._started):
            # On an arc that reaches a fixed end on the limit, the terminal row and the
            # riding say the same thing: rank-deficient, which needs the damped solver.
            return sh, sh.solve_damped(guess, tol=path_tol, max_steps=40, max_seconds=30.0)
        budget = _budget("hybr", self.path_evaluations)
        if self.kr.system.riding is not None:
            # Limits ridden at run time make every evaluation dear: a cheap attempt
            # first, and only a step that gets close earns the slower solve.
            reject = self._reject_theta
            carried = self.__dict__.setdefault("_carried", {})
            key = (repr(entries), len(guess))
            # Rule R61 (Lemma AC): the last Jacobian of this structure starts the chord.
            j0 = carried.get(key) if self.carry_jacobian else None
            r = sh.solve_chord(guess, tol=path_tol, reject_theta=reject, jacobian=j0)
            if self.carry_jacobian and r.jacobian is not None and r.success:
                carried.clear()
                carried[key] = r.jacobian
            if r.too_far:
                return sh, r               # Rule R37: a shorter step, not a slower solve
            if (not r.success and r.residual_norm >= 1e5 and self.edge_exits and arcs
                    and isinstance(sh, MultiArcShooting)):
                # The seed did not propagate. If an arc rides past the edge of the
                # holdable set, its exit is pulled in to the edge (Lemma I).
                pulled = sh.pull_in_exits(guess)
                if pulled is not None:
                    self.diagnostics.fired("R8")
                    self._detail("    exits pulled in to the edge of the holdable set")
                    guess = pulled
                    if state is not None:
                        state.solves += 1
                    r = sh.solve_chord(guess, tol=path_tol)
            reach = max(self.path_fallback, float(getattr(self, "path_newton_reach", 0.0))
                        if getattr(self, "path_newton", False) else 0.0)
            if r.success or not r.residual_norm < reach:
                return sh, r
            if getattr(self, "path_newton", False):
                # Rule R90 (Lemma AC): the chord failed on its carried Jacobian's
                # contraction; Newton with a fresh Jacobian at each iterate and a line
                # search on ||R|| takes a few Jacobians where MINPACK's Broyden updates
                # take a hundred evaluations or more. MINPACK follows if it fails.
                if state is not None:
                    state.solves += 1
                nr = sh.solve_line_newton(guess, tol=path_tol)
                if nr.success:
                    self.diagnostics.fired("R90")
                    return sh, nr
            if not r.residual_norm < self.path_fallback:
                return sh, r               # MINPACK only near the answer, as before
        r = sh.solve(guess, tol=path_tol, budget=budget)
        if (not r.success and r.residual_norm < 1e-2 and arcs and sh.tangent_junctions):
            # A control at its bound at a junction jumps there: H continuity, not tangency.
            if state is not None:
                state.solves += 1
            sh.tangent_junctions = False
            alt = sh.solve(guess, tol=path_tol, budget=budget)
            if alt.success:
                return sh, alt
            sh.tangent_junctions = True
        return sh, r

    def _width_step(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], frac: float,
        point: Callable[[float], tuple[float, NDArray[np.float64]]], factor: float, tol: float,
        iterations: int = 10, guess: tuple[NDArray[np.float64], float] | None = None, arc: int | None = None,
    ) -> tuple[NDArray[np.float64], float, int, float, float] | None:
        """Rule R2: a step in a young arc's width, with the route's parameter solved for.

        Near a birth (or death) of an order-1 arc its width moves like the square root
        of the route's parameter (Lemma E), so steps in the parameter stall while steps
        in the width are regular. The narrowest finite order-1 arc's width is set to
        ``factor`` times its current value and the system ``[Phi(v; s), w - w_target]``
        is solved for ``(v, s)``, with ``point(s) = (le, off)`` the route's line.
        ``guess`` is a predicted ``(v, s)`` to start from, ``arc`` the arc's index.
        Returns ``(v, s, arc, w, w_target)`` or None."""
        if not isinstance(shoot, MultiArcShooting):
            return None
        duration = shoot.unpack(v)[3] - shoot.t0
        best: tuple[int, float, slice] | None = None
        for i, ((kind, _c, q), sl) in enumerate(zip(shoot.arcs, shoot._arc_slices, strict=True)):
            if kind != "boundary" or q != 1 or i in shoot._started or i in shoot._open:
                continue
            if arc is not None and i != arc:
                continue
            w = float(v[sl.start + 1] - v[sl.start])
            if 0 < w < 0.05 * duration and (best is None or w < best[1]):
                best = (i, w, sl)
        if best is None:
            return None
        i, w, sl = best
        target = factor * w
        p_saved = shoot.params.copy()

        def params(sv: float) -> NDArray[np.float64]:
            le, off = point(sv)
            return np.asarray(self.regularized_params(self._eps_at(le), np.zeros(self.nc), off),
                              dtype=float)

        # The route's line: point(s) is linear in s, so its direction is the difference
        # of two points.
        (le_a, off_a), (le_b, off_b) = point(0.0), point(1.0)
        dle, doff = le_b - le_a, np.asarray(off_b, dtype=float) - np.asarray(off_a, dtype=float)

        def resid(
            x: NDArray[np.float64], jac: bool,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]:
            shoot.params = params(float(x[-1]))
            col = None
            if jac:
                res, jac_full, segs = shoot._evaluate(x[:-1], jac=True)
                try:
                    # dR/ds exact (Lemmas WS and OF, or PM).
                    col = self._route_rows(shoot, x[:-1], dle, doff, res, jac_full,
                                           np.asarray(segs[-1][-1].z, dtype=float))
                except ValueError:
                    col = None
            else:
                res, jac_full = shoot.residual(x[:-1]), None
            row = x[sl.start + 1] - x[sl.start] - target
            return np.append(res, row), jac_full, col

        if guess is not None:
            x = np.append(np.asarray(guess[0], dtype=float), float(guess[1]))
        else:
            x = np.append(np.asarray(v, dtype=float), frac)
        mid = 0.5 * (x[sl.start] + x[sl.start + 1])
        x[sl.start], x[sl.start + 1] = mid - 0.5 * target, mid + 0.5 * target
        try:
            for _ in range(iterations):
                res, jac_full, col = resid(x, True)
                err = float(np.linalg.norm(res))
                if not np.isfinite(err):
                    return None
                if err < tol:
                    break
                if col is None:
                    return None            # no exact dR/ds (Lemmas WS, OF and PM): no step
                n = len(x) - 1
                a = np.zeros((n + 1, n + 1))
                a[:n, :n] = jac_full
                a[:n, n] = col
                a[n, sl.start + 1], a[n, sl.start] = 1.0, -1.0
                dx = np.linalg.lstsq(a, -res, rcond=None)[0]
                step = 1.0
                for _ in range(6):
                    try:
                        r_t = resid(x + step * dx, False)[0]
                        if np.linalg.norm(r_t) < (1 - 0.25 * step) * err:
                            break
                    except _FAILURES:
                        pass
                    step *= 0.5
                else:
                    return None
                x = x + step * dx
            else:
                return None
        except _FAILURES:
            return None
        finally:
            shoot.params = p_saved
        self.diagnostics.fired("R2")
        self._detail(f"    width step: arc {i} from {w:.3e} to {target:.3e}, route parameter "
                     f"{frac:.6f} -> {x[-1]:.6f}")
        return x[:-1], float(x[-1]), i, w, target

    def _order2_death(
        self,
        shoot0: MultiArcShooting | SingleShooting,
        v0: NDArray[np.float64],
        shoot1: MultiArcShooting | SingleShooting,
        v1: NDArray[np.float64],
    ) -> tuple[int, float] | None:
        """Rule R50: ``(arc index, theta)`` for the order-2 arc of ``v0``'s structure whose
        width is positive at ``v0`` and has crossed zero at ``v1`` (the same structure, one
        step on), earliest first; ``theta`` is the secant's zero in the step (Lemma E'':
        the width is linear in the route parameter). None if no arc died."""
        if not (isinstance(shoot0, MultiArcShooting) and isinstance(shoot1, MultiArcShooting)):
            return None
        a0, val0 = self._arcs_of(shoot0, v0)
        a1, val1 = self._arcs_of(shoot1, v1)
        if a0 != a1:
            return None
        duration = shoot1.unpack(v1)[3] - shoot1.t0
        best = None
        for i, ((kind, c), x0, x1) in enumerate(zip(a0, val0, val1, strict=True)):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] < 2:
                continue
            if i in shoot0._open or i in shoot0._started:
                continue
            w0, w1 = float(x0[1] - x0[0]), float(x1[1] - x1[0])
            if not (w0 > 1e-6 * duration and w1 < 1e-6 * duration):
                continue
            th = w0 / (w0 - w1)
            if 0.0 < th < 1.0 and (best is None or th < best[1]):
                best = (i, th)
        return best

    def _death_points(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v1: NDArray[np.float64],
        v0: NDArray[np.float64],
        s1: float,
        s0: float,
        s_fail: float,
    ) -> list[tuple[int, float]]:
        """Rule R17: ``[(arc index, s*)]`` for finite order-1 arcs that shrink from ``v1``
        (at ``s1``) to ``v0`` (at ``s0``) and, by a secant in ``w^2``, die before
        ``s_fail``, the step that failed; earliest death first.

        By Lemma E an arc's width obeys ``s - s* = kappa w^2 + O(w^3)`` near its birth
        or death, with the branch smooth in ``w``: so ``w^2`` is C^1 in ``s`` with a
        nonzero slope, and the secant through two points of the path finds ``s*`` to
        ``O(ds^2)``. Past ``s*`` the arc is gone; the step without it is solved and
        judged as any other."""
        if not isinstance(shoot, MultiArcShooting) or not s0 > s1:
            return []
        a0, val0 = self._arcs_of(shoot, v0)
        a1, val1 = self._arcs_of(shoot, v1)
        if a0 != a1:
            return []
        duration = shoot.unpack(v0)[3] - shoot.t0
        out = []
        for i, ((kind, c), x0, x1) in enumerate(zip(a0, val0, val1, strict=True)):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] != 1 or len(x0) < 2:
                continue
            if i in shoot._open or i in shoot._started:
                continue                   # an arc run out to an end has no death
            w0, w1 = float(x0[1] - x0[0]), float(x1[1] - x1[0])
            if not (w1 > w0 > 0 and w0 < 0.05 * duration):
                continue
            s_star = s0 + (s0 - s1) * w0 ** 2 / (w1 ** 2 - w0 ** 2)
            if s0 < s_star < s_fail:
                out.append((i, s_star))
        return sorted(out, key=lambda e: e[1])

    def _width_moves(
        self,
        shoot: MultiArcShooting | SingleShooting,
        v: NDArray[np.float64],
        frac: float,
        point: Callable[[float], tuple[float, NDArray[np.float64]]],
        tol: float,
    ) -> Iterator[tuple[NDArray[np.float64], float, int | None]]:
        """Rule R2's moves at a stall, from Lemma E's normal form ``s = s* + kappa w^2``.

        A step to half the young arc's width tells which side of the event the route is
        on. If ``s`` moves forward the arc is dying: ``w^2`` is linear in ``s``, so the
        death is at ``s* = s_half + (s_half - s) / 3``; the moves are the structure
        without the arc just past ``s*``, then the half step. If ``s`` moves back the
        arc is being born: ``kappa`` and ``s*`` from the two points predict ``s`` at
        ``1.5 w``, and ``v`` is predicted linearly in ``w`` (the branch is smooth in
        ``w``). Yields ``(v, s, dropped arc or None)``, best first."""
        half = self._width_step(shoot, v, frac, point, 0.5, tol)
        if half is None:
            return
        v_h, s_h, i, w0, w_h = half
        if s_h > frac:
            s_star = s_h + (s_h - frac) * w_h ** 2 / (w0 ** 2 - w_h ** 2)
            beyond = s_star + 0.25 * (s_star - frac)
            if s_star < 1.0:
                self.diagnostics.fired("R2 death")
                self._detail(f"    width steps: arc {i} dies at s = {s_star:.6f}; past it without")
                yield v, min(beyond, 1.0), i
            yield v_h, s_h, None
            return
        kappa = (frac - s_h) / (w0 ** 2 - w_h ** 2)
        if not kappa > 0:
            return
        s_star = frac - kappa * w0 ** 2
        w_t = 1.5 * w0
        s_t = s_star + kappa * w_t ** 2
        v_t = v + (v - v_h) * (w_t - w0) / (w0 - w_h)
        grown = self._width_step(shoot, v, frac, point, 1.5, tol, guess=(v_t, float(s_t)), arc=i)
        if grown is not None and frac < grown[1] <= 1.0:
            self.diagnostics.fired("R2 birth")
            yield grown[0], grown[1], None

    def _split_rising_order2(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[ArcValues],
        i: int,
        t_lo: float,
        t_hi: float,
        mu_lo: float,
        mu_hi: float,
        at_entry: bool,
        at_exit: bool,
        t_on: NDArray[np.float64],
        mu_on: NDArray[np.float64],
        duration: float,
        dmu_on: NDArray[np.float64],
    ) -> list[Structure] | None:
        """Rule R36: R5's split of an order-2 arc where its multiplier rises (Lemma H2).

        The entry jump of an order-2 arc is ``(pi_1, pi_2)`` with ``pi_2 = mu(t_in+)`` and
        ``pi_1 = nu_in - mu'(t_in+)``. The first piece keeps the arc's jump; the second
        enters with ``(-mu'(t), mu(t))`` at its entry ``t``, the jump that continues the
        arc's costate there (no atom), which Newton then corrects. A rise from the entry
        (to the exit) trims the arc instead, as R18; the gaps are the plain ones, a little
        wider and narrower than the rise, and R34's, wider by half and twice."""
        a_, b_, pi = values[i]
        a, b = float(a_), float(b_)
        self.diagnostics.fired("R36")
        self._detail(f"    {self.kr.CONSTRAINT_NAMES[arcs[i][1]]}: multiplier rises on "
                     f"[{t_lo:.5f}, {t_hi:.5f}] (Lemma H2): split the order-2 arc")
        # The trajectory samples each junction from both sides, so a time can repeat: mu
        # and its exact rate mu' (``dmu_on``) are taken on the distinct times (the last
        # value at each).
        t_u, last = np.unique(np.asarray(t_on, float)[::-1], return_index=True)
        mu_u = np.asarray(mu_on, float)[::-1][last]
        dmu = np.asarray(dmu_on, float)[::-1][last]
        pi_first = np.atleast_1d(np.asarray(pi, float)).copy()

        def entering(t: float) -> NDArray[np.float64]:
            return np.array([-float(np.interp(t, t_u, dmu)), float(np.interp(t, t_u, mu_u))])

        out_a = [*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]]
        out: list[Structure] = []
        w = t_hi - t_lo
        # A rise that starts (ends) within a tenth of its stretch of the entry (exit) is
        # at it: the piece it would leave is no arc. The rise is often bounded by another
        # limit's junction, so the new junction is offered a little past it, then half
        # and twice the stretch past (as R34), never on it (Lemma D).
        piece = 1e-4 * duration
        at_entry = at_entry or t_lo - a < max(0.1 * w, piece)
        at_exit = at_exit or b - t_hi < max(0.1 * w, piece)
        for f in (0.02, 0.5, 2.0):
            if at_entry and t_hi + f * w < b - piece:
                t_e = t_hi + f * w
                out.append((list(arcs), [*values[:i], (t_e, b, entering(t_e)), *values[i + 1:]]))
            if at_exit and t_lo - f * w > a + piece:
                out.append((list(arcs), [*values[:i], (a, t_lo - f * w, pi_first.copy()), *values[i + 1:]]))
        if not (at_entry or at_exit):
            for f in (0.02, -0.02, 0.5, 2.0):
                lo, hi = t_lo - f * w, t_hi + f * w
                if lo > a + piece and hi < b - piece and hi - lo > 1e-6 * duration:
                    mu_hi_ = float(np.interp(hi, t_on, mu_on))
                    for p2 in (entering(hi), np.array([0.0, mu_hi_]),
                               np.array([float(pi_first[0]), mu_hi_])):
                        out.append((out_a, [*values[:i], (a, lo, pi_first.copy()), (hi, b, p2), *values[i + 1:]]))
            # The arc may not come back after the rise (or not have been there before
            # it): the piece before the rise alone, then the piece after it alone.
            for f in (0.02, 0.5, 2.0):
                if t_lo - f * w > a + piece:
                    out.append((list(arcs), [*values[:i], (a, t_lo - f * w, pi_first.copy()), *values[i + 1:]]))
            for f in (0.02, 0.5, 2.0):
                if t_hi + f * w < b - piece:
                    t_e = t_hi + f * w
                    out.append((list(arcs), [*values[:i], (t_e, b, entering(t_e)), *values[i + 1:]]))
        return out or None

    def _jump_splits(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int=4001,
    ) -> list[Structure] | None:
        """Rule R103: where an order-1 arc's multiplier jumps up at one instant (another
        limit's junction), the structures that take the limit off there: a short gap
        about the jump (three widths), the arc ending at it (a hand-over) and the arc
        starting at it. The pieces' jumps continue the multiplier (as R5's: the first
        leaves with mu = 0, the second enters with the multiplier after the jump). A list
        of ``(arcs, values)``, or None."""
        if not isinstance(shoot, MultiArcShooting):
            return None
        k, p = shoot.kernels, shoot.params
        arcs, values = self._arcs_of(shoot, v)
        tr = shoot.trajectory(v, n_points)
        duration = shoot.unpack(v)[3] - shoot.t0
        best = None
        for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] != 1:
                continue
            on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
            if len(on) < 3:
                continue
            mu = []
            for j in on:
                aid = int(tr.arc[j])
                col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(aid)).index(c)
                mu.append(float(np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))[col]))
            mu = np.asarray(mu)
            jumps = np.diff(mu)
            j = int(np.argmax(jumps))
            if not jumps[j] > 1e-6 * max(1.0, float(np.abs(mu).max())):
                continue
            if best is None or jumps[j] > best[0]:
                best = (jumps[j], i, float(tr.t[on[j + 1]]), mu[j], mu[j + 1])
        if best is None:
            return None
        _, i, t_j, mu_lo, mu_hi = best
        a, b, pi = values[i]
        b_end = b if np.isfinite(b) else shoot.unpack(v)[3]    # an arc open to the end
        pi1 = np.atleast_1d(np.asarray(pi, float)).copy()
        pi1[0] -= mu_lo
        pi2 = np.atleast_1d(np.asarray(mu_hi, float))
        out = []
        for w in (1e-3 * duration, 3e-3 * duration, 1e-2 * duration):
            if a < t_j - w and t_j + w < b_end:
                out.append(([*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]],
                            [*values[:i], (a, t_j - w, pi1), (t_j + w, b, pi2), *values[i + 1:]]))
        if a < t_j:
            out.append((arcs, [*values[:i], (a, t_j, pi1), *values[i + 1:]]))
        if t_j < b_end:
            out.append((arcs, [*values[:i], (t_j, b, pi2), *values[i + 1:]]))
        return out or None

    def _rise_report(self, shoot: MultiArcShooting, v: NDArray[np.float64], n_points: int=4001) -> str:
        """Where each order-1 arc's multiplier rises most: its window and the junctions
        nearest it (a diagnostic of R103)."""
        k, p = shoot.kernels, shoot.params
        arcs, values = self._arcs_of(shoot, v)
        tr = shoot.trajectory(v, n_points)
        times = shoot.event_times(v)
        labels = self._event_labels(shoot)
        n = self.kr.CONSTRAINT_NAMES
        out = []
        for (kind, c), val in zip(arcs, values, strict=True):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] != 1:
                continue
            on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
            if len(on) < 3:
                continue
            mu = []
            for j in on:
                aid = int(tr.arc[j])
                col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(aid)).index(c)
                mu.append(float(np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))[col]))
            mu = np.asarray(mu)
            low = np.minimum.accumulate(mu)
            rise = mu - low
            jh = int(np.argmax(rise))
            if rise[jh] <= 1e-6:
                continue
            jl = int(np.flatnonzero(mu[:jh + 1] == low[jh])[-1])
            ta, tb = float(tr.t[on[jl]]), float(tr.t[on[jh]])
            near = sorted(range(len(times)), key=lambda e: abs(times[e] - 0.5 * (ta + tb)))[:3]
            out.append(f"{n[c]} by {rise[jh]:.3g} on [{ta:.5f}, {tb:.5f}] near "
                       + ", ".join(f"{labels[e][0]}:{n[labels[e][1]]}@{times[e]:.5f}" for e in near))
        return "; ".join(out)

    def _split_rising(
        self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int = 801,
    ) -> list[Structure] | None:
        """Structures with an order-1 boundary arc split where its multiplier rises.

        On an order-1 arc ``mu(t) = int_t^{t_out} d eta`` with ``eta >= 0`` (Lemma H of
        ``docs/notes/structure_certificates.md``, which holds for each limit separately
        while others are active too). Where ``mu`` rises, ``eta < 0``: the limit must
        leave there. The arc becomes two, with the gap over the stretch of the largest
        rise (running minimum to maximum); the second arc's entry jump is ``mu`` where it
        starts. A list of ``(arcs, values)``, or ``None`` if no arc rises."""
        if not isinstance(shoot, MultiArcShooting):
            return None
        k, p = shoot.kernels, shoot.params
        arcs, values = self._arcs_of(shoot, v)
        tr = shoot.trajectory(v, n_points)
        duration = shoot.unpack(v)[3] - shoot.t0
        best = None
        best_abs = None
        orders = (1, 2) if getattr(self, "order2_rise", False) else (1,)
        for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
            if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] not in orders:
                continue
            on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
            if len(on) < 3:
                continue
            mu = []
            for j in on:
                aid = tr.arc[j]
                m_ = k.boundary_multiplier(aid, tr.t[j], tr.z[j], p)
                mu.append(float(np.atleast_1d(m_)[0]) if aid < k.N_CONSTRAINTS
                          else float(np.atleast_1d(m_)[list(k.arc_constraints(aid)).index(c)]))
            mu = np.asarray(mu)
            run_min = np.minimum.accumulate(mu)
            rise = mu - run_min
            j_hi = int(np.argmax(rise))
            if rise[j_hi] <= 1e-6 * max(1.0, float(np.abs(mu).max())):
                continue
            j_lo = int(np.flatnonzero(mu[:j_hi + 1] == run_min[j_hi])[-1])
            t_lo, t_hi = float(tr.t[on[j_lo]]), float(tr.t[on[j_hi]])
            score = rise[j_hi]
            if getattr(self, "relative_rise", False):
                score = rise[j_hi] / max(float(np.abs(mu).max()), 1e-300)
            if t_hi - t_lo < 1e-6 * duration:
                continue
            if best_abs is None or rise[j_hi] > best_abs[0]:
                best_abs = (rise[j_hi], i)
            if best is not None and score <= best[0]:
                continue
            best = (score, i, t_lo, t_hi, mu[j_lo], mu[j_hi], j_lo == 0, j_hi == len(on) - 1,
                    tr.t[on], mu, on)
        if best is None:
            return None
        _, i, t_lo, t_hi, mu_lo, mu_hi, at_entry, at_exit, t_on, mu_on, on_idx = best
        if best_abs is not None and best_abs[1] != i:
            # Rule R33 chose another arc than the largest absolute rise.
            self.diagnostics.fired("R33")
        self._split_limit = arcs[i][1]
        a, b, pi = values[i]
        if self.kr.CONSTRAINT_ORDERS[arcs[i][1]] == 2:
            # dmu/dt at the samples, exact: the multiplier's generated gradient on the arc's
            # flow (boundary_multiplier_rate_batch), for the second piece's jump.
            c_r = arcs[i][1]
            idx = np.asarray(on_idx)
            dmu_on = np.empty(len(idx))
            ids = tr.arc[idx]
            for aid in np.unique(ids):
                sel = ids == aid
                col = (0 if aid < k.N_CONSTRAINTS
                       else list(k.arc_constraints(int(aid))).index(c_r))
                dmu_on[sel] = k.boundary_multiplier_rate_batch(
                    int(aid), tr.t[idx[sel]], tr.z[idx[sel]], p)[:, col]
            return self._split_rising_order2(arcs, values, i, t_lo, t_hi, mu_lo, mu_hi,
                                             at_entry, at_exit, t_on, mu_on, duration, dmu_on)
        self.diagnostics.fired("R5")
        self._detail(f"    {self.kr.CONSTRAINT_NAMES[arcs[i][1]]}: multiplier rises on "
                     f"[{t_lo:.5f}, {t_hi:.5f}] (eta < 0): split the arc")
        out_a = [*arcs[:i], arcs[i], arcs[i], *arcs[i + 1:]]
        # The first piece must leave with mu = 0: mu_new = mu - mu(t_lo) on it, so its
        # entry jump falls by mu(t_lo). The second enters with mu(t_hi).
        pi1 = np.atleast_1d(np.asarray(pi, float)).copy()
        pi1[0] -= mu_lo
        pi2 = np.atleast_1d(np.asarray(mu_hi, float))
        # The rise is often exactly another limit's arc (its junctions bound it): a gap
        # on those junctions would make events coincide (Lemma D), so the gap is
        # offered a little wider, then a little narrower.
        d = 0.02 * (t_hi - t_lo)
        out = []
        if self.trim_rising and (at_entry or at_exit):
            # Rule R18: mu on an arc is at most its entry value (Lemma H), so a rise that
            # starts at the entry (ends at the exit) is a stretch the arc must not cover;
            # the split would leave a piece of zero width there, and the trimmed arc is
            # the structure it tends to. It is offered first.
            self.diagnostics.fired("R18")
            lo_t, hi_t = (t_hi, b) if at_entry else (a, t_lo)
            pi_t = pi2 if at_entry else pi1
            if hi_t - lo_t > 1e-6 * duration:
                out.append((arcs, [*values[:i], (lo_t, hi_t, pi_t), *values[i + 1:]]))
        if self.exit_before_saturation:
            t_s = self._own_saturation(shoot, tr, on_idx, arcs[i][1], t_lo)
            if t_s is not None and t_s - a > 1e-6 * duration:
                # Rule R29 (Lemma U): the rise starts where the limit's own control joins
                # the held set, so the piece leaves just before that moment: a gap from
                # there to the rise's end, or, for a rise to the exit, a trim.
                self.diagnostics.fired("R29")
                t_e = t_s - 0.02 * (t_s - a)
                p1 = np.atleast_1d(np.asarray(pi, float)).copy()
                p1[0] -= float(np.interp(t_e, t_on, mu_on))
                if at_exit or not t_hi + d < b:
                    out.insert(0, (arcs, [*values[:i], (a, t_e, p1), *values[i + 1:]]))
                else:
                    out.insert(0, (out_a, [*values[:i], (a, t_e, p1), (t_hi + d, b, pi2), *values[i + 1:]]))
        if self.split_normal_form:
            c_split = arcs[i][1]
            on_idx = np.asarray(on_idx)
            eta_on = np.empty(len(on_idx))
            ids = tr.arc[on_idx]
            for aid in np.unique(ids):
                sel = ids == aid
                col = (0 if aid < k.N_CONSTRAINTS
                       else list(k.arc_constraints(int(aid))).index(c_split))
                eta_on[sel] = -k.boundary_multiplier_rate_batch(
                    int(aid), tr.t[on_idx[sel]], tr.z[on_idx[sel]], p)[:, col]
            gap = self._split_gap(t_on, mu_on, self._split_weights(shoot, tr, on_idx, c_split),
                                  eta=eta_on)
            if gap is not None and a < gap[0] < gap[1] < b:
                # Rule R27: the gap of Lemma E3's moment conditions, offered first.
                self.diagnostics.fired("R27")
                lo, hi, level = gap
                p1 = np.atleast_1d(np.asarray(pi, float)).copy()
                p1[0] -= level
                p2 = np.atleast_1d(level)
                out.append((out_a, [*values[:i], (a, lo, p1), (hi, b, p2), *values[i + 1:]]))
        for lo, hi in ((t_lo - d, t_hi + d), (t_lo + d, t_hi - d)):
            if not (lo > a and hi < b):
                continue
            out.append((out_a, [*values[:i], (a, lo, pi1), (hi, b, pi2), *values[i + 1:]]))
        if getattr(self, "wide_gaps", False):
            # Rule R34: the same split seeded by continuity (the first piece keeps the
            # arc's entry jump, so the seed is the current solution up to the gap),
            # with the gap wider than the rise.
            w = t_hi - t_lo
            for f in (0.5, 2.0):
                lo, hi = t_lo - f * w, t_hi + f * w
                if lo > a and hi < b:
                    self.diagnostics.fired("R34")
                    out.append((out_a, [*values[:i], (a, lo, np.atleast_1d(np.asarray(pi, float)).copy()), (hi, b, pi2),
                                        *values[i + 1:]]))
        return out or None

    def _own_saturation(
        self,
        shoot: MultiArcShooting | SingleShooting,
        tr: ArcTrajectory,
        idx: NDArray[np.int64],
        c: int,
        t_rise: float,
        samples: int=3,
    ) -> float | None:
        """Lemma U: the time near ``t_rise`` (within ``samples`` samples of ``tr``) at
        which the held set on the arc changes in a control that moves limit ``c``'s
        rate (``a_k != 0``), joining or leaving, or None. ``idx`` are the arc's samples
        in ``tr``. (Lemma U holds at any such change after which the density is
        negative, not only at the limit's own control joining.)"""
        from auto_optimal_control.lemmas import LimitObjects
        try:
            obj = LimitObjects(shoot.kernels, shoot.params)
        except ValueError:
            return None
        k, p = shoot.kernels, shoot.params
        idx = np.asarray(idx)
        j = int(np.argmin(np.abs(tr.t[idx] - t_rise)))
        a_vec = np.abs(np.asarray(obj.rate_parts(c, float(tr.t[idx[j]]), tr.z[idx[j]])[0], float))
        moving = [kk for kk in range(len(a_vec)) if a_vec[kk] > 1e-6 * max(a_vec.max(), 1e-300)]

        def held(q: int) -> tuple[int, ...]:
            lo, hi = (np.asarray(x, float) for x in k.control_bounds(tr.t[q], tr.z[q], p))
            u = np.asarray(tr.u[q], float)
            return tuple(kk for kk in moving
                         if min(u[kk] - lo[kk], hi[kk] - u[kk]) <= 1e-6 * (hi[kk] - lo[kk]))

        for q in range(max(j - samples, 1), min(j + samples + 1, len(idx))):
            if held(idx[q]) != held(idx[q - 1]):
                return float(tr.t[idx[q]])
        return None

    @staticmethod
    def _order_crossing(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> float:
        """Rule R30: how far ``v``'s junctions have crossed, as a fraction of T: the
        largest step back between consecutive event times (the order monitor of V1,
        negated); 0 when they are in order."""
        if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return 0.0
        times = [shoot.t0, *shoot.event_times(v), shoot.unpack(v)[3]]
        back = max(a - b for a, b in pairwise(times))
        return max(back, 0.0) / (times[-1] - times[0])

    def _split_resolved(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> bool:
        """Rule R28: whether a split (or trim) solution has the density monitor of the
        limit it split back to zero: no rise of its multiplier beyond the final
        check's tolerance (V1), and no arc of it of zero width."""
        c = getattr(self, "_split_limit", None)
        if c is None or not isinstance(shoot, MultiArcShooting):
            return True
        try:
            dens = self._densities(shoot, v)
        except _FAILURES:
            return False
        duration = shoot.unpack(v)[3] - shoot.t0
        arcs, values = self._arcs_of(shoot, v)
        spans = sorted((val[0], val[1]) for (kind, cc), val in zip(arcs, values, strict=True)
                       if kind == "boundary" and cc == c)
        if any(b - a <= 1e-6 * duration for a, b in spans) or any(
                n[0] - p[1] <= 1e-6 * duration for p, n in pairwise(spans)):
            return False
        return all(rise <= 1e-6 * max(1.0, mu_max) for cc, _, _, rise, mu_max in dens if cc == c)

    def _split_weights(
        self, shoot: MultiArcShooting | SingleShooting, tr: ArcTrajectory, idx: NDArray[np.int64], c: int,
    ) -> NDArray[np.float64]:
        """``D = 1 / [(A_F R_F^{-1} A_F^T)^{-1}]_{cc}`` at the samples ``idx`` of
        ``tr``: how fast limit ``c`` moves per unit of its released multiplier, with
        the other limits ridden there still held and the controls at their bounds
        fixed (Lemma P's ``a_F^T R_F^{-1} a_F`` for one limit). Ones when the
        problem lacks the certificates (C1, C2) that make it computable."""
        from auto_optimal_control.lemmas import LimitObjects
        try:
            obj = LimitObjects(shoot.kernels, shoot.params)
        except ValueError:
            return np.ones(len(idx))
        k, p = shoot.kernels, shoot.params
        out = np.ones(len(idx))
        for n, j in enumerate(idx):
            t, z, u = float(tr.t[j]), tr.z[j], np.asarray(tr.u[j], float)
            lo, hi = (np.asarray(b, float) for b in k.control_bounds(t, z, p))
            f = np.flatnonzero(np.minimum(u - lo, hi - u) > 1e-6 * (hi - lo))
            rows = [c] + [int(cc) for cc in np.flatnonzero(tr.active[j]) if cc != c]
            try:
                a = np.array([obj.rate_parts(cc, t, z)[0] for cc in rows])[:, f]
                m = a @ np.linalg.solve(obj.R[np.ix_(f, f)], a.T)
                out[n] = 1.0 / np.linalg.inv(m)[0, 0]
            except (np.linalg.LinAlgError, ValueError, IndexError):
                out[n] = np.nan
        if not np.all(np.isfinite(out) & (out > 0)):
            return np.ones(len(idx))
        return out

    @staticmethod
    def _split_gap(
        t: NDArray[np.float64],
        mu: NDArray[np.float64],
        d: NDArray[np.float64] | None = None,
        *,
        eta: NDArray[np.float64],
    ) -> tuple[float, float, float] | None:
        """Rule R27: the free gap of a split (Lemma E3), ``(a, b, level)`` or None.

        ``mu`` is the arc's multiplier at the times ``t``, and ``eta`` its density
        ``-dmu/dt`` there (exact, from the multiplier's gradient). Released on ``[a, b]``,
        the limit moves at ``dg/dt = D (mu - mu(a))`` to leading order, and it must
        return to its level tangentially. So the gap's ends satisfy:
        - ``mu(a) = mu(b)``, the level;
        - ``int_a^b D (mu - mu(a)) = 0``.
        The gap straddles the stretch where ``mu`` rises (``eta < 0``). The level is
        found by bisection between ``mu``'s values at the stretch's ends.
        - For a quadratic dip of ``eta`` and constant ``D``, the gap is centred on
          the minimum, with ``h^2 = -6 eta_min / eta''``.
        - Where ``eta`` is negative on one window of a held set (Lemma P), the gap
          is that window, slightly widened."""
        t, mu = np.asarray(t, float), np.asarray(mu, float)
        keep = np.concatenate([[True], np.diff(t) > 0])
        t, mu = t[keep], mu[keep]
        d = np.ones_like(t) if d is None else np.asarray(d, float)[keep]
        if len(t) < 5:
            return None
        eta = np.asarray(eta, float)[keep]
        j = int(np.argmin(eta))
        if not eta[j] < 0:
            return None
        r1, r2 = j, j
        while r1 > 0 and eta[r1 - 1] < 0:
            r1 -= 1
        while r2 < len(t) - 1 and eta[r2 + 1] < 0:
            r2 += 1

        def ends(level: float) -> tuple[int, int, float, float] | None:
            a = r1
            while a > 0 and mu[a] < level:
                a -= 1
            b = r2
            while b < len(t) - 1 and mu[b] > level:
                b += 1
            if mu[a] < level or mu[b] > level or a == 0 or b == len(t) - 1:
                return None        # the gap would reach the arc's end: R18's trim
            ta = float(np.interp(level, [mu[a + 1], mu[a]], [t[a + 1], t[a]]))
            tb = float(np.interp(level, [mu[b], mu[b - 1]], [t[b], t[b - 1]]))
            return a, b, ta, tb

        def moment(level: float) -> float | None:
            e = ends(level)
            if e is None:
                return None
            a, b, ta, tb = e
            tt = np.concatenate([[ta], t[a + 1:b], [tb]])
            ff = np.concatenate([[0.0], d[a + 1:b] * (mu[a + 1:b] - level), [0.0]])
            return float(np.sum(0.5 * (ff[1:] + ff[:-1]) * np.diff(tt)))

        lo, hi = mu[r1], mu[r2]
        span = hi - lo
        if not span > 0:
            return None
        lo, hi = lo + 1e-9 * span, hi - 1e-9 * span
        f_lo, f_hi = moment(lo), moment(hi)
        if f_lo is None or f_hi is None or not f_lo > 0 > f_hi:
            return None
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f = moment(mid)
            if f is None:
                return None
            lo, hi = (mid, hi) if f > 0 else (lo, mid)
        level = 0.5 * (lo + hi)
        e = ends(level)
        if e is None:
            return None
        _, _, ta, tb = e
        return ta, tb, float(level)

    def _rebuilt(self, arcs: Sequence[tuple[str, int]], jac: float, sol: 'ShootingSolution', tangent: bool) -> Solved:
        """``(J, shoot, sol)`` for an exact answer a route already accepted: the exact
        problem's shooting for ``arcs``, with the route's solution."""
        kx, px = self.exact_kernels, self.exact_params()
        if arcs:
            shoot = self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev, open_end=True,
                                     rtol=self.options.rtol, atol=self.options.atol)
        else:
            shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
        shoot.tangent_junctions = tangent
        return jac, shoot, sol

    def _exact_jump(
        self, arcs: Sequence[ArcEntry], v: NDArray[np.float64], tol: float, reorders: int = 0,
    ) -> "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None":
        """The exact problem's solve of structure ``arcs`` from ``v``: ``(J, shoot, sol)`` or None."""
        kx, px = self.exact_kernels, self.exact_params()
        tol_in, tol = tol, _scaled(tol, v)
        # A large problem's search has run on tangential junctions; if a control really does
        # jump at one, the rows that allow it are the ones to try next.
        for tangent in ((True, False) if kx.system.riding is not None else (False,)):
            try:
                shoot: MultiArcShooting | SingleShooting
                if arcs:
                    shoot = self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev, open_end=True,
                                            rtol=self.options.rtol, atol=self.options.atol)
                    method = "lm" if kx.N_SWITCHING else "hybr"
                else:
                    shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
                    method = "hybr"
                shoot.tangent_junctions = tangent
                if isinstance(shoot, MultiArcShooting) and (shoot._open or shoot._started):
                    sol = shoot.solve_damped(v, tol=tol, max_seconds=60.0)
                else:
                    # A good path solution is one or two Newton steps away; MINPACK can
                    # throw it far off, and takes many more evaluations to get there.
                    sol = shoot.solve_newton(v, tol=tol) if self.exact_newton else None
                    if sol is None or not sol.success:
                        sol = shoot.solve(v, method=method, tol=tol,
                                          budget=_budget(method, 4 * self.attempt_evaluations))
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
                    sol = replace(sol, max_violation=shoot._max_violation(sol.v))
                if self._accept(shoot, sol, tol):
                    return self.objective(shoot, sol.v), shoot, sol
                self._detail(f"  exact solve: residual {sol.residual_norm:.1e} (max |v| "
                             f"{np.abs(sol.v).max():.1e}), "
                             f"max violation {sol.max_violation:.1e}; {self._rejection(shoot, sol)}")
                if (getattr(self, "exact_reorders", False) and arcs and reorders < 2
                        and sol.success and isinstance(shoot, MultiArcShooting)
                        and not shoot.in_order(sol.v, self._coincide())):
                    # Rule R41: junctions of the exact solution crossed. Two events of
                    # different limits pass each other transversally (E5), so the
                    # structure with the events in the order of their times is the one
                    # beyond the crossing; it is solved from this solution and judged as
                    # any other.
                    arcs_x, vals_x = self._arcs_of(shoot, sol.v)
                    entries_x, ev_x = self._mas_entries(arcs_x, vals_x)
                    if list(entries_x) != list(arcs):
                        self.diagnostics.fired("R41")
                        self._detail("  exact solve: junctions crossed; the events in the "
                                     "order of their times")
                        seed = self._multi_arc(kx, px, entries_x, max_nfev=self.attempt_nfev,
                                               open_end=True, rtol=self.options.rtol, atol=self.options.atol).pack_arcs(
                                                   sol.v[:shoot.n_base], ev_x)
                        hit = self._exact_jump(entries_x, seed, tol_in, reorders + 1)
                        if hit is not None:
                            return hit
                if (getattr(self, "exact_splits", False) and arcs and reorders < 2 and sol.success
                        and isinstance(shoot, MultiArcShooting)):
                    # Rule R103: the exact answer's only fault is a multiplier that rises on
                    # an order-1 arc (Lemma H): that arc leaves the limit there. The route's
                    # splits of it (R5, R27's gap, R18's trim) are offered to the exact
                    # problem, each solved from this answer and judged as any other.
                    d = shoot.diagnostics(sol.v)
                    clean = (not np.any(np.asarray(d.free_arc_violation) > 1e-8)
                             and not np.any(np.asarray(d.boundary_bound_violation) > 1e-8))
                    options_s = self._split_rising(shoot, sol.v) if clean else None
                    if clean and not options_s:
                        # The rise is a jump at one instant (another limit's junction moves
                        # this one's multiplier up): the gap, the hand-over and the start
                        # there are the candidates.
                        self._detail("  exact solve: R103 rises " + self._rise_report(shoot, sol.v))
                        options_s = self._jump_splits(shoot, sol.v)
                    self._detail(f"  exact solve: R103 {'clean' if clean else 'not clean'}, "
                                 f"{len(options_s or [])} splits offered")
                    for arcs_s, vals_s in (options_s or [])[:6]:
                        entries_s, ev_s = self._mas_entries(arcs_s, vals_s)
                        self.diagnostics.fired("R103")
                        self._detail(f"  exact solve: R103 split {self._names(arcs_s)}")
                        try:
                            seed = self._multi_arc(kx, px, entries_s, max_nfev=self.attempt_nfev, open_end=True,
                                                   rtol=self.options.rtol, atol=self.options.atol,
                                                   ).pack_arcs(sol.v[:shoot.n_base], ev_s)
                        except _FAILURES:
                            continue
                        hit = self._exact_jump(entries_s, seed, tol_in, reorders + 1)
                        if hit is not None:
                            return hit
            except _FAILURES as exc:
                self._detail(f"  exact solve failed: {exc}")
        return None

    def _rejection(self, shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution") -> str:
        """Why ``_accept`` turned a converged solution down (for the log)."""
        if not sol.success or not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
            return "not converged" if not sol.success else "rejected"
        try:
            d = shoot.diagnostics(sol.v)
        except _FAILURES as exc:
            return f"diagnostics failed: {exc}"
        names = shoot.kernels.CONSTRAINT_NAMES
        violated = {names[c]: round(float(g), 6) for c, g in enumerate(d.free_arc_violation)
                    if g > 1e-8}
        return (f"violated off their arcs {violated}, controls past their bounds on arcs "
                f"{np.round(d.boundary_bound_violation, 6).tolist()}, touch nu "
                f"{np.round(d.touch_nu, 6).tolist()}, mu rises "
                f"{[float(f'{x:.3g}') for x in d.boundary_mu_rise]}, mu ranges "
                f"{[(round(a, 6), round(b, 6)) for a, b in d.boundary_mu]}")

    def _neighbour_state(
        self, start: HomotopyResult | None, le: float, scale: NDArray[np.float64],
    ) -> tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], NDArray[np.float64]] | None:
        """Rule R102: ``(shoot, v, off0)``, the route's start at a neighbour's answer, or None.

        ``start`` is an exact answer of this problem at other parameters. Where each
        limit's ``g`` differs between them by a constant (the limits' values moved, and
        nothing else), this problem at offsets ``off0 = g_here - g_there`` is the
        neighbour's, so its answer solves the route's shooting there; it is polished by
        Newton. Offsets must not be negative (the neighbour's limits are looser)."""
        if not isinstance(start, HomotopySuccess):
            return None
        k = self.kr
        n_own = len(self.params)
        here = np.asarray(self.params, dtype=float).copy()
        there = np.asarray(start.params, dtype=float)[:n_own]
        if there.shape != here.shape:
            return None
        zero = np.zeros(self.nc)
        p_here = np.asarray(self.regularized_params(self._eps_at(le), zero, zero), dtype=float)
        try:
            self.params = there
            p_there = np.asarray(self.regularized_params(self._eps_at(le), zero, zero), dtype=float)
        finally:
            self.params = here
        try:
            tr = start.shooting.trajectory(start.solution.v, 7)
        except _FAILURES:
            return None
        diffs = np.array([np.asarray(k.constraint(t, z, p_here), dtype=float)
                          - np.asarray(k.constraint(t, z, p_there), dtype=float)
                          for t, z in zip(tr.t, tr.z, strict=True)])
        off0 = diffs.mean(axis=0)
        if np.max(np.abs(diffs - off0)) > 1e-9 * max(1.0, float(np.max(scale))):
            return None                    # not the limits' values alone
        if np.min(off0) < -1e-12 * float(np.max(scale)):
            return None                    # the neighbour's limits are not all looser
        off0 = np.maximum(off0, 0.0)
        try:
            entries = self._entries(start.shooting)
            shoot = self._smoothed(list(entries), self._eps_at(le), off0)
            r = shoot.solve_newton(np.asarray(start.solution.v, dtype=float),
                                   tol=_scaled(1e-10, start.solution.v), max_iterations=12)
        except _FAILURES:
            return None
        if not r.success:
            return None
        return shoot, np.asarray(r.v, dtype=float), off0

    def _active_set(
        self,
        sol: "ShootingSolution",
        eps0: float | None,
        s_max: float,
        steps: list[Step],
        tol: float,
        max_solves: int = 1500,
    ) -> "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None":
        """The active-set route: from the unconstrained regularized solution ``sol``
        at ``eps0``, tighten every limit from just above the solution to its
        true value, bringing in arcs as limits come into play, then lower
        ``eps`` with the structure following, trying the exact problem at each
        step. Returns ``(J, shoot, sol)`` or None.

        Each limit has its own offset, so the offsets form a vector annealed to
        zero. They first fall together; when that stalls, typically because
        several limits come into play at once, each moves on alone, which
        separates the events. When none can move, the route returns to the
        last change of structure and rules out the structure chosen there."""
        deadline = time.perf_counter() + self.active_set_seconds
        banned, checkpoints, ended = set(), [], set()
        tried_splits: dict[tuple[ArcEntry, ...], int] = {}     # split structure -> times tried (at most 3)

        def key(
            arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
        ) -> tuple[ArcEntry, ...]:
            return tuple(self._mas_entries(arcs, values, True)[0])

        le_start = float(np.log10(eps0)) if self.bang_bang else 0.0
        le_target: float | None = None
        if self._weight_route():
            le_start = le_target = float(np.log10(self.weight_value))
            factor = float(self.weight_start) if self.weight_start else 1.0
            if factor != 1.0:
                # Rule R24: the unconstrained solution at the larger weight, by Newton
                # along log w from the one at its value (no arcs: a smooth path).
                moved = self._weight_moved(sol, le_target, le_target + float(np.log10(factor)))
                if moved is not None:
                    self.diagnostics.fired("R24")
                    sol, le_start = moved
        shoot = self._smoothed([], self._eps_at(le_start) if not self.bang_bang else eps0,
                               np.zeros(self.nc))
        (_, g, _), = self._free_samples(shoot, sol.v)
        # Violations are measured against how much each limit's g moves along the
        # unconstrained solution, or, when it hardly moves there (a joint the motion
        # barely uses), how far that solution is from the limit.
        scale = np.maximum(np.maximum(g.max(axis=0) - g.min(axis=0), np.abs(g.max(axis=0))), 1e-12)
        self._route_scale = scale
        off0 = np.maximum(g.max(axis=0), 0.0) + 1e-3 * scale
        if self.offset_start == "staggered":
            # Rule R1 (docs/notes/structure_certificates.md, Lemmas C and D): offsets that
            # all start just above their peaks bring every limit in at once; a random head
            # start per limit separates the births, with probability one.
            peaks = np.maximum(g.max(axis=0), 0.0)
            draw = np.random.default_rng(self.offset_seed).uniform(0.5, 1.5, self.nc)
            off0 = peaks * (1.0 + draw) + 1e-3 * scale
        peaks0 = g.max(axis=0)
        v_start = sol.v
        if self._route_start is not None:
            # Rule R102: the route from a neighbour's answer, at the offsets that make this
            # problem the neighbour's (its structure, its solution polished there).
            got = self._neighbour_state(self._route_start, le_start, scale)
            if got is not None:
                shoot, v_start, off0 = got
                self.diagnostics.fired("R102")
                self._say(f"  R102: the route starts from the neighbour's answer, offsets "
                          f"up to {float(np.max(off0 / scale)):.3g} of their scales")
        state = RouteState(shoot, v_start, le_start, off0.copy())
        log_eps_min = state.le - s_max
        state.progress_at = time.perf_counter()

        def stalled() -> bool:
            """Rule R15: no new low of the offsets for ``stall_seconds`` (with a portfolio,
            the next route gets the time that is left)."""
            if not self.portfolio or state.best_tight <= 1e-12:
                return False               # one route, or offsets at zero: the last phase
            return time.perf_counter() - state.progress_at > self.stall_seconds

        # The path only has to be followed closely, not solved to the last digit:
        # at an order-1 entry with a smooth control H continuity has a double
        # root, and Newton converges only linearly there. The exact jumps use ``tol``.
        path_tol = max(tol, 1e-6)

        def solve_structure(
            arcs: Sequence[tuple[str, int]],
            values: Sequence[Sequence[float | NDArray[np.float64]]],
            base: NDArray[np.float64],
            le: float,
            off: NDArray[np.float64],
        ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution]":
            sh_, r_ = self._solve_structure(arcs, values, base, le, off, path_tol, state)
            if getattr(self, "degenerate_points", False) and getattr(r_, "success", False):
                self._crossing_evidence(sh_, r_.v)       # Rule R101
            return sh_, r_

        def settle(
            sh: MultiArcShooting | SingleShooting,
            r: "ShootingSolution",
            le: float,
            off: NDArray[np.float64],
            changed: bool = False,
        ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None":
            """Bring in violated limits and retire dead arcs until the solution at
            (le, off) is consistent; ``(shoot, sol)`` or None. ``changed``: the
            structure was just changed, so a large violation is that change's doing."""
            # hook: settle (pipeline.py): the step's monitors, each passing, rejecting the
            # step with a reason, accepting it, or proposing structures to repair it.
            ctx = SettleContext(self, state, sh, r, le, off, changed, scale, tried_splits, key)
            verdict = self.pipelines.settle_start.first(ctx)
            if isinstance(verdict, Reject):
                state.why = verdict.why
                return None
            visits = {}                    # Rule R94: structures this settle has reached
            orders = []                    # Rule R98: the event orders of its rounds
            for _ in range(2 * self.nc + 4):
                if getattr(self, "cycle_ties", False) and changed and isinstance(sh, MultiArcShooting):
                    orders.append(self._event_labels(sh))
                    pairs = self._swapped_pairs(orders)
                    if pairs:
                        # Rule R98: the rounds alternate two orders that differ by
                        # adjacent junctions of different limits trading places: each
                        # order's solution puts them the other way, so they are one
                        # instant. Tie them (R39's rows) and solve this structure again.
                        for a, b in pairs:
                            self._ties.update({(a, b), (b, a)})
                        self.diagnostics.fired("R98")
                        n = self.kr.CONSTRAINT_NAMES
                        self._detail("    R98: " + ", ".join(
                            f"{a[0]}:{n[a[1]]} = {b[0]}:{n[b[1]]}" for a, b in pairs)
                            + " (one instant)")
                        arcs_t, values_t = self._arcs_of(sh, r.v)
                        base_t = r.v[:sh.n_base]
                        try:
                            nsh, nr = solve_structure(arcs_t, values_t, base_t, le, off)
                        except _FAILURES:
                            pass
                        else:
                            if nr.success:
                                sh, r = nsh, nr
                                orders = []
                if ((getattr(self, "settle_cycles", False)
                     or getattr(self, "degenerate_points", False)) and changed):
                    # R94, and R101's guarantee: a structure reached a third time stops.
                    k_now = key(*self._arcs_of(sh, r.v))
                    visits[k_now] = visits.get(k_now, 0) + 1
                    if visits[k_now] > 2:
                        # A structure reached a third time: the repairs cycle (the two
                        # orders of crossed junctions, a birth and its merge), and the
                        # rounds left would repeat them. The step is shortened instead.
                        self.diagnostics.fired("R94")
                        state.why = "structure changes did not settle"
                        return None
                ctx.sh, ctx.r, ctx.changed = sh, r, changed
                verdict = self.pipelines.settle.answer(ctx)
                if isinstance(verdict, Reject):
                    state.why = verdict.why
                    return None
                if isinstance(verdict, Accept):
                    return sh, r
                options, optional = verdict.options, verdict.optional
                base = r.v[:sh.n_base] if isinstance(sh, MultiArcShooting) else r.v
                options = [o for o in options if key(*o) not in banned]
                if self.parallel > 1 and options and not optional:
                    hit = self._speculate(options, base, le, off, solve_structure, state)
                    if hit is None:
                        state.why = "no structure converged"
                        return None
                    (arcs, values), nsh, nr = hit
                    self._detail(f"    try in parallel: {self._mas_entries(arcs, values, True)[0]}")
                    sh, r = nsh, nr
                    changed = True
                    self._say(f"  structure: {self._names(arcs)}")
                    continue
                for arcs, values in options:
                    if key(arcs, values) in banned:
                        continue
                    try:
                        nsh, nr = solve_structure(arcs, values, base, le, off)
                    except _FAILURES as exc:
                        self._detail(f"    try {self._mas_entries(arcs, values, True)[0]}: {exc}")
                        continue
                    self._detail(f"    try {self._mas_entries(arcs, values, True)[0]}: "
                                 f"residual {nr.residual_norm:.1e}")
                    if nr.success and optional and self.split_must_resolve \
                            and not self._split_resolved(nsh, nr.v):
                        # Rule R28: a split that leaves the rise (or closes its gap) has
                        # not continued the event (V4); the next option is tried.
                        self.diagnostics.fired("R28")
                        self._detail("    the split leaves the multiplier rising: not taken")
                        continue
                    if nr.success:
                        break
                else:
                    if optional:
                        return sh, r
                    state.why = "no structure converged"
                    return None
                sh, r = nsh, nr
                changed = True
                self._say(f"  structure: {self._names(arcs)}")
            state.why = "structure changes did not settle"
            return None

        def advance(
            target_le: float,
            target_off: NDArray[np.float64],
            on_step: Callable[[], bool] | None = None,
            ds_min: float = 1e-6,
            turn_to: tuple[float, NDArray[np.float64]] | None = None,
            backward: bool = False,
        ) -> bool:
            """Towards the target along a straight line; False, at the last solution
            reached, if the step falls below ``ds_min``. Rule R44 turns at a fold towards
            ``turn_to`` (the line's other end; the start by default), following the
            solution curve by arclength; ``backward``: this run goes against the
            route, so reaching its end means the curve does not lead on (False)."""
            le0, off_start = state.le, state.off.copy()
            frac, ds = 0.0, 0.25
            prev = None                    # (frac, v, structure) of the solution before
            prev2 = None                   # Rule R48: the solution before prev
            memory = LegMemory()           # the leg's own state for path rules (R46)
            leg_dir = (target_le - le0, np.asarray(target_off, dtype=float) - off_start)
            state.leg_dir = leg_dir
            while frac < 1.0:
                if (state.solves > max_solves or ds < ds_min
                        or time.perf_counter() > deadline or stalled()):
                    self.diagnostics.step("stalled" if ds < ds_min else "out of budget")
                    return False
                f = min(frac + ds, 1.0)
                le = le0 + f * (target_le - le0)
                off = off_start + f * (target_off - off_start)
                sh0, v0 = state.shoot, state.v
                arcs, values = self._arcs_of(sh0, v0)
                ctx = StepContext(self, frac, f, ds, ds_min, v0, arcs, prev, prev2,
                                  moves_weight=target_le != le0, memory=memory, sh0=sh0,
                                  leg=(le0, off_start, target_le, target_off), path_tol=path_tol,
                                  state=state, solve_structure=solve_structure, settle=settle, ended=ended)
                memory.pred_order = None
                guesses = [g for got in self.pipelines.predict.collect(ctx) for g in got]    # hook: predict
                pred_order = memory.pred_order           # R95's, on its guess
                done = None
                outcome, attempt = "no guess", None
                # Below the floor, and within three halvings of the leg's ds_min, a
                # step is solved as without the rule (the fallback solver included).
                # Rule R96 steers with R95's order down to three halvings of ds_min.
                kantorovich = getattr(self, "kantorovich_steps", False) and pred_order
                floor = (8 * ds_min if kantorovich
                         else max(self.contraction_floor, 8 * ds_min)
                         if getattr(self, "contraction_steps", False) else np.inf)
                steered = f - frac > floor
                theta_far, theta_done = None, None
                for gi, g in enumerate(guesses):
                    order = 2 if len(guesses) > 1 and gi == 0 else 1
                    if gi == 0 and pred_order:
                        order = pred_order
                    base = g[:sh0.n_base] if isinstance(sh0, MultiArcShooting) else g
                    vals = self._arcs_of(sh0, g)[1] if arcs else values
                    attempt = (arcs, vals, base)
                    before = dict(self.diagnostics.evaluations)
                    state.why = None
                    try:
                        self._reject_theta = self.contraction_reject if steered else None
                        try:
                            sh, r = solve_structure(arcs, vals, base, le, off)
                        finally:
                            self._reject_theta = None
                        theta = r.contraction
                        if r.too_far:
                            theta_far = (theta, order)
                            self.diagnostics.fired("R37")
                            self._detail(f"  step to {f:.6f} (ds {ds:.1e}): too long for "
                                         f"Newton (theta {theta:.2g})")
                            outcome = "too far (R37)"
                            break          # the shorter step takes the predictor again
                        self._detail(f"  step to {f:.6f} (ds {ds:.1e}): residual "
                                     f"{r.residual_norm:.1e}; junctions "
                                     f"{self._junction_text(sh, r.v)}")
                        death = (self._order2_death(sh0, v0, sh, r.v)
                                 if r.success and getattr(self, "order2_deaths", False)
                                 and arcs else None)
                        if death is not None:
                            # Rule R50: an order-2 arc's width crossed zero inside the step.
                            # It is linear in s (Lemma E''), so the death is at the secant's
                            # zero; there the arc is the touch with jump pi_1 (Lemma Z).
                            # The touch is solved just past the death, from the solution
                            # interpolated to it.
                            i_d, th_d = death
                            fd = frac + th_d * (f - frac)
                            fd = min(fd + 0.25 * (fd - frac), f)
                            le_d = le0 + fd * (target_le - le0)
                            off_d = off_start + fd * (target_off - off_start)
                            v_d = np.asarray(v0) + th_d * (np.asarray(r.v) - np.asarray(v0))
                            arcs_d, vals_d = self._arcs_of(sh, v_d)
                            val_i = vals_d[i_d]
                            arcs_d = list(arcs_d)
                            vals_d = list(vals_d)
                            arcs_d[i_d] = ("touch", arcs_d[i_d][1])
                            vals_d[i_d] = (0.5 * (val_i[0] + val_i[1]),
                                           float(np.atleast_1d(val_i[2])[0]))
                            try:
                                sh_d, r_d = solve_structure(arcs_d, vals_d,
                                                            v_d[:sh0.n_base], le_d, off_d)
                                done_d = settle(sh_d, r_d, le_d, off_d) if r_d.success else None
                            except _FAILURES:
                                done_d = None
                            self._detail(f"    arc {i_d} dies at {frac + th_d * (f - frac):.6f}"
                                         f" (R50): touch at {fd:.6f} "
                                         + ("solved" if done_d is not None else "not solved"))
                            if done_d is not None:
                                self.diagnostics.fired("R50")
                                done, f, le, off = done_d, fd, le_d, off_d
                                ds = f - frac
                                outcome = "converged"
                                theta_done = (theta, order)
                                break
                        done = settle(sh, r, le, off) if r.success else None
                        if done is not None:
                            theta_done = (theta, order)
                        if r.success:
                            outcome = ("converged" if done is not None
                                       else f"settle failed: {state.why or 'other'}")
                        elif r.residual_norm >= 1e5:
                            new = {k_: n_ - before.get(k_, 0)
                                   for k_, n_ in self.diagnostics.evaluations.items()}
                            worst = max(new, key=lambda k_: new[k_]) if any(new.values()) else "other"
                            outcome = f"seed failed: {worst}"
                        else:
                            outcome = "not converged"
                    except _FAILURES as exc:
                        self._detail(f"  step to {f:.6f} (ds {ds:.1e}): {exc}")
                        done = None
                        outcome = f"raised: {getattr(exc, 'failure', type(exc).__name__)}"
                    if done is not None or state.why == "density negative":
                        break              # solved, or the split is inside the step
                    if (getattr(self, "one_converged", False)
                            and outcome in ("settle failed: violation too large",
                                            "settle failed: junctions crossed")):
                        # Rule R99: a guess converged and the step overshoots an event.
                        # The solution is isolated (J regular at it), so the other guesses
                        # converge to it too or not at all: the step is shortened at once.
                        self.diagnostics.fired("R99")
                        break
                self.diagnostics.step(outcome)
                located = None
                if (done is None and self.locate_births
                        and outcome == "settle failed: violation too large"):
                    exact = None
                    if getattr(self, "exact_tangents", False):
                        # The margins' exact rates at the step's start (R95's tangent).
                        dle_ = target_le - le0
                        doff_ = np.asarray(target_off, dtype=float) - off_start
                        try:
                            tan = self._exact_tangent(sh0, v0, dle_, doff_)
                            if tan is not None:
                                exact = self._margin_rates(sh0, v0, self._arcs_of(sh0, v0)[0], tan,
                                                           dle_, doff_)
                        except _FAILURES:
                            exact = None
                    located = self._birth_fraction(sh0, v0, state.overshoot, scale,
                                                   target=0.2 * self.locate_tol, exact=exact,
                                                   span=f - frac)
                if done is None:
                    ctx.f, ctx.ds, ctx.outcome, ctx.located = f, ds, outcome, located
                    ctx.theta_far, ctx.sh0 = theta_far, sh0
                    split = self.pipelines.step_failed_split.first(ctx)   # hook: R25
                    if split is not None:
                        ds = split.ds
                        continue
                if done is None and attempt is not None and self.snapshot_dir is not None:
                    cur_arcs, cur_vals = self._arcs_of(sh0, v0)
                    self.diagnostics.snapshot(self.snapshot_dir, self.snapshot_tag, outcome, {
                        "params": np.array(self.params, dtype=float), "path_tol": path_tol,
                        "frac": frac, "f": f, "ds": ds,
                        "before": {"arcs": cur_arcs, "values": cur_vals,
                                   "base": v0[:sh0.n_base] if isinstance(sh0, MultiArcShooting)
                                   else v0, "le": state.le, "off": state.off.copy()},
                        "attempt": {"arcs": attempt[0], "values": attempt[1], "base": attempt[2],
                                    "le": le, "off": np.array(off, dtype=float)}})
                if done is None:
                    # hook: step failed: rescue (ends, R17, R2, R39, R44)
                    rescue = self.pipelines.step_failed_rescue.first(ctx)
                    if isinstance(rescue, Retry):
                        ds = rescue.ds
                        continue
                    if isinstance(rescue, Turn):
                        # The curve goes on the other way: towards this line's other end,
                        # turning again at the next fold (arclength continuation).
                        other_le, other_off = turn_to if turn_to is not None else (le0, off_start)
                        return advance(other_le, other_off, on_step, ds_min,
                                       turn_to=(target_le, np.asarray(target_off, dtype=float)),
                                       backward=not backward)
                    if isinstance(rescue, Rescued):
                        state.fold = None
                        done, f, le, off = rescue.done, rescue.f, rescue.le, rescue.off
                if done is None:
                    # hook: step failed: size (R16, R37, R46, halving)
                    ctx.f, ctx.ds, ctx.located, ctx.theta_far = f, ds, located, theta_far
                    ds = self.pipelines.step_failed_size.answer(ctx)
                    continue
                prev2 = prev if prev is not None and prev[2] == arcs else None
                prev = (frac, v0, arcs)
                changed = self._arcs_of(done[0], done[1].v)[0] != arcs
                if changed:
                    # What to return to if this new structure leads nowhere.
                    new_arcs, new_values = self._arcs_of(done[0], done[1].v)
                    checkpoints.append((state.snapshot(), key(new_arcs, new_values)))
                state.shoot, state.v, state.le, state.off = done[0], done[1].v, le, off
                tight = float(np.sum(np.asarray(off, dtype=float) / scale))
                if tight < state.best_tight - 1e-9:
                    state.best_tight, state.progress_at = tight, time.perf_counter()
                if self.check_lemmas:
                    from auto_optimal_control.lemmas import check
                    try:
                        for lemma in check(done[0], done[1].v).failed():
                            self.diagnostics.oracle(lemma)
                    except _FAILURES:
                        self.diagnostics.oracle("check failed")
                if changed:
                    prev = None            # the structure changed: no secant across it
                    prev2 = None
                    state.progress_at = time.perf_counter()     # progress, for R15
                # hook: step accepted: size (R46, R37, growth)
                ctx.f, ctx.ds, ctx.changed, ctx.theta_done = f, ds, changed, theta_done
                ctx.steered = f - frac > floor
                frac, ds = f, self.pipelines.step_accepted_size.answer(ctx)
                ctx.ds, ctx.state = ds, state
                caps = []                                           # hook: R64, R97
                for rule in self.pipelines.step_accepted_cap.active(self):
                    got = rule.act(ctx)
                    if got is not None:
                        caps.append(got)
                        if rule.name is not None and rule.fires:
                            self.diagnostics.fired(rule.name)
                cap = min(caps) if caps else None
                if cap is not None:
                    ctx.memory.natural = ds         # R65: the step before the cap
                    ds = max(cap, ds_min)
                if on_step is not None and on_step():
                    return True
            if backward:
                self._detail("    R44: the curve led back to the start of the leg")
                return False
            return True

        found: list[Solved] = []

        def try_exact(depth: int = 0) -> bool:
            sh, v = state.shoot, state.v
            self._last_rejected = None
            arcs, values = self._arcs_of(sh, v)
            entries, _ = self._mas_entries(arcs, values, names=True)
            step = Step(log_eps_min + s_max - state.le if self.bang_bang else 0.0,
                        10.0 ** state.le if self.bang_bang else np.nan, np.zeros(self.nc),
                        0.0, candidates=1, structure=tuple(entries))
            steps.append(step)
            hit = self._exact_jump(entries, v, tol)
            ectx = ExactContext(self, state, sh, v, tol, depth, split_exact)
            if hit is None:
                # hook: exact rejected, its first part (R20); R21 and R32 come after the
                # verdict is said, as they always have.
                got = self.pipelines.exact_rejected.rules[0].act(ectx)
                if got is not None:
                    hit, got_arcs = got
                    if got_arcs is not None:
                        arcs = list(got_arcs)
            self._say(f"active set at eps = {step.eps:.3g}: {self._names(arcs)}, "
                      f"exact {'accepted' if hit else 'not accepted'}")
            if hit is None:
                for rule in self.pipelines.exact_rejected.rules[1:]:
                    got = rule.act(ectx)
                    if got is not None:
                        hit = got[0]
                        break
            if hit is not None:
                step.accepted = True
                found.append(hit)
                return True
            return False

        def split_exact(depth: int) -> Solved | None:
            """Rule R21: the last exact solution rejected for a rising multiplier, split
            where it rises (Lemma H, as R5), settled on the route and tried again."""
            rejected = self._last_rejected
            if rejected is None or time.perf_counter() > deadline:
                return None
            xs, xsol, why = rejected
            try:
                if why == "mu rises (Lemma H)" and self.exact_splits and self.split_rising:
                    options = self._split_rising(xs, xsol.v) or []
                elif why == "limit violated off its arcs" and self.exact_births:
                    # Rule R32: the violation the exact check sees, brought in as the
                    # route brings in any violation (births, widenings, R26). It is
                    # below what the route resolves, so the options go to the exact
                    # solve directly (order-1 touches as R20's short arcs).
                    viol = self._free_violations(xs, xsol.v, scale, floor=1e-7)
                    options = self._activate(xs, xsol.v, viol) if viol else []
                    for arcs_b, vals_b in options:
                        self.diagnostics.fired("R32")
                        tries = [(arcs_b, vals_b)]
                        if any(kind == "touch" and self.kr.CONSTRAINT_ORDERS[c] == 1
                               for kind, c in arcs_b):
                            tries = self._touches_as_arcs(
                                arcs_b, vals_b, xs.unpack(xsol.v)[3] - xs.t0)
                        for arcs_x, vals_x in tries:
                            entries_x, ev_x = self._mas_entries(arcs_x, vals_x)
                            v_x = self._smoothed(entries_x, None, state.off).pack_arcs(
                                xsol.v[:xs.n_base], ev_x)
                            hit = self._exact_jump(entries_x, v_x, tol)
                            if hit is not None:
                                return hit
                    return None
                else:
                    return None
            except _FAILURES:
                return None
            saved = state.snapshot()
            for arcs_s, vals_s in options:
                try:
                    sh, r = solve_structure(arcs_s, vals_s, xsol.v[:xs.n_base], state.le,
                                            state.off)
                except _FAILURES as exc:
                    self._detail(f"  exact split: {exc}")
                    continue
                self._detail(f"  exact split {self._mas_entries(arcs_s, vals_s, True)[0]}: "
                             f"residual {r.residual_norm:.1e}")
                # The split moves the motion: a violation it causes is brought in as it
                # is, as after any structure change (there is no step to shorten).
                done = settle(sh, r, state.le, state.off, changed=True) if r.success else None
                if done is None:
                    continue
                self.diagnostics.fired("R21")
                state.shoot, state.v = done[0], done[1].v
                if try_exact(depth + 1):
                    return found.pop()     # the caller records it
                state.restore(saved)
            return None

        def out_of_budget() -> bool:
            return state.solves > max_solves or time.perf_counter() > deadline or stalled()

        def anneal() -> bool:
            """The vector of offsets to zero: together, then one by one, then back up."""
            backtracks = 0
            if self.offset_order == "sequential":
                # Rule R13: the limits come in one at a time, the one the free motion
                # breaks most first. A limit that slows the motion is then tight before
                # the ones whose holdable set shrinks with speed are born (Lemma I'), so
                # their births happen off the edge, as on the true path.
                excess = np.maximum(peaks0, 0.0) / scale
                for c in np.argsort(-excess):
                    if excess[c] <= 0 or out_of_budget():
                        continue
                    target = state.off.copy()
                    target[c] = 0.0
                    self.diagnostics.fired("R13")
                    advance(state.le, target, ds_min=1e-4)
            while True:
                # Rule R45: with a larger starting weight (R24), the weight comes down
                # together with the offsets, on the diagonal of the (log w, offsets)
                # plane, instead of after them (each point a real problem: Lemma W).
                le_leg = (le_target if getattr(self, "weight_path", "corner") == "diagonal"
                          and le_target is not None else state.le)
                if advance(le_leg, np.zeros(self.nc)):
                    return True
                if out_of_budget():
                    return False
                before = state.off.copy()
                order = np.argsort(-before / scale)
                for c in order:
                    if before[c] <= 0 or out_of_budget():
                        continue
                    target = state.off.copy()
                    target[c] = 0.0
                    advance(state.le, target, ds_min=1e-3)
                moved = np.max(np.abs(state.off - before) / scale)
                if moved > 1e-3:
                    self._detail(f"    offsets moved one by one, by up to {moved:.1e} of their scale")
                    continue
                if not checkpoints or backtracks >= self.active_set_backtracks or out_of_budget():
                    return False
                saved, structure = checkpoints.pop()
                banned.add(structure)
                backtracks += 1
                state.restore(saved)
                self._detail(f"    backing up: ruling out {structure}")

        self._say(f"active set: tightening the limits from offsets {np.round(off0, 6)}")
        if not anneal():
            self._say("active set: tightening stalled")
            return None
        if le_target is not None and state.le != le_target:
            # Rule R24: the limits are in at the larger weight; walk it down to its value
            # with the structure following, and solve the exact problem there.
            self._say(f"active set: secondary weight from {10.0 ** state.le:.3g} "
                      f"to {self.weight_value:.3g}")
            if not advance(le_target, np.zeros(self.nc), ds_min=1e-4):
                gap = state.le - le_target
                if not (getattr(self, "walk_exact", False) and gap < self.walk_exact_gap):
                    self._say("active set: lowering the secondary weight stalled")
                    return None
                # Rule R47 (Lemma W (1)): the walk stalled close to the policy's weight;
                # the exact problem there is the same family's, so its Newton solve is
                # tried from the walk's last solution, and acceptance judges it.
                self.diagnostics.fired("R47")
                self._say(f"active set: the walk stalled {gap:.2f} decades above the weight; "
                          f"the exact solve from there")
            state.le = le_target
        if try_exact():
            return found[0]
        converted = self._end_structure(state.shoot, state.v)
        if converted is not None:
            try:
                sh, r = solve_structure(*converted, state.v[:state.shoot.n_base], state.le,
                                        state.off)
            except _FAILURES as exc:
                self._detail(f"  arcs run out to the ends: {exc}")
            else:
                self._detail(f"  arcs run out to the ends: residual {r.residual_norm:.1e}")
                if r.success:
                    state.shoot, state.v = sh, r.v
                    if try_exact():
                        return found[0]
        if not self.bang_bang:
            return None
        if advance(log_eps_min, np.zeros(self.nc), on_step=try_exact) and found:
            return found[0]
        return found[0] if found else None

    def _junction_text(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
        if isinstance(shoot, MultiArcShooting) and shoot._nested:
            return " ".join(f"{ev}:{self.kr.CONSTRAINT_NAMES[shoot.arcs[i][1]]}"
                            for ev, i in shoot.events) + " | " + self._junction_text_plain(shoot, v)
        return self._junction_text_plain(shoot, v)

    def _junction_text_plain(self, shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
        arcs, values = self._arcs_of(shoot, v)
        return " ".join(f"{self.kr.CONSTRAINT_NAMES[c]}@" + (
            f"{val[0]:.5f}" if kind == "touch" else f"[{val[0]:.5f},{val[1]:.5f}]")
            for (kind, c), val in zip(arcs, values, strict=True)) or "-"

    def _names(self, arcs: Sequence[tuple[str, int]]) -> str:
        return ", ".join(f"{kind} {self.kr.CONSTRAINT_NAMES[c]}" for kind, c in arcs) or "free"

    # -- the whole solve --------------------------------------------------------

    def solve(
        self,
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
        """
        params = np.asarray(params, dtype=float).reshape(-1)
        if len(params) != len(self.stated.params):
            raise ValueError(f"expected {len(self.stated.params)} parameters "
                             f"{[str(p) for p in self.stated.params]}, got {len(params)}")
        self.diagnostics = Diagnostics()
        self._ties = set()                 # R39's hand-overs belong to one solve
        self._crossed = set()               # R101's evidence and decisions, too
        self._meetings_decided = set()
        sink, SingleShooting.sink = SingleShooting.sink, self.diagnostics.evaluations
        deadline = SingleShooting.deadline
        budget = self.active_set_seconds
        if self.solve_seconds is not None:
            self._solve_end = time.perf_counter() + self.solve_seconds
            self.active_set_seconds = min(budget, self.solve_seconds)
            # Every propagation fails past the budget, so one long draw or root-find
            # cannot carry the solve far beyond it (a 300 s cap ran to 551 s).
            SingleShooting.deadline = self._solve_end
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
            SingleShooting.sink = sink
            SingleShooting.deadline = deadline
            self.active_set_seconds = budget
            self._solve_end = None
        r.policy = self.policy_text
        r.diagnostics = self.diagnostics.summary()
        return r

    @property
    def certificates(self) -> "Certificates":
        """The certificates of the problem solved (:func:`~auto_optimal_control.certificates.certify`)."""
        if self._certificates is None:
            from auto_optimal_control.certificates import certify
            self._certificates = certify(self.problem)
        return self._certificates

    def _reversed_params(self, params: ArrayLike) -> NDArray[np.float64] | None:
        """The parameters of the reversed problem (rule R4), or None if the ends do not
        map to parameters: each end value must be a number or a parameter symbol."""
        c = self.certificates.time_reversible
        if not c:
            return None
        p = self.problem
        state_signs = c.detail.state_signs
        if state_signs is None:
            return None
        signs = dict(zip(p.states, state_signs, strict=True))
        index: dict[sp.Basic, int] = {s: i for i, s in enumerate(p.params)}
        final: dict[sp.Symbol, sp.Expr] = {}
        for e in p.terminal_constraints:
            for s in p.states:
                rest = sp.expand(s - e)
                if not (rest.free_symbols & set(p.states)):
                    final[s] = rest
        given = np.array(params, dtype=float).reshape(-1)
        out = given.copy()
        for s in p.states:
            if s not in p.initial_state or s not in final:
                return None
            e0, ef = sp.sympify(p.initial_state[s]), sp.sympify(final[s])
            r = signs[s]
            if e0.is_number and ef.is_number:
                if not (float(r * ef) == float(e0) and float(r * e0) == float(ef)):
                    return None
            elif e0 in index and ef in index:
                out[index[e0]], out[index[ef]] = r * given[index[ef]], r * given[index[e0]]
            else:
                return None
        return out

    @staticmethod
    def _reflected(
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        duration: float,
        limit_map: Sequence[int | None],
    ) -> tuple[list[tuple[str, int]], list[tuple[float | NDArray[np.float64], ...]]]:
        """Rule R4's map of a structure under ``t -> T - t`` (Lemmas F, F2).

        Each limit goes to its image, junction times reflect, and an arc's entry and
        exit swap. A jump is a functional of the arc's multiplier measure ``eta``:
        - order 1: ``pi`` is its mass, which reflection keeps (F);
        - order 2: ``(pi_1, pi_2)`` is its mass and its first moment about the entry,
          ``int (tau - t_in) d eta``. Reflection keeps the mass; the moment about the
          new entry is ``pi_1 (t_out - t_in) - pi_2`` (F2);
        - a touch: its atom, which reflection keeps.
        Returns ``(arcs, values)`` of the reflected structure; a ValueError if a limit has
        no image."""
        f_arcs: list[tuple[str, int]] = []
        f_vals: list[tuple[float | NDArray[np.float64], ...]] = []
        for (kind, cc), val in zip(arcs, values, strict=True):
            image = limit_map[cc]
            if image is None:
                raise ValueError(f"limit {cc} has no image under the reversal")
            f_arcs.append((kind, image))
            if kind == "boundary":
                a_, b_, pi_ = val
                a, b = float(a_), float(b_)
                pi = np.atleast_1d(np.asarray(pi_, dtype=float)).copy()
                if pi.size == 2 and np.isfinite(a) and np.isfinite(b):
                    pi = np.array([pi[0], pi[0] * (b - a) - pi[1]])
                f_vals.append((duration - b, duration - a, pi))
            else:
                f_vals.append((duration - val[0], *val[1:]))
        return f_arcs, f_vals

    def _through_reversal(
        self,
        params: ArrayLike,
        costates: Costates,
        final_time: FinalTime | None,
        **options: Unpack[SolveOptions],
    ) -> HomotopyResult | None:
        """Rule R4 (Lemma F): solve the reversed problem and map its extremal back exactly.

        The reversed extremal's junction times reflect (t -> T - t), each arc keeps
        its jump and moves to the limit reversal maps it to, and the costates map
        as lambda(0) = -R lambda~(T); the exact problem is then solved from there."""
        if self.bang_bang:
            return None
        rev = self._reversed_params(params)
        if rev is None:
            return None
        self._say("reversal: solving the reversed problem (rule R4)")
        rr = self._solve(rev, costates, final_time, **options)
        if not isinstance(rr, HomotopySuccess):
            self._say("reversal: the reversed problem was not solved either")
            return None
        c = self.certificates.time_reversible
        signs = np.array(c.detail.state_signs, dtype=float)
        limit_map = c.detail.limit_map
        if limit_map is None:
            self._say("reversal: the certificate maps no limits")
            return None
        sh, v = rr.shooting, rr.solution.v
        n = sh.kernels.N_STATES
        segs = sh._evaluate(np.asarray(v, dtype=float), jac=False)[2] if isinstance(sh, MultiArcShooting) \
            else None
        if segs is not None:
            z_t = segs[-1][-1].z
        else:
            x0, lam0, _, tf_ = sh.unpack(v)
            z_t = sh.kernels.propagate(sh.t0, np.concatenate([x0, lam0]), tf_, sh.params,
                                       rtol=self.options.rtol, atol=self.options.atol).z
        duration = rr.solution.tf
        lam0 = -signs * z_t[n:]
        arcs, values = self._arcs_of(sh, v)
        try:
            f_arcs, f_vals = self._reflected(arcs, values, duration, limit_map)
        except ValueError as exc:
            self._say(f"reversal: {exc}")
            return None
        self.params = np.asarray(params, dtype=float)
        kx, px = self.exact_kernels, self.exact_params()
        entries, f_vals = self._mas_entries(f_arcs, f_vals)
        if entries:
            shoot = self._multi_arc(kx, px, entries, max_nfev=self.attempt_nfev, open_end=True,
                                     rtol=self.options.rtol, atol=self.options.atol)
            base = shoot.pack(lam0, None, duration if kx.FREE_FINAL_TIME else None)
            guess = shoot.pack_arcs(base, f_vals)
        else:
            shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
            guess = shoot.pack(lam0, None, duration if kx.FREE_FINAL_TIME else None)
        if kx.N_MULTIPLIERS:
            # The terminal multipliers enter linearly: fit them. A mapped extremal that does
            # not propagate forward has nothing to fit; the exact solve judges it as it is.
            try:
                rv, jv = shoot.residual_jacobian(guess)
                cols = slice(shoot.n_free + n, shoot.n_free + n + kx.N_MULTIPLIERS)
                guess[cols] += np.linalg.lstsq(jv[:, cols], -rv, rcond=None)[0]
            except _FAILURES as exc:
                self._say(f"reversal: the mapped extremal does not propagate ({exc})")
        hit = self._exact_jump(entries, guess, _scaled(options.get("tol", 1e-10), guess))
        if hit is None:
            self._say("reversal: the mapped extremal was not accepted")
            return None
        cost, xs, xsol = hit
        return HomotopySuccess(
            solution=xsol,
            shooting=xs,
            arcs=self._entries(xs),
            objective=cost, params=xs.params,
            steps=rr.steps,
            tries=rr.tries,
            message=f"exact through the reversed problem (rule R4); {rr.message}",
        )

    def _lexicographic(
        self,
        params: ArrayLike,
        costates: Costates,
        final_time: FinalTime | None,
        **options: Unpack[SolveOptions],
    ) -> HomotopyResult:
        """Each component's minimum time, then minimum effort at ``(1 + delta) T*``."""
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

    def _solve(
        self,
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
        kr = self.kr
        eps_start = [eps0, 10 * eps0, 0.1 * eps0] if self.bang_bang else [None]
        zero = np.zeros(self.nc)
        sol, tries = None, 0
        shoot: SingleShooting | None = None
        if kr.FREE_FINAL_TIME and not self.bang_bang:
            shoot = SingleShooting(kr, self.regularized_params(None, zero),
                                   rtol=self.options.rtol, atol=self.options.atol)
            # With the penalties off the limits do not enter, so their values can change.
            key = tuple(params[self._free_arc_params()])
            if key != self._seed_key:
                self._seed_key = key
                self._seed = self._separate_seed(shoot, final_time, tol)
            seed_v = self._seed
            smoothed = None if seed_v is None else self._smoothed([], None, zero)
            if seed_v is not None and isinstance(smoothed, SingleShooting):   # no arcs: single
                # To the path's accuracy: the exact solve at the end polishes it.
                shoot = smoothed
                shoot.max_nfev = self.attempt_nfev
                candidate = shoot.solve(seed_v, tol=max(tol, 1e-6), budget=_budget("hybr", 80))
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
        if sol is None or not sol.success or shoot is None:
            return HomotopyFailure(
                last=None if sol is None else Regularized(sol, None),
                steps=[],
                tries=tries,
                message="no random draw solved the regularized problem",
            )
        self._say(f"regularized solve after {tries} draws, eps = {eps0}")

        # Step 3: continuation in phases. The penalty of a newly violated limit
        # ramps up first, with eps held (log10 rho_c from rho_ref_c 10^m_start
        # to rho_ref_c 10^m_max); then eps falls, with rho held.
        log_eps = float(np.log10(eps0)) if self.bang_bang else 0.0
        log_eps_min = log_eps - s_max
        rho_ref = np.zeros(self.nc)
        m = np.full(self.nc, -np.inf)      # log10(rho / rho_ref); -inf: penalty off
        m_start, m_max = -6.0, 4.0

        def params_at(
            le: float, mm: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], np.float64 | None, NDArray[np.float64]]:
            eps = 10.0 ** le if self.bang_bang else None
            rho = np.where(np.isfinite(mm), rho_ref * 10.0 ** mm, 0.0)
            return self.regularized_params(eps, rho), eps, rho

        def activate(shoot: SingleShooting, v: NDArray[np.float64]) -> bool | NDArray[np.bool_]:
            """Switch on the penalty of every newly violated limit (at m_start)."""
            if not self.nc:
                return False
            viol = shoot.constraint_violation(v)
            new = (viol > 1e-9) & ~np.isfinite(state.m)
            if not new.any():
                return False
            x0, lam0, _, tf = shoot.unpack(v)
            tr = kr.trajectory(shoot.t0, np.concatenate([x0, lam0]), tf, shoot.params,
                               n_points=2001, rtol=self.options.rtol, atol=self.options.atol)
            cost = abs(self._regularized_cost(shoot, v)) or 1.0
            for c in np.flatnonzero(new):
                p_mat = np.trapezoid(np.maximum(tr.g[:, c], 0.0) ** 2 / 2, tr.t)
                rho_ref[c] = cost / max(p_mat, 1e-300)
                self._say(f"limit {kr.CONSTRAINT_NAMES[c]} violated: rho_ref = {rho_ref[c]:.3g}")
            return new

        steps = []
        state = _PenaltyState(log_eps, m.copy(), sol.v, sol)
        best = None

        def record_and_attempt(
            le: float, mm: NDArray[np.float64], v: NDArray[np.float64], sol: "ShootingSolution",
        ) -> "tuple[SingleShooting, list[Solved]]":
            p, eps, rho = params_at(le, mm)
            shoot = SingleShooting(kr, p, rtol=self.options.rtol, atol=self.options.atol)
            step = Step(log_eps - le, eps if eps is not None else np.nan, rho.copy(),
                        sol.residual_norm)
            steps.append(step)
            read = self._read(shoot, v)
            accepted, tried, _ = self._attempt(read, v[:shoot.n_unknowns], n_jitter, rng, tol)
            step.candidates = tried
            self._say(f"eps = {eps}  rho = {rho}  candidates tried: {tried}, "
                      f"accepted: {len(accepted)}")
            if accepted:
                step.accepted = True
            return shoot, accepted

        def advance(
            move: Callable[[float], tuple[float, NDArray[np.float64]]], size: float,
        ) -> tuple[SingleShooting | None, float]:
            """One adaptive step along ``move(state, size) -> (le, m)``: the new
            state, or None when the step falls below its floor."""
            ds = size
            while ds >= 1e-3 and time.perf_counter() < state.deadline:
                le, mm = move(ds)
                p, _, _ = params_at(le, mm)
                nxt = SingleShooting(kr, p, rtol=self.options.rtol, atol=self.options.atol)
                v, prev = state.v, state.prev
                guesses = [v]
                if prev is not None and prev[1] > 0:
                    guesses.insert(0, v + (v - prev[0]) * ds / prev[1])
                for g in guesses:
                    try:
                        r = nxt.solve(g, tol=tol)
                    except _FAILURES:
                        continue
                    if r.success:
                        state.le, state.m, state.prev, state.v, state.sol = le, mm, (v, ds), r.v, r
                        return nxt, ds
                ds *= 0.5
            return None, ds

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
                cost, xs, xsol = hit
                return HomotopySuccess(
                    solution=xsol,
                    shooting=xs,
                    arcs=self._entries(xs),
                    objective=cost, params=xs.params,
                    steps=steps,
                    tries=tries,
                    message=f"exact after {len(steps)} steps (barrier)",
                )
            self._say("barrier route: no exact structure; trying the other routes")

        def active_route() -> HomotopyResult | None:
            # Rule R15: a portfolio of routes. Each is a valid route (Lemma D: almost every
            # draw of the offsets separates the births), and which cases a route solves
            # depends on its path; on failure the next one gets the time that is left.
            members = [Route()] + [m_ for m_ in self.portfolio
                                   if m_.weight_start is None or self._weight_route()]
            if len(members) > 1 and self.parallel_routes:
                hit = self._routes_in_parallel(members, first, eps0, s_max, steps, tol)
                if hit is None:
                    return None
                cost, xs, xsol = hit
                return HomotopySuccess(
                    solution=xsol,
                    shooting=xs,
                    arcs=self._entries(xs),
                    objective=cost, params=xs.params,
                    steps=steps,
                    tries=tries,
                    message=f"exact after {len(steps)} steps (active set)",
                )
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
            cost, xs, xsol = hit
            return HomotopySuccess(
                solution=xsol,
                shooting=xs,
                arcs=self._entries(xs),
                objective=cost, params=xs.params,
                steps=steps,
                tries=tries,
                message=f"exact after {len(steps)} steps (active set)",
            )

        if active_first:
            out = active_route()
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
        state.deadline = time.perf_counter() + self.penalty_seconds
        new = activate(shoot, sol.v)
        if new is not False:
            state.m[new] = m_start
        shoot, accepted = record_and_attempt(state.le, state.m, state.v, state.sol)
        ds_rho, ds_eps = 0.5, 0.25
        done = np.zeros(self.nc, dtype=bool)
        while not accepted and len(steps) < max_steps and (
                time.perf_counter() < state.deadline):
            best = (shoot, state.sol)
            ramping = np.isfinite(state.m) & (state.m < m_max) & ~done
            if ramping.any():
                def ramp(ds: float, ramping: NDArray[np.bool_] = ramping) -> tuple[float, NDArray[np.float64]]:
                    mm = state.m.copy()
                    mm[ramping] = np.minimum(mm[ramping] + ds, m_max)
                    return state.le, mm
                nxt, ds = advance(ramp, ds_rho)
                if nxt is None:
                    # The penalty stalls: hold it where it is and go on lowering eps.
                    self._say("penalty continuation stalled")
                    done |= ramping
                    state.prev = None
                    continue
                ds_rho = min(ds * 1.5, 1.0)
            elif self.bang_bang and state.le > log_eps_min:
                def lower(ds: float) -> tuple[float, NDArray[np.float64]]:
                    return max(state.le - ds, log_eps_min), state.m
                nxt, ds = advance(lower, ds_eps)
                if nxt is None:
                    break
                ds_eps = min(ds * 1.5, 1.0)
            else:
                break
            new = activate(nxt, state.v)
            if new is not False:
                state.m[new] = m_start
                state.prev = None
            shoot, accepted = record_and_attempt(state.le, state.m, state.v,
                                                 state.sol)
        if accepted:
            cost, xs, xsol = min(accepted, key=lambda a: a[0])
            return HomotopySuccess(
                solution=xsol,
                shooting=xs,
                arcs=self._entries(xs),
                objective=cost, params=xs.params,
                steps=steps,
                tries=tries,
                message=f"exact after {len(steps)} steps",
            )
        if can_activate and not active_first:
            self._say("penalty route: no exact structure; trying the active-set route")
            out = active_route()
            if out is not None:
                return out
        shoot, sol = best if best is not None else (shoot, state.sol)
        return HomotopyFailure(
            last=Regularized(sol, shoot),
            steps=steps,
            tries=tries,
            message="no exact structure accepted before the continuation ended",
        )

    def _barrier(
        self,
        sol: "ShootingSolution",
        eps0: float | None,
        s_max: float,
        steps: list[Step],
        tol: float,
        n_jitter: int,
        rng: "Generator",
    ) -> "tuple[float, MultiArcShooting, ShootingSolution] | None":
        """The barrier route (rule R104, Lemma IP): from the unconstrained regularized
        solution ``sol`` at ``eps0``, the interior-penalty problem (:func:`barrier`) is
        followed while the limits tighten to their true values, then while the barrier
        weights and ``eps`` fall together; from each solution at the true limits the
        structure is read where the margins are small, and its candidates are solved
        exactly. Returns ``(J, shoot, sol)`` or None.

        1. **Start.** Each limit's offset starts ``BARRIER_CLEARANCE`` of its scale
           above the unconstrained solution's peak, so that solution is strictly
           interior, and its barrier weight is brought up, over ``BARRIER_RAMP``
           decades, until the barrier's cost there is ``BARRIER_START`` of the cost
           (or as far as it goes).
        2. **Tighten.** The offsets fall to zero with the barrier weights held.
        3. **Sharpen.** The barrier weights fall, and ``eps`` with them, by up to
           ``s_max`` decades.

        Each phase steps adaptively (grown by half after a success, halved after a
        failure, with a secant predictor); a step whose solution crosses a limit has
        left the barrier problem's domain and counts as a failure. The route has
        ``barrier_seconds``.
        """
        started = time.perf_counter()
        kb = self.barrier_kernels
        deadline = time.perf_counter() + self.barrier_seconds
        self._say(f"barrier: kernels in {time.perf_counter() - started:.1f} s")
        started = time.perf_counter()
        le0 = float(np.log10(eps0)) if self.bang_bang else 0.0
        zero = np.zeros(self.nc)
        shoot0 = SingleShooting(self.kr, self.regularized_params(
            eps0 if self.bang_bang else None, zero), rtol=self.options.rtol, atol=self.options.atol)
        x0, lam0, _, tf = shoot0.unpack(sol.v)
        tr = self.kr.trajectory(shoot0.t0, np.concatenate([x0, lam0]), tf, shoot0.params,
                                n_points=2001, rtol=self.options.rtol, atol=self.options.atol)
        t, g = tr.t, tr.g
        scale = np.maximum(np.maximum(g.max(axis=0) - g.min(axis=0), np.abs(g.max(axis=0))),
                           1e-12)
        off0 = np.maximum(g.max(axis=0) + BARRIER_CLEARANCE * scale, 0.0)
        cost = abs(self._regularized_cost(shoot0, sol.v)) or 1.0
        b = np.array([np.trapezoid((off0[c] - g[:, c]) ** (-float(BARRIER_POWER)), t)
                      for c in range(self.nc)])
        delta_ref = cost / np.maximum(b, 1e-300)
        path_tol = max(tol, 1e-6)

        def params_at(le: float, ld: float, s: float) -> NDArray[np.float64]:
            eps = 10.0 ** le if self.bang_bang else None
            return self.regularized_params(eps, delta_ref * 10.0 ** ld, off0 * (1.0 - s))

        def shooting_at(point: tuple[float, float, float]) -> MultiArcShooting:
            # Multiple shooting: forward in time a barrier pushes its costates toward the
            # limit (Lemma IP's remark), so a sweep from t0 alone runs into it unless its
            # costates are nearly exact; nodes bound how far each sweep runs.
            return MultiArcShooting(kb, params_at(*point), (), nodes=BARRIER_NODES,
                                    max_nfev=self.attempt_nfev, rtol=self.options.rtol, atol=self.options.atol)

        def solve_at(
            point: tuple[float, float, float], guesses: Sequence[NDArray[np.float64]],
        ) -> "tuple[MultiArcShooting, ShootingSolution] | None":
            sh = shooting_at(point)
            for guess in guesses:
                try:
                    r = sh.solve(guess, tol=path_tol)
                except _FAILURES as e:
                    self._detail(f"    barrier at {point}: {type(e).__name__}: {e}")
                    continue
                if not r.success:
                    self._detail(f"    barrier at {point}: residual {r.residual_norm:.3g}, "
                                 f"failures {sh.failures}")
                    continue
                crossed = sh.constraint_violation(r.v)
                if (crossed > 0).any():
                    self._detail(f"    barrier at {point}: crosses by {crossed}")
                    continue
                return sh, r
            return None

        # The unconstrained answer, with the node values its trajectory takes.
        lo = float(np.log10(BARRIER_START)) - BARRIER_RAMP
        ms = shooting_at((le0, lo, 0.0))
        duration0 = tr.t[0]
        times = [duration0 + j / BARRIER_NODES * (tf - duration0) for j in range(1, BARRIER_NODES)]
        z_nodes = np.array([[np.interp(tj, tr.t, tr.z[:, i])
                             for i in range(tr.z.shape[1])] for tj in times])
        v_start = ms.with_nodes(ms.pack_arcs(sol.v, []), z_nodes)
        state = _BarrierState(v_start)
        hits = []

        def attempt(sh: MultiArcShooting, r: "ShootingSolution", point: tuple[float, float, float]) -> bool:
            le, ld, _s = point
            eps = 10.0 ** le if self.bang_bang else np.nan
            step = Step(le0 - le, eps, delta_ref * 10.0 ** ld, r.residual_norm)
            steps.append(step)
            read = self._read(sh, r.v, barrier_scale=scale)
            accepted, tried, _ = self._attempt(read, r.v[:sh.n_base], n_jitter, rng, tol)
            step.candidates = tried
            on = [kb.CONSTRAINT_NAMES[c] for c, sp_ in enumerate(read.violated) if sp_]
            self._say(f"  barrier {time.perf_counter() - started:5.1f} s: eps = {eps:.3g}  "
                      f"delta x {10.0 ** ld:.3g}  limits on: "
                      f"{', '.join(on) or 'none'}  candidates tried: {tried}, "
                      f"accepted: {len(accepted)}")
            if accepted:
                step.accepted = True
                hits.extend(accepted)
            return bool(accepted)

        def walk(
            path: Callable[[float], tuple[float, float, float]],
            ds: float,
            ds_min: float,
            on_step: "Callable[[MultiArcShooting, ShootingSolution, tuple[float, float, float]], bool] | None" = None,
        ) -> bool:
            """Follow ``path(sigma)`` from 0 to 1: True at its end (or when ``on_step``
            says so), False when a step falls below ``ds_min`` or time runs out."""
            sigma, state.prev = 0.0, None
            while sigma < 1.0:
                if time.perf_counter() > deadline:
                    return False
                d = min(ds, 1.0 - sigma)
                v, prev = state.v, state.prev
                guesses = [v]
                if prev is not None:
                    guesses.insert(0, v + (v - prev[0]) * d / prev[1])
                got = solve_at(path(sigma + d), guesses)
                if got is None:
                    ds = d / 2
                    if ds < ds_min:
                        return False
                    continue
                sh, r = got
                state.prev, state.v = (v, d), r.v
                sigma += d
                ds = min(d * 1.5, 0.5)
                if on_step is not None and on_step(sh, r, path(sigma)):
                    return True
            return True

        # 1. Start: the barrier problem at the loose offsets, from the unconstrained
        # answer, with the barrier weights brought up from where they hardly act.
        got = solve_at((le0, lo, 0.0), [state.v])
        if got is None:
            self._say("barrier: no solve at the start")
            return None
        state.v = got[1].v
        reached = [lo]

        def ramped(sh_: MultiArcShooting, r_: "ShootingSolution", point: tuple[float, float, float]) -> bool:
            reached[0] = point[1]
            return False

        walk(lambda s_: (le0, lo + s_ * BARRIER_RAMP, 0.0), 0.25, 1e-3, ramped)
        ld0 = reached[0]
        self._say(f"barrier {time.perf_counter() - started:.1f} s: offsets from "
                  f"{np.round(off0 / scale, 3)} of their scales, "
                  f"delta {10.0 ** ld0:.3g} of the cost there")
        # 2. Tighten the limits to their true values.
        if not walk(lambda s_: (le0, ld0, s_), 0.25, 1e-4):
            self._say("barrier: the offsets stalled")
            return None
        point = (le0, ld0, 1.0)
        sh = shooting_at(point)
        r = sh.solve(state.v, tol=path_tol)
        if r.success and attempt(sh, r, point):
            return min(hits, key=lambda a: a[0])
        # 3. Sharpen: the barrier weights fall, and eps with them.
        dec = float(s_max)
        walk(lambda s_: (le0 - s_ * dec if self.bang_bang else le0, ld0 - s_ * dec, 1.0),
             0.5 / dec, 1e-3 / dec, attempt)
        if hits:
            return min(hits, key=lambda a: a[0])
        return None

    def _first_eps(self, params: ArrayLike) -> float:
        """The first smoothing weight: 1, or less where a bang-bang control's own cost asks.

        A control ``u`` in ``[lo, hi]`` whose running cost has a term ``a u`` is, with
        the costates at zero, held at ``mid - a half^2 / eps`` by the smoothing
        (:func:`regularize`). Far above ``|a| half`` that is ``mid`` whatever the
        costates, so the regularized problem barely sees its cost: when holding ``u``
        at ``mid`` already meets the ends, the costates shrink to zero and the
        extremal is degenerate. The continuation stalled there for every
        minimum-fuel transfer of the orbit census whose time to spare let a
        constant throttle reach the target (Observation O14). From
        ``FIRST_EPS_FRACTION |a| half``, ``u`` at zero costates is past its bound and
        the ends must be met through the costates. ``a`` is taken at the parameters
        and the initial state; a control without such a term leaves 1."""
        cost = self.problem.running_cost
        values: dict[sp.Basic, sp.Basic | complex] = {
            s: float(x) for s, x in zip(self.problem.params, np.asarray(params, dtype=float).reshape(-1), strict=True)}
        values.update({s: substitute(sp.sympify(e), values)
                       for s, e in self.problem.initial_state.items()})
        values[self.problem.time] = substitute(sp.sympify(self.problem.initial_time), values)
        boxes = {cs.control: cs for cs in self.problem.control_sets if isinstance(cs, Box)}
        eps = 1.0
        for u in self.bang_bang:
            a = sp.diff(cost, u)
            if a == 0 or u in a.free_symbols:
                continue
            half = (boxes[u].upper - boxes[u].lower) / 2
            try:
                scale = abs(float(substitute(a * half, values)))
            except (TypeError, ValueError):
                continue
            if np.isfinite(scale) and scale > 0:
                eps = min(eps, FIRST_EPS_FRACTION * scale)
        return eps

    def _from_neighbour(
        self, start: HomotopyResult | None, params: ArrayLike, tol: float, min_step: float | None = None,
    ) -> HomotopySuccess | None:
        """The exact extremal at ``params`` continued from ``start``, an exact
        :class:`HomotopyResult` of this problem at other parameters, or None.

        The parameters move on the segment from ``start.params``' own (the problem's
        part of them) to ``params``, the structure ``start.arcs`` held. Each step is an
        exact solve from the last answer, its length halved on failure down to
        ``min_step`` and grown after a success. The end is judged by :meth:`_verdict`.
        A neighbour on a ladder (a thrust above, the same transfer without J2) is
        within a few steps; one whose structure differs fails, and the solve goes on
        from the costate draws."""
        if min_step is None:
            min_step = self.neighbour_min_step
        if not isinstance(start, HomotopySuccess):
            return None
        n_own = len(self.problem.params)
        p0 = np.asarray(start.params, dtype=float)[:n_own]
        p1 = np.asarray(params, dtype=float).reshape(-1)
        if p0.shape != p1.shape:
            return None
        kx = self.exact_kernels
        arcs = list(start.arcs or ())
        v = np.asarray(start.solution.v, dtype=float).copy()
        method = "lm" if kx.N_SWITCHING else "hybr"
        sigma, ds, steps = 0.0, 1.0, 0
        prev: tuple[float, NDArray[np.float64]] | None = None
        began = time.perf_counter()

        def shooting_at(s: float) -> MultiArcShooting | SingleShooting:
            self.params = (1 - s) * p0 + s * p1
            px = self.exact_params()
            if arcs:
                return self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev,
                                       rtol=self.options.rtol, atol=self.options.atol)
            return SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)

        # Rule R100: the exact tangent in the parameters at an answer of one arc. The
        # kernels' parameters are affine in the problem's, so their rate is constant.
        exact = getattr(self, "neighbour_tangents", False) and not arcs
        dq = np.zeros(0)
        if exact:
            self.params = p0
            q0 = np.asarray(self.exact_params(), dtype=float)
            self.params = p1
            dq = np.asarray(self.exact_params(), dtype=float) - q0

        def tangent_at(s: float, w: NDArray[np.float64]) -> NDArray[np.float64] | None:
            try:
                _, j_, r_p = shooting_at(s).parameter_jacobian(w)
                t_ = -np.linalg.solve(j_, r_p @ dq)
            except (np.linalg.LinAlgError, *_FAILURES):
                return None
            return t_ if np.all(np.isfinite(t_)) else None

        # The first tangent only when the first guess fails: most neighbours are one step
        # from the last answer, and a tangent costs an integration with Phi and Psi.
        tan: NDArray[np.float64] | None = None
        tan_prev: NDArray[np.float64] | None = None
        # The solution's shooting and answer at the last parameters reached.
        last: tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None = None

        try:
            while sigma < 1.0:
                if self._solve_end is not None and time.perf_counter() > self._solve_end:
                    return None
                s = min(1.0, sigma + ds)
                # The secant through the last two answers predicts the next one: down a
                # ladder of thrust the revolutions, and with them the final time and the
                # costates, grow by much more than Newton's radius at one step.
                # A guess, or R100's exact one ("exact" with None: its tangent is still
                # to be taken).
                guesses: list[NDArray[np.float64] | tuple[str, NDArray[np.float64] | None]] = (
                    [v] if prev is None else [v + (v - prev[1]) * (s - sigma) / (sigma - prev[0])])
                if exact:
                    # R100: the cubic Hermite through the last two answers and their exact
                    # tangents (O(h^4)), or the Euler step from the first (O(h^2)); the
                    # tangent at the start is taken (lazily) after the last answer fails.
                    if prev is not None and tan_prev is not None and tan is not None:
                        guesses.insert(0, ("exact", _hermite(prev[0], prev[1], tan_prev, sigma,
                                                             v, tan, s)))
                    elif tan is not None:
                        guesses.insert(0, ("exact", v + (s - sigma) * tan))
                    else:
                        guesses.append(("exact", None))
                if prev is not None and kx.N_SWITCHING:
                    # A switch pair born or dying inside the step bends the path: the
                    # secant through answers with other switching misleads, the last
                    # answer does not (Observation O15).
                    guesses.append(v)
                # On the way, the route's tolerance: a nearly singular burn holds a fuel
                # transfer's residual at a few 1e-9 (Observation O15); the end is exact.
                step_tol = tol if s == 1.0 else max(tol, NEIGHBOUR_PATH_TOL)
                last = None
                for guess in guesses:
                    if isinstance(guess, tuple):
                        w = guess[1]
                        if w is None:              # the Euler step, its tangent now
                            tan = tangent_at(sigma, v)
                            if tan is None:
                                continue
                            w = v + (s - sigma) * tan
                        self.diagnostics.fired("R100")
                    else:
                        w = guess
                    try:
                        sh = shooting_at(s)
                        sol = sh.solve(w, method=method, tol=_scaled(step_tol, w),
                                       budget=_budget(method, self.attempt_evaluations))
                    except _FAILURES:
                        continue
                    if sol.success:
                        last = (sh, sol)
                        break
                if last is not None:
                    sol = last[1]
                    prev = (sigma, v)
                    sigma, v, steps = s, sol.v, steps + 1
                    if exact:
                        tan_prev, tan = tan, (tangent_at(sigma, v) if sigma < 1.0 else None)
                    self._detail(f"from the neighbour: {sigma:.4f} after {steps} steps, "
                                 f"{time.perf_counter() - began:.1f} s")
                    ds = min(2 * ds, 1.0)
                    continue
                # Half the step tried, not of ds: a doubled ds clipped at the end would
                # halve to the same end, and the same failing solve would run again.
                ds = (s - sigma) / 2
                if ds < min_step:
                    self._say(f"from the neighbour: stalled at {sigma:.3f}")
                    return None
            self.params = p1
            if last is None:
                return None
            sh, sol = last
            if not self._accept(sh, sol, _scaled(tol, v)):
                return None
            cost = self.objective(sh, sol.v)
        except _FAILURES:
            return None
        finally:
            self.params = p1
        self._say(f"from the neighbour in {steps} steps")
        return HomotopySuccess(
            solution=sol,
            shooting=sh,
            arcs=tuple(arcs),
            objective=cost, params=sh.params,
            steps=[Step(1.0, np.nan, np.zeros(0), sol.residual_norm)],
            tries=0,
            message=f"exact from a neighbour in {steps} steps",
        )

    def _regularized_cost(self, shoot: SingleShooting, v: NDArray[np.float64]) -> float:
        x0, lam0, _, tf = shoot.unpack(v)
        r = shoot.kernels.propagate(shoot.t0, np.concatenate([x0, lam0]), tf, shoot.params,
                                    cost=True, rtol=self.options.rtol, atol=self.options.atol)
        xf = r.z[:shoot.kernels.N_STATES]
        return running_cost([r]) + float(self._terminal(tf, list(xf), list(self.params)))

    @staticmethod
    def _entries(shoot: MultiArcShooting | SingleShooting) -> "tuple[NamedEntry, ...]":
        """The structure as MultiArcShooting would be given it."""
        if not isinstance(shoot, MultiArcShooting):
            return ()
        k = shoot.kernels
        if not shoot._legacy and shoot._nested:
            nested: list[NamedEntry] = []
            for ev, i in shoot.events:
                kind, c, _ = shoot.arcs[i]
                nested.append(({"in": "enter", "out": "exit"}.get(ev, ev), k.CONSTRAINT_NAMES[c]))
            return tuple(nested)
        out: list[NamedEntry] = []
        for (kind, c, _), extra in zip(shoot.arcs, shoot.held_sides, strict=True):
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


def _hermite(
    s0: float, v0: NDArray[np.float64], t0: NDArray[np.float64], s1: float, v1: NDArray[np.float64],
    t1: NDArray[np.float64], s: float,
) -> NDArray[np.float64]:
    """The cubic Hermite through ``(s0, v0)`` and ``(s1, v1)`` with tangents ``t0``, ``t1``,
    at ``s`` (beyond ``s1``: an extrapolation, with error O(h^4))."""
    hh = s1 - s0
    tau = (s - s0) / hh
    h00, h10 = 2 * tau ** 3 - 3 * tau ** 2 + 1, tau ** 3 - 2 * tau ** 2 + tau
    h01, h11 = -2 * tau ** 3 + 3 * tau ** 2, tau ** 3 - tau ** 2
    return h00 * v0 + h10 * hh * t0 + h01 * v1 + h11 * hh * t1


def _vertex(t: NDArray[np.float64], g: NDArray[np.float64]) -> float:
    """The time of the vertex of the parabola through three samples ``(t, g)`` (the middle
    one the largest), kept between the outer two."""
    (t0, t1, t2), (g0, g1, g2) = (float(x) for x in t), (float(x) for x in g)
    den = (t1 - t0) * (g1 - g2) - (t1 - t2) * (g1 - g0)
    if den == 0.0:
        return t1
    num = (t1 - t0) ** 2 * (g1 - g2) - (t1 - t2) ** 2 * (g1 - g0)
    return float(np.clip(t1 - 0.5 * num / den, t0, t2))


def _newton(
    system: Callable[[NDArray[np.float64], bool], "Equations"],
    guess: ArrayLike,
    tol: float,
    steps: int = 10,
    accept: float = 0.0,
) -> NDArray[np.float64] | None:
    """Damped Newton on ``system(v, with_jacobian)``: the root, or None.

    The step length is tried on residuals alone, and the Jacobian found where it lands.
    A caller that only needs a guess can pass ``accept``: the residual at which a stalled
    iteration still counts, since the noise of a loose integration can sit above ``tol``.
    """
    v = np.asarray(guess, dtype=float)
    try:
        res = system(v, False)
    except _FAILURES:
        return None
    best = float(np.linalg.norm(res))
    for _ in range(steps):
        if best < tol:
            return v
        try:
            _, jac = system(v, True)
            delta = np.linalg.lstsq(jac, res, rcond=None)[0]
        except (*_FAILURES, np.linalg.LinAlgError):
            return None
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            w = v - scale * delta
            try:
                rw = system(w, False)
            except _FAILURES:
                continue
            if np.linalg.norm(rw) < best:
                v, res, best = w, rw, float(np.linalg.norm(rw))
                break
        else:
            return v if best < accept else None
    return v if best < max(tol, accept) else None


def _draw(
    spec: tuple[ArrayLike, ArrayLike] | Sampler, rng: "Generator",
) -> float | NDArray[np.float64]:
    """One sample of a distribution: a function of ``rng``, or ``(low, high)``."""
    if callable(spec):
        return spec(rng)
    lo, hi = (np.asarray(b, dtype=float) for b in spec)
    return rng.uniform(lo, hi)


def _scaled(tol: float, v: NDArray[np.float64]) -> float:
    """``tol`` relative to the size of the unknowns (absolute while they are below 1):
    costates in the thousands cannot be resolved to 1e-10 absolutely."""
    return tol * max(1.0, float(np.abs(np.asarray(v, dtype=float)).max(initial=0.0)))


def _budget(method: str, n: int) -> RootBudget:
    """MINPACK's stopping rules with an evaluation budget."""
    if method == "lm":
        return LmBudget(maxiter=int(n))
    return HybrBudget(maxfev=int(n))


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
    """:meth:`Homotopy.solve` in one call: see :class:`Homotopy` and the module docs."""
    return Homotopy(problem, cache_dir=cache_dir, verbose=verbose, policy=policy).solve(
        params, costates, final_time, **options)
