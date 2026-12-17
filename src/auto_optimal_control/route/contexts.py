"""What a rule sees and answers: the route's state, a hook's context, and the verdicts."""

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.records import ArcEntry, ShootingSolution
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.homotopy import Homotopy

# -- the hooks ----------------------------------------------------------------

PREDICT = "predict"
STEP_FAILED_SIZE = "step failed: size"
STEP_ACCEPTED_SIZE = "step accepted: size"
STEP_ACCEPTED_CAP = "step accepted: cap"
HOOKS = (PREDICT, STEP_FAILED_SIZE, STEP_ACCEPTED_SIZE, STEP_ACCEPTED_CAP)
#: A leg of the route: ``(le0, off0, le1, off1)``, from its start to its target.
Leg = tuple[float, NDArray[np.float64], float, NDArray[np.float64]]


class SolveStructure(Protocol):
    """A structure's solve on the path: ``(arcs, values, base, le, off) -> (shoot, sol)``."""

    def __call__(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        base: NDArray[np.float64],
        le: float,
        off: NDArray[np.float64],
        /,
    ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution]":
        """Solve the structure ``(arcs, values)`` from ``base`` at ``(le, off)``."""
        ...


#: An exact solve that was accepted: ``(J, shoot, sol)``.
ExactHit: TypeAlias = "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution]"


class Settle(Protocol):
    """Settle a solution at ``(le, off)``: bring in violated limits and retire dead arcs;
    ``(shoot, sol)`` or None. ``changed``: the structure was just changed."""

    def __call__(
        self,
        sh: "MultiArcShooting | SingleShooting",
        r: "ShootingSolution",
        le: float,
        off: NDArray[np.float64],
        /,
        changed: bool = False,
    ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None":
        """The consistent solution, or ``None``."""
        ...


@dataclass(frozen=True, eq=False)
class Fold:
    """A fold of Lemma X found by R44: the other order's branch to turn back on."""

    shoot: "MultiArcShooting"
    v: NDArray[np.float64]
    tangent: NDArray[np.float64]
    gap: float
    rate: float
    key: tuple[tuple[str, ...], float]


@dataclass
class LegMemory:
    """A leg's own state, kept from step to step for the rules that remember."""

    #: R95: the exact tangents ``(s, v, dv/ds)`` computed on this leg.
    tangents: list[tuple[float, NDArray[np.float64], NDArray[np.float64] | None]] = field(default_factory=list)
    pred_order: int | None = None      # R95: the order of the last prediction
    natural: float | None = None       # R65: the step before a cut or a cap
    fail_ds: float | None = None       # R46: the step that last failed
    since_fail: int = 0                # and the steps accepted since
    margins: tuple[float, NDArray[np.float64], tuple[tuple[str, int], ...]] | None = None   # R64: the last margins


@dataclass
class RouteState:
    """The active-set route's state, which its step, settle and rescue rules share:
    the last accepted solution ``(shoot, v)`` at ``(le, off)``, the solves so far, and
    what the rules leave for one another."""

    shoot: "MultiArcShooting | SingleShooting"
    v: NDArray[np.float64]
    le: float
    off: NDArray[np.float64]
    solves: int = 0
    best_tight: float = math.inf       # R15: the lowest offsets yet
    progress_at: float = 0.0           # and when they were reached
    leg_dir: tuple[float, NDArray[np.float64]] | None = None
    why: str | None = None             # the last settle's verdict
    backward: bool = False             # R44: no second fold test inside this settle
    overshoot: dict[int, float] | None = None   # V1: each limit's violation, in its scale
    split_at: float | None = None      # R25: the split's fraction of the step
    fold: Fold | None = None           # R44: the fold to turn at
    fold_count: int = 0
    folds_seen: set[tuple[tuple[str, ...], float]] = field(default_factory=set)

    def snapshot(self) -> "RouteState":
        """A copy to come back to (the arrays are replaced, never changed in place).

        Returns
        -------
        RouteState
            The copy.
        """
        return copy.copy(self)

    def restore(self, saved: "RouteState") -> None:
        """Back to ``saved``, keeping the count of solves.

        Parameters
        ----------
        saved : RouteState
            The copy to go back to.
        """
        solves = self.solves
        for f in fields(self):
            setattr(self, f.name, getattr(saved, f.name))
        self.solves = solves


#: A solution a leg passed through: ``(frac, v, structure)``.
RoutePoint = tuple[float, NDArray[np.float64], Sequence[tuple[str, int]]]


@dataclass
class StepContext:
    """What a path rule sees of a step of a leg ``s in [0, 1]``.

    ``frac`` is the last accepted point of the leg and ``f`` the step's end;
    ``ds`` the step asked for (``f - frac`` unless clipped at 1). ``prev`` and
    ``prev2`` are ``(frac, v, structure)`` of the solutions before ``v0``
    (None across a change of structure). ``memory`` is the leg's own state for
    rules that remember (R46), kept from step to step.
    """

    homotopy: "Homotopy"
    frac: float
    f: float
    ds: float
    ds_min: float
    v0: NDArray[np.float64]
    arcs: Sequence[tuple[str, int]]
    prev: RoutePoint | None = None
    prev2: RoutePoint | None = None
    moves_weight: bool = False      # the leg moves the secondary weight (R48)
    steered: bool = False           # R37 steers this step (above its floor)
    located: float | None = None    # R16: the birth's fraction of the step
    theta_far: tuple[float | None, int] | None = None  # R37: (theta, order) of a step too long
    theta_done: tuple[float | None, int] | None = None  # (theta, order) of the step that settled
    changed: bool = False           # the accepted step changed the structure
    memory: LegMemory = field(default_factory=lambda: LegMemory())
    # the leg, for the failed step's rescues
    outcome: str | None = None
    sh0: "MultiArcShooting | SingleShooting" = field(kw_only=True)
    leg: Leg = field(kw_only=True)                # (le0, off_start, target_le, target_off)
    path_tol: float = field(kw_only=True)
    state: RouteState = field(kw_only=True)
    solve_structure: SolveStructure = field(kw_only=True)
    settle: Settle = field(kw_only=True)
    ended: set[tuple[tuple[str | int, ...], ...]] = field(kw_only=True)


# -- settle: the monitors of a solved step ----------------------------------------

SETTLE_START = "settle: start"
SETTLE = "settle"


@dataclass
class Reject:
    """The step is not taken; ``why`` is the settle's verdict (``state.why``)."""

    why: str


@dataclass
class Accept:
    """The solution is consistent."""


@dataclass
class Repair:
    """Structures to try, in order; ``optional``: if none solves, the step stands."""

    options: Sequence[tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]]]
    optional: bool = False


@dataclass
class SettleContext:
    """What a settle monitor sees: the step's solution ``(sh, r)`` at ``(le, off)``,
    the route's ``state``, and the settle's own memory across its rounds."""

    homotopy: "Homotopy"
    state: RouteState
    sh: "MultiArcShooting | SingleShooting"
    r: "ShootingSolution"
    le: float
    off: NDArray[np.float64]
    changed: bool
    scale: NDArray[np.float64]
    tried_splits: "dict[tuple[ArcEntry, ...], int]"
    key: "Callable[[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]], tuple[ArcEntry, ...]]"
    history: "list[tuple[MultiArcShooting | SingleShooting, ShootingSolution]]" = field(default_factory=list)
    last: tuple[Sequence[tuple[str, int]], float] | None = None
    reorders: int = 0
    crossed: bool = False


# -- step failed: split and rescues -------------------------------------------------

STEP_FAILED_SPLIT = "step failed: split"
STEP_FAILED_RESCUE = "step failed: rescue"


@dataclass
class Retry:
    """The step again, with step ``ds``."""

    ds: float


@dataclass
class Rescued:
    """A solution elsewhere on the leg: ``done = (shoot, sol)`` at ``f`` (``le, off``)."""

    done: "tuple[MultiArcShooting | SingleShooting, ShootingSolution]"
    f: float
    le: float
    off: NDArray[np.float64]


@dataclass
class Turn:
    """Rule R44: the curve turns back at a fold (``advance`` follows it)."""


# -- exact rejected -------------------------------------------------------------------

EXACT_REJECTED = "exact rejected"


@dataclass
class ExactContext:
    """The route's last solution ``(sh, v)``, whose exact solve was rejected; ``depth``
    of R21's recursion; ``split_exact`` the route's R21/R32 step (a closure)."""

    homotopy: "Homotopy"
    state: RouteState
    sh: "MultiArcShooting | SingleShooting"
    v: NDArray[np.float64]
    tol: float
    depth: int
    split_exact: "Callable[[int], ExactHit | None]"


#: What a settle monitor answers: accept the step, reject it, or repair its structure.
Verdict = Accept | Reject | Repair
#: What a failed step's rescue answers: a solution elsewhere, a turn at a fold, or a retry.
Rescue = Rescued | Turn | Retry
