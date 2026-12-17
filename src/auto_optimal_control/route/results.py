"""What the solver returns, and the records its routes pass around."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeVar

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, ArcValues, NamedEntry, Sampler, Shooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.diagnostics import DiagnosticsSummary

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import ShootingSolution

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
#: An exact solution that was turned down: the shooting problem, the solution and why.
Rejected = tuple[MultiArcShooting | SingleShooting, "ShootingSolution", str]
#: A structure as given (its arcs and values) and its solve.
Speculated = tuple[
    tuple[Sequence[tuple[str, int]], Sequence[Sequence[float | NDArray[np.float64]]]],
    MultiArcShooting | SingleShooting,
    "ShootingSolution",
]
#: Either kind of shooting, kept through a method that copies one.
ShootingT = TypeVar("ShootingT", bound=Shooting)


def arc_id(aid: int | None) -> int:
    """A held segment's arc id (a free segment has none).

    Parameters
    ----------
    aid : int | None
        The id.

    Returns
    -------
    int
        The id.
    """
    if aid is None:
        raise ValueError("a held segment names its arc")
    return aid


def control_of(named: "int | sp.Symbol") -> sp.Symbol:
    """The control a singular arc or switch of a candidate structure names.

    Parameters
    ----------
    named : int | sp.Symbol
        The control.

    Returns
    -------
    sp.Symbol
        The control.
    """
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
    ) -> "Equations":
        """The residual, with its Jacobian on request."""
        ...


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
class PenaltyState:
    """The penalty route's last solution: ``(le, m)`` and ``(v, sol)`` there, and the
    one before (``(v, step)``) for the secant guess; ``deadline`` its time budget."""

    le: float
    m: NDArray[np.float64]
    v: NDArray[np.float64]
    sol: "ShootingSolution"
    prev: tuple[NDArray[np.float64], float] | None = None
    deadline: float = math.inf


@dataclass
class BarrierState:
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
    #: What the solve ran into (:class:`~auto_optimal_control.route.diagnostics.Diagnostics`).
    diagnostics: DiagnosticsSummary = field(default_factory=DiagnosticsSummary)

    @property
    def exact(self) -> bool:
        """True: the result is an exact extremal."""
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
        """False: no exact extremal was found."""
        return False


#: What :meth:`Homotopy.solve` returns.
HomotopyResult: TypeAlias = HomotopySuccess | HomotopyFailure


def reached(result: HomotopyResult) -> "ShootingSolution | None":
    """The exact solution of a success, or the last regularized one a failure reached
    (None if it reached none).

    Parameters
    ----------
    result : HomotopyResult
        The solve's result.

    Returns
    -------
    ShootingSolution | None
        The solution, or ``None``.
    """
    if isinstance(result, HomotopySuccess):
        return result.solution
    return None if result.last is None else result.last.solution
