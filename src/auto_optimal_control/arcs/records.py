"""The errors, options and results of shooting, and the types its modules share."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeVar

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.kernels.kernel_types import ArcPropagation

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName
    from scipy.optimize import OptimizeResult

    from auto_optimal_control.kernels.library import Kernels

MAX_NFEV = 1000000                 # right-hand-side evaluations per propagation
#: Rule R105 (Lemma SE): the state transition matrix's tolerances tried, in turn, after
#: one that its steps cannot meet above round-off.
TANGENCY_STM_RTOLS = (1e-9, 1e-7)


class ShootingError(FloatingPointError):
    """The extremal could not be propagated from these unknowns.

    ``failure`` names the class of failure, for the solver's diagnostics:
    ``"negative_width"`` (an arc's exit before its entry), ``"riding_failed"``
    (a boundary arc's riding could not be integrated, as past the edge of the
    holdable set), ``"free_failed"``, ``"singular_failed"``, ``"bad_final_time"``,
    ``"violated"`` or ``"other"``."""

    def __init__(self, message: str = "", failure: str = "other") -> None:
        super().__init__(message)
        self.failure = failure


class EdgeReachedError(FloatingPointError):
    """A boundary arc's riding stopped being feasible at ``t_edge`` in ``[ta, tb]``:
    past it no admissible control holds the limits (the edge of the holdable set)."""

    def __init__(self, message: str, t_edge: float, ta: float, tb: float) -> None:
        super().__init__(message)
        self.failure = "riding_failed"
        self.t_edge, self.ta, self.tb = t_edge, ta, tb


#: What :meth:`SingleShooting.memoized` keeps: a trajectory, or samples per segment.
M = TypeVar("M", "ArcTrajectory", "list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]")
#: What a memoized evaluation depends on (see :meth:`SingleShooting.memo_key`).
MemoKey: TypeAlias = tuple[Hashable, ...]
#: Draws a random guess (or costates) from a generator.
Sampler: TypeAlias = Callable[[Generator], NDArray[np.float64]]
#: Watches a residual evaluation: the unknowns and the residual there.
Observer: TypeAlias = Callable[[NDArray[np.float64], NDArray[np.float64]], None]
#: An arc of a :class:`MultiArcShooting` structure as given: ``(kind, limit)`` (the
#: limit's index or name), ``(kind, control, before, after[, "joined"])`` for a singular
#: arc, ``(kind, control)`` for a switch.
ArcEntry: TypeAlias = "tuple[str, *tuple[str | int, ...]]"
#: One arc's values: ``(t_in, t_out, pi)`` on a boundary arc, ``(t_c, nu)`` at a touch,
#: ``(t_in, t_out)`` on a singular arc.
ArcValues: TypeAlias = tuple[float | NDArray[np.float64], ...]
#: One arc's values as :meth:`MultiArcShooting.unpack_arcs` gives them: :data:`ArcValues`,
#: or the lone time of a switch or a joined singular arc's exit.
UnpackedArc: TypeAlias = float | ArcValues
#: An :data:`ArcEntry` that names its limit or control (as a solve reports its structure).
NamedEntry: TypeAlias = "tuple[str, *tuple[str, ...]]"


@dataclass(frozen=True, eq=False)
class ArcTrajectory:
    """An extremal sampled on every arc by :meth:`MultiArcShooting.trajectory`.

    ``t``, ``z``, ``u``, ``g`` (every path constraint); ``arc``: on boundary arcs the
    kernels' arc id (the constraint, or ``N_CONSTRAINTS + k`` for set ``k`` of limits
    ridden at once), else -1; ``active`` (len, NC): the limits ridden at each sample;
    ``singular``: the switching function on singular arcs, else -1; ``held`` (len, NSW):
    on free arcs, the bound (1 upper, 0 lower) each control with a singular arc holds,
    else -1; ``junctions``: the arc boundaries."""

    t: NDArray[np.float64]
    z: NDArray[np.float64]
    u: NDArray[np.float64]
    g: NDArray[np.float64]
    arc: NDArray[np.int64]
    active: NDArray[np.bool_]
    singular: NDArray[np.int64]
    held: NDArray[np.int64]
    junctions: NDArray[np.float64]


#: One arc of an evaluation, as ``_evaluate`` records it: ``(kind, arc, t_start, t_end,
#: z_start, flags, propagation)``; ``kind`` None for a free arc (``flags`` its held
#: controls), ``"boundary"`` or ``"singular"``.
Segment: TypeAlias = (
    "tuple[str | None, int | None, float, float, NDArray[np.float64], dict[int, int] | None, ArcPropagation]")
#: ``(dz/dv, dt/dv)`` at a segment's start and ``dt/dv`` at its end; ``dz/dv`` None without
#: the Jacobian.
SegmentStart: TypeAlias = "tuple[NDArray[np.float64] | None, NDArray[np.float64], NDArray[np.float64]]"


@dataclass(frozen=True)
class Tolerances:
    """An integration's tolerances, as every integrator here takes them."""

    rtol: float
    atol: float


@dataclass(frozen=True)
class Integrator:
    """An integration's method and tolerances (a :class:`Tolerances`'s, and the method)."""

    rtol: float
    atol: float
    method: "MethodName" = "DOP853"


@dataclass(frozen=True)
class SwitchOptions:
    """How a free integration finds its switches (the kernels' defaults): the most it
    takes, whether a violated constraint stops it, the interior checks per step, and
    whether the constraints' own events are located."""

    max_switches: int = 10000
    terminate: bool = False
    n_interior: int = 4
    constraint_events: bool = True


@dataclass(frozen=True, eq=False)
class ArcDiagnostics:
    """:meth:`MultiArcShooting.diagnostics`: per limit, per arc and per switching function."""

    free_arc_violation: NDArray[np.float64]
    boundary_bound_violation: list[float]
    touch_nu: list[float]
    boundary_pi: list[NDArray[np.float64]]
    boundary_mu: list[tuple[float, float]]
    boundary_mu_rise: list[float]
    boundary_u: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    singular_u: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    singular_legendre: list[tuple[float, float]]
    singular_bound_violation: list[float]
    held_sign_violation: dict[int, float]


class MultiArcOptions(TypedDict, total=False):
    """The keyword options of :class:`MultiArcShooting` (its constructor's)."""

    x0: ArrayLike | None
    method: "MethodName"
    rtol: float
    atol: float
    max_nfev: int
    junctions: str
    open_end: bool
    nodes: int
    order1_touches: bool | None


class SolveScope:
    """What the solve in progress sets for every shooting in this process."""

    #: A dict that every instance's failed evaluations are also counted in (the
    #: solver sets it for the length of a solve; see ``Homotopy.diagnostics``).
    sink: dict[str, int] | None = None

    #: A ``time.perf_counter()`` value past which every propagation fails at once
    #: (``"deadline"``), so that a solve over its budget stops inside a root-finder or a
    #: continuation, not only between them (the solver sets it for the length of a
    #: solve from ``Homotopy.solve_seconds``).
    deadline: float | None = None


def arc_values(val: UnpackedArc) -> ArcValues:
    """One limit's or singular arc's values from :meth:`MultiArcShooting.unpack_arcs`
    (a switch's lone time has none).

    Parameters
    ----------
    val : UnpackedArc
        The arc's unpacked values.

    Returns
    -------
    ArcValues
        The values.
    """
    if not isinstance(val, tuple):
        raise TypeError(f"a lone time {val!r} (a switch or a joined exit) has no arc values")
    return val


@dataclass
class ShootingSolution:
    """The result of :meth:`SingleShooting.solve`.

    ``success`` means the residual norm reached the requested tolerance. A
    nonzero residual can still be a converged *local* solve; MINPACK's own
    report is in ``result``. ``max_violation`` is the largest ``max(0, g)``
    over the path constraints along the solution (0 without constraints);
    a penalized solution violates its limits slightly.
    """

    v: NDArray[np.float64]
    x0: NDArray[np.float64]
    lam0: NDArray[np.float64]
    nu: NDArray[np.float64]
    t0: float
    tf: float
    residual_norm: float
    success: bool
    nfev: int
    result: "OptimizeResult | None" = None
    max_violation: float = 0.0
    #: The chord's (:meth:`SingleShooting.solve_chord`): its first contraction, whether the
    #: step was too long for Newton, whether a fresh Jacobian failed to contract
    #: (hopeless), and the last Jacobian factored.
    contraction: float | None = None
    too_far: bool = False
    hopeless: bool = False
    jacobian: NDArray[np.float64] | None = None

    @property
    def z0(self) -> NDArray[np.float64]:
        """States and costates at the start."""
        return np.concatenate([self.x0, self.lam0])


@dataclass(frozen=True)
class HybrBudget:
    """The stopping rules of MINPACK's ``hybrd`` (``scipy.optimize.root``, method
    ``"hybr"``): the step tolerance and the evaluations allowed (0: SciPy's default)."""

    xtol: float = 1e-13
    maxfev: int = 0


@dataclass(frozen=True)
class LmBudget:
    """The stopping rules of MINPACK's ``lmder`` (method ``"lm"``): the step and residual
    tolerances and the iterations allowed (0: SciPy's default)."""

    xtol: float = 1e-14
    ftol: float = 1e-14
    maxiter: int = 0


#: A MINPACK solve's stopping rules, for its method.
RootBudget: TypeAlias = HybrBudget | LmBudget


class NewtonSystem(Protocol):
    """What the Newton-type iterations (:func:`solve_chord`, :func:`solve_newton`,
    :func:`solve_line_newton`) use of a system: its residual, its guarded evaluations
    and its result's layout. Either shooting is one, and so is a test's stand-in."""

    natural_monotonicity: bool
    chord_updates: str | None
    theta_abort: float | None

    def residual(self, v: ArrayLike) -> NDArray[np.float64]:
        """The residual at ``v``."""
        ...
    def _try(self, v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
    def safe_residual(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        """The residual at ``v``, or a large one where it cannot be evaluated."""
        ...
    def _failed(self, exc: Exception) -> None: ...
    def chord_result(self, v: NDArray[np.float64], err: float, nfev: int, tol: float = 0.0) -> ShootingSolution:
        """The result of a chord iteration that ended at ``v``."""
        ...
    def failed_start(self, v: NDArray[np.float64], nfev: int) -> ShootingSolution:
        """The result of an iteration that could not evaluate its guess."""
        ...


class Shooting(NewtonSystem, Protocol):
    """What :class:`SingleShooting` and :class:`MultiArcShooting` have in common: the base
    unknowns, the residual and its Jacobian, and the solvers. The two are separate
    classes; the functions below are written once, over this, and each binds them."""

    kernels: "Kernels"
    params: NDArray[np.float64]
    t0: float
    fixed_tf: float | None
    x0: NDArray[np.float64]
    _x0_given: bool
    free_states: NDArray[np.intp]
    n_free: int
    n_unknowns: int
    n_base: int
    failures: dict[str, int]
    fast_residuals: bool

    def residual_jacobian(self, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The residual at ``v`` and its exact Jacobian."""
        ...
    def unpack(
        self, v: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        """The parts of ``v``: initial states, initial costates, multipliers and final time."""
        ...
    def _safe(self, v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def solve(
        self, guess: ArrayLike, method: str = ..., tol: float = ..., budget: RootBudget | None = ...,
    ) -> ShootingSolution:
        """Solve ``R(v) = 0`` from ``guess``."""
        ...
    def _max_violation(self, v: NDArray[np.float64]) -> float: ...


#: A shooting of either class, kept as itself (see :func:`with_params`).
S = TypeVar("S", bound=Shooting)
