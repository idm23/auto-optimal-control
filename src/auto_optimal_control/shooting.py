"""Single shooting on the compiled kernels: residuals, exact Jacobians, and a solver.

This module is an optional layer over :class:`~auto_optimal_control.build.Kernels`.
The rest of the package does not depend on it. The forward map,
``Kernels.propagate``, stays the primitive: give it initial costates and it
returns the extremal. :class:`SingleShooting` wraps that map as a square
nonlinear system ``R(v) = 0``.

Any root finder or sampler can drive it. :meth:`SingleShooting.residual` and
:meth:`SingleShooting.residual_jacobian` need only NumPy, and
:meth:`SingleShooting.solve` adds SciPy's MINPACK. Install SciPy with the
``shooting`` extra: ``pip install auto-optimal-control[shooting]``.

The unknowns ``v`` are, in order:

- the free components of the initial state;
- the initial costates ``lam0``;
- the terminal multipliers ``nu``;
- ``t_f``, if the final time is free.

The fixed initial states are eliminated, so their residual rows are dropped
and the system stays square. The Jacobian is exact. It chains the generated
boundary-condition Jacobians with the STM that ``propagate`` integrates,
switching jumps included, and with ``dz/dt_f`` when the final time is free.

Path constraints enter in two ways. A penalty weight is a runtime parameter,
so :func:`parameter_continuation` can raise it from solve to solve. And
``terminate`` makes any propagation that violates a constraint fail with
:class:`ShootingError`, which :meth:`SingleShooting.solve` reports to the
root finder as a large residual.

:class:`MultiArcShooting` solves for exact constrained and singular extremals
instead: given the sequence of boundary arcs, touch points and singular arcs,
its unknowns add the junction times and the costate-jump multipliers, and its
Jacobian chains the STM across the arcs. :meth:`MultiArcShooting.from_penalty`
seeds it from a penalty solution, :meth:`MultiArcShooting.from_smoothed` from
a smoothed problem, given the structure.
:mod:`auto_optimal_control.homotopy` finds the structure itself.
"""

import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, is_dataclass
from itertools import pairwise
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    NoReturn,
    Protocol,
    Self,
    TypeAlias,
    TypedDict,
    TypeVar,
    Unpack,
    overload,
)

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.expressions import substitute
from auto_optimal_control.kernel_types import (
    ArcFailure,
    ArcPropagation,
    FreePropagationSuccess,
    PropagationFailureReason,
    PropagationSuccess,
)

if TYPE_CHECKING:
    import sympy as sp
    from fast_numerical_integration.integrators import MethodName, OdeSystem, RhsFunction
    from scipy.optimize import OptimizeResult

    from auto_optimal_control.build import Kernels, Trajectory
    from auto_optimal_control.closed_form import IntegratorChains

MAX_NFEV = 1000000                 # right-hand-side evaluations per propagation
#: Rule R105 (Lemma SE): the state transition matrix's tolerances tried, in turn, after
#: one that its steps cannot meet above round-off.
TANGENCY_STM_RTOLS = (1e-9, 1e-7)


def _looser_stm_rtol(stm_rtol: float | None, rtol: float) -> float | None:
    """The next of :data:`TANGENCY_STM_RTOLS` looser than the STM's tolerance now
    (``stm_rtol``, None: the state's ``rtol``), or None past the last."""
    now = rtol if stm_rtol is None else stm_rtol
    return next((x for x in TANGENCY_STM_RTOLS if x > now), None)




_CHAINS = {}


def _chains_of(kernels: "Kernels") -> "IntegratorChains | None":
    """The closed-form free arcs of ``kernels``' problem, or ``None`` where its
    certificate fails (cached per kernels)."""
    key = id(kernels)
    if key not in _CHAINS:
        from auto_optimal_control.closed_form import IntegratorChains
        system = getattr(kernels, "system", None)
        chains = IntegratorChains.certify(system)[0] if system is not None else None
        if chains is not None:
            path = getattr(kernels, "path", None)
            chains.use_compiled(Path(path).parent.parent if path is not None else None)
        _CHAINS[key] = (kernels, chains)
    return _CHAINS[key][1]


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
    "tuple[str | None, int | None, float, float, NDArray[np.float64], dict[int, int] | None, PropagationSuccess]")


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


def arc_values(val: UnpackedArc) -> ArcValues:
    """One limit's or singular arc's values from :meth:`MultiArcShooting.unpack_arcs`
    (a switch's lone time has none)."""
    if not isinstance(val, tuple):
        raise TypeError(f"a lone time {val!r} (a switch or a joined exit) has no arc values")
    return val


def _fixed_final_time(final_time: "sp.Expr | None") -> "sp.Expr":
    """A problem's final time where it is fixed (the kernels say whether it is)."""
    if final_time is None:
        raise ValueError("the final time is fixed but not given")
    return final_time


def sample_segment(
    dynamics: "OdeSystem | RhsFunction",
    ta: float,
    tb: float,
    za: ArrayLike,
    m: int,
    sampler: Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    *,
    method: "MethodName" = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(t, z)``: the flow of ``dynamics`` from ``(ta, za)`` sampled at ``m`` times from
    ``ta`` to ``tb`` (either direction). A segment narrower than ``m`` distinct floats (two
    junctions at one instant, to rounding) is sampled at its two ends, and at zero
    width it is the one point: an integrator takes only strictly monotone times.
    ``sampler(t_eval)``, if given, integrates in place of FNI's ``solve_ivp``."""
    te = np.linspace(ta, tb, m)
    steps = np.diff(te)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        if ta == tb:
            return np.array([float(ta)]), np.asarray(za, dtype=float)[None, :].copy()
        te = np.array([ta, tb], dtype=float)
    if sampler is not None:
        return sampler(te)
    from fast_numerical_integration.integrators import solve_ivp

    sol = solve_ivp(dynamics, (ta, tb), za, t_eval=te, method=method, rtol=rtol, atol=atol)
    return sol.t, sol.y.T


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


@dataclass(frozen=True, eq=False)
class _Unknowns:
    """What a shooting's parameters and fixed start set: the base unknowns' layout."""

    params: NDArray[np.float64]
    t0: float
    fixed_tf: float | None
    x0_given: bool
    free_states: NDArray[np.intp]
    x0: NDArray[np.float64]
    n_unknowns: int
    #: Residual rows kept: lambda_i(t0) = 0 for free initial states, then every terminal
    #: row (constraints, transversality, H(tf)).
    rows: NDArray[np.intp]
    #: Columns of the z0 derivative that are unknowns.
    zcols: NDArray[np.intp]
    transversality: slice


def _times(kernels: "Kernels", params: NDArray[np.float64]) -> tuple[float, float | None]:
    """The initial time and a fixed final time (None if free) at ``params``."""
    problem = kernels.system.problem
    values = dict(zip(kernels.system.params, params, strict=True))
    # A solve builds hundreds of these, and subs is slow even on a constant.
    def at(e: "sp.Expr") -> float:
        return float(e) if e.is_number else float(substitute(e, values))
    t0 = at(problem.initial_time)
    return t0, None if kernels.FREE_FINAL_TIME else at(_fixed_final_time(problem.final_time))


def _unknowns(kernels: "Kernels", params: ArrayLike, x0: ArrayLike | None) -> _Unknowns:
    """The base unknowns of ``kernels`` at ``params``, from the fixed start ``x0`` (the
    problem's if None): what :class:`SingleShooting` and :class:`MultiArcShooting` share."""
    k = kernels
    p = np.asarray(params, dtype=float).reshape(-1)
    if len(p) != k.N_PARAMS:
        raise ValueError(f"expected {k.N_PARAMS} parameters {k.param_names}, got {len(p)}")
    t0, fixed_tf = _times(k, p)
    n = k.N_STATES
    default = k.initial_state(p)
    free_states = np.flatnonzero(np.isnan(default))
    x = default if x0 is None else np.asarray(x0, dtype=float).reshape(-1).copy()
    if x.shape != (n,):
        raise ValueError(f"x0 must have {n} entries")
    x[free_states] = 0.0
    if np.isnan(x).any():
        raise ValueError("x0 is NaN at a fixed initial state")
    n_terminal = len(k.system.boundary.terminal)
    return _Unknowns(
        params=p, t0=t0, fixed_tf=fixed_tf, x0_given=x0 is not None, free_states=free_states, x0=x,
        n_unknowns=len(free_states) + n + k.N_MULTIPLIERS + int(k.FREE_FINAL_TIME),
        rows=np.concatenate([free_states, np.arange(n, k.N_RESIDUALS)]),
        zcols=np.concatenate([free_states, np.arange(n, 2 * n)]),
        transversality=slice(n + n_terminal, 2 * n + n_terminal),
    )


class NewtonSystem(Protocol):
    """What the Newton-type iterations (:func:`solve_chord`, :func:`solve_newton`,
    :func:`solve_line_newton`) use of a system: its residual, its guarded evaluations
    and its result's layout. Either shooting is one, and so is a test's stand-in."""

    natural_monotonicity: bool
    chord_updates: str | None
    theta_abort: float | None

    def residual(self, v: ArrayLike) -> NDArray[np.float64]: ...
    def _try(self, v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
    def _safe_residual(self, v: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def _failed(self, exc: Exception) -> None: ...
    def _chord_result(self, v: NDArray[np.float64], err: float, nfev: int, tol: float = 0.0) -> ShootingSolution: ...
    def _failed_start(self, v: NDArray[np.float64], nfev: int) -> ShootingSolution: ...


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

    def residual_jacobian(self, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def unpack(
        self, v: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]: ...
    def _safe(self, v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def solve(
        self, guess: ArrayLike, method: str = ..., tol: float = ..., budget: RootBudget | None = ...,
    ) -> ShootingSolution: ...
    def _max_violation(self, v: NDArray[np.float64]) -> float: ...


#: A shooting of either class, kept as itself (see :func:`with_params`).
S = TypeVar("S", bound=Shooting)


def pack(
    shoot: "Shooting",
    lam0: ArrayLike,
    nu: ArrayLike | None = None,
    tf: float | None = None,
    x0_free: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Assemble ``v``. ``nu`` defaults to zeros; ``tf`` is required iff it is free."""
    k = shoot.kernels
    lam0 = np.asarray(lam0, dtype=float).reshape(-1)
    if lam0.shape != (k.N_STATES,):
        raise ValueError(f"lam0 must have {k.N_STATES} entries")
    nu = np.zeros(k.N_MULTIPLIERS) if nu is None else np.asarray(nu, dtype=float).reshape(-1)
    if nu.shape != (k.N_MULTIPLIERS,):
        raise ValueError(f"nu must have {k.N_MULTIPLIERS} entries")
    xf = np.zeros(shoot.n_free) if x0_free is None else np.asarray(x0_free, float).reshape(-1)
    if xf.shape != (shoot.n_free,):
        raise ValueError(f"x0_free must have {shoot.n_free} entries")
    parts = [xf, lam0, nu]
    if k.FREE_FINAL_TIME:
        if tf is None:
            raise ValueError("the final time is free: pass a guess for tf")
        parts.append([float(tf)])
    elif tf is not None:
        raise ValueError("the final time is fixed by the problem")
    return np.concatenate(parts)


def unpack(
    shoot: "Shooting", v: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """``(x0, lam0, nu, tf)`` from ``v``; ``x0`` is the full initial state."""
    k = shoot.kernels
    v = np.asarray(v, dtype=float).reshape(-1)
    if v.shape != (shoot.n_unknowns,):
        raise ValueError(f"v must have {shoot.n_unknowns} entries")
    m, n = shoot.n_free, k.N_STATES
    x0 = shoot.x0.copy()
    x0[shoot.free_states] = v[:m]
    lam0 = v[m:m + n]
    nu = v[m + n:m + n + k.N_MULTIPLIERS]
    if k.FREE_FINAL_TIME:
        return x0, lam0, nu, float(v[m + n + k.N_MULTIPLIERS])
    assert shoot.fixed_tf is not None, "a fixed final time is set with the parameters"
    return x0, lam0, nu, shoot.fixed_tf


def with_params(shoot: S, params: ArrayLike) -> S:
    """A copy at other parameters, with what they set computed again: the initial
    time, a fixed final time and the fixed initial state (unless it was given)."""
    import copy
    out = copy.copy(shoot)
    k = shoot.kernels
    out.params = np.asarray(params, dtype=float).reshape(-1)
    out.t0, out.fixed_tf = _times(k, out.params)
    if not shoot._x0_given:
        x = k.initial_state(out.params)
        x[shoot.free_states] = 0.0
        out.x0 = x
    return out


def _check_deadline() -> None:
    if SingleShooting.deadline is not None and time.perf_counter() > SingleShooting.deadline:
        raise ShootingError("past the solve's deadline", "deadline")


def _count_failure(shoot: "Shooting", exc: Exception) -> None:
    """Count a failed evaluation by its class (see :class:`ShootingError`)."""
    failure = exc.failure if isinstance(exc, ShootingError | EdgeReachedError) else "other"
    shoot.failures[failure] = shoot.failures.get(failure, 0) + 1
    if SingleShooting.sink is not None:
        SingleShooting.sink[failure] = SingleShooting.sink.get(failure, 0) + 1


def _safe_evaluation(shoot: "Shooting", v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        return shoot.residual_jacobian(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        # A large residual makes MINPACK step back without stopping it.
        m = len(v)
        return np.full(m, 1e6), np.eye(m)


def _try_evaluation(
    shoot: "Shooting", v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """``(R, J)`` at ``v``, or ``None`` where the propagation fails.

    For Newton-type iterations of our own. :meth:`_safe`'s stand-in (a large
    residual with the identity for its Jacobian) steers MINPACK back, but read as
    a Jacobian it gives the step ``-R``: every unknown, the junction times among
    them, moved by ``1e6``."""
    try:
        return shoot.residual_jacobian(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        return None


def _safe_residual(shoot: "Shooting", v: NDArray[np.float64]) -> NDArray[np.float64]:
    try:
        return shoot.residual(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        return np.full(len(v), 1e6)


def solve_root(
    shoot: "Shooting",
    guess: ArrayLike,
    method: str = "hybr",
    tol: float = 1e-10,
    budget: RootBudget | None = None,
) -> ShootingSolution:
    """Solve ``R(v) = 0`` from ``guess`` with ``scipy.optimize.root``.

    ``method`` is ``"hybr"`` (Powell hybrid, the default) or ``"lm"``
    (Levenberg-Marquardt), and both use the exact Jacobian; ``budget`` is the
    method's stopping rules (its defaults when None). Unknowns whose
    propagation fails are reported to the solver as a large residual,
    so a poor guess fails the solve without raising. ``success`` means
    ``||R|| < tol``.
    """
    try:
        from scipy.optimize import root
    except ImportError as exc:      # pragma: no cover
        raise ImportError("SingleShooting.solve needs SciPy: "
                          "pip install auto-optimal-control[shooting]") from exc
    b = budget if budget is not None else HybrBudget() if method == "hybr" else LmBudget()
    if isinstance(b, HybrBudget) != (method == "hybr"):
        raise ValueError(f"a {type(b).__name__} does not fit method {method!r}")
    # SciPy's options for the method, built for the call.
    options = ({"xtol": b.xtol, "maxfev": b.maxfev} if isinstance(b, HybrBudget)
               else {"xtol": b.xtol, "ftol": b.ftol, "maxiter": b.maxiter})
    if shoot.fast_residuals:
        sol = root(shoot._safe_residual, np.asarray(guess, dtype=float),
                   jac=lambda v: shoot._safe(v)[1], method=method, options=options)
        err = float(np.linalg.norm(shoot._safe_residual(sol.x)))
    else:
        sol = root(shoot._safe, np.asarray(guess, dtype=float), jac=True, method=method,
                   options=options)
        err = float(np.linalg.norm(shoot._safe(sol.x)[0]))
    x0, lam0, nu, tf = shoot.unpack(sol.x)
    violation = 0.0
    if err < tol:
        try:
            violation = shoot._max_violation(sol.x)
        except (ShootingError, RuntimeError, ValueError):
            err = violation = float("inf")      # the solution does not propagate again
    return ShootingSolution(v=sol.x, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=err, success=err < tol,
                            nfev=int(getattr(sol, "nfev", 0)), result=sol,
                            max_violation=violation)


def solve_chord(
    shoot: "NewtonSystem",
    guess: NDArray[np.float64],
    tol: float = 1e-10,
    max_iterations: int = 12,
    contraction: float = 0.5,
    reject_theta: float | None = None,
    jacobian: NDArray[np.float64] | None = None,
) -> ShootingSolution:
    """Newton with one Jacobian reused while the residual falls by ``contraction``.

    On a path with a good predictor a step needs one Jacobian and a few
    residuals, and a hopeless one stops after a fresh Jacobian fails to
    contract, where a quasi-Newton iteration would use its whole budget.
    Returns a ``ShootingSolution`` (``max_violation`` is not computed).

    The solution carries ``contraction``: Newton's first contraction from the guess,
    ``theta = ||J^-1 R(v1)|| / ||J^-1 R(v0)||`` with the Jacobian at the guess (the
    affine-covariant estimate of half the Kantorovich quantity ``omega ||dv0||``;
    Deuflhard 2004, sec. 2.1). With ``reject_theta``, a first step that contracts
    less than that (or does not propagate) ends the iteration at the guess, with
    ``too_far`` set: a continuation reads this as a step too long for Newton.

    Rule R61 (Lemma AC, carried Jacobian): ``jacobian``, a Jacobian from a nearby
    point (the last solve of a path), starts the chord in place of a fresh one; the
    tests that refresh a chord's Jacobian (a contraction above 1/4, or none) refresh
    it. Not with ``reject_theta``, whose test needs Newton's own contraction. The
    solution carries ``jacobian``, the last Jacobian factored."""
    from scipy.linalg import lu_factor, lu_solve
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    fresh = True
    if (jacobian is not None and reject_theta is None
            and np.shape(jacobian) == (len(v), len(v))):
        try:
            res = shoot.residual(v)
        except (ShootingError, RuntimeError, ValueError) as exc:
            shoot._failed(exc)
            return shoot._failed_start(v, nfev)
        jac, fresh = jacobian, False
    else:
        start = shoot._try(v)
        if start is None:
            return shoot._failed_start(v, nfev)
        res, jac = start
    err = float(np.linalg.norm(res))
    lu = None if not np.isfinite(err) else lu_factor(jac)
    theta, first = None, True
    for _ in range(max_iterations):
        if err < tol or lu is None:
            break
        dv = lu_solve(lu, -res)
        if not np.all(np.isfinite(dv)):
            break
        r_t = shoot._safe_residual(v + dv)
        nfev += 1
        trial = float(np.linalg.norm(r_t))
        if first:
            first = False
            size = float(np.linalg.norm(dv))
            if np.isfinite(trial) and trial < tol:
                # Converged in one step: the corrections are at the integration's
                # noise, where their ratio says nothing; the residuals' ratio is a
                # bound on theta's order.
                theta = trial / err
            elif np.isfinite(trial) and size > 0:
                theta = float(np.linalg.norm(lu_solve(lu, -r_t))) / size
            elif size > 0:
                theta = float("inf")
            if reject_theta is not None and theta is not None and not theta <= reject_theta:
                sol = shoot._chord_result(v, err, nfev)
                sol.contraction, sol.too_far, sol.jacobian = theta, True, jac
                return sol
            if (shoot.theta_abort is not None and fresh and theta is not None
                    and not theta <= shoot.theta_abort):
                # Rule R63 (Lemma AC 5): no damping the chord tries (down to 1/16) can
                # pass its monotonicity test at this contraction: the solve ends here.
                sol = shoot._chord_result(v, err, nfev)
                sol.contraction, sol.too_far, sol.jacobian = theta, False, jac
                sol.hopeless = True
                return sol
        ratio = _natural_ratio(lu, r_t, dv) if shoot.natural_monotonicity else None
        contracts = ratio < contraction if ratio is not None else trial < contraction * err
        if np.isfinite(trial) and (trial < tol or contracts):
            if (ratio is not None and trial >= tol and ratio > 0.25
                    and not shoot.chord_updates):
                # Lemma AC (3): the chord contracts linearly, by about the ratio, so
                # above 1/4 it would not reach the tolerance in its iterations: a
                # fresh Jacobian at the accepted point, for Newton's quadratic rate.
                fresh_rj = shoot._try(v + dv)
                nfev += 1
                if fresh_rj is None:
                    break
                v, fresh = v + dv, True
                res, jac = fresh_rj
                err = float(np.linalg.norm(res))
                lu = lu_factor(jac)
                continue
            if shoot.chord_updates == "broyden":
                # Broyden's update: the secant condition J dv = dR at the cost of one
                # rank-one correction and a small LU, where a fresh Jacobian costs a
                # sensitivity integration (most of it on boundary arcs).
                jac = jac + np.outer((r_t - res) - jac @ dv, dv) / float(dv @ dv)
                lu = lu_factor(jac)
            v, res, err, fresh = v + dv, r_t, trial, False
            continue
        if fresh:
            # Backtrack along the fresh Newton direction before giving up.
            step, moved = 0.5, False
            for _ in range(4):
                r_t = shoot._safe_residual(v + step * dv)
                nfev += 1
                trial = float(np.linalg.norm(r_t))
                # Deuflhard's restricted monotonicity test, in the natural norm with
                # R55 (the simplified correction against the full Newton correction)
                if np.isfinite(trial) and (
                        _natural_ratio(lu, r_t, dv) < 1 - 0.25 * step
                        if shoot.natural_monotonicity else trial < (1 - 0.25 * step) * err):
                    v, res, err, moved = v + step * dv, r_t, trial, True
                    break
                step *= 0.5
            if not moved:
                break
            fresh_rj = shoot._try(v)
            nfev += 1
            if fresh_rj is None:
                break
            res, jac = fresh_rj
            lu = lu_factor(jac)
            continue
        fresh_rj = shoot._try(v)
        nfev += 1
        if fresh_rj is None:
            break
        res, jac = fresh_rj
        lu, fresh = lu_factor(jac), True
    sol = shoot._chord_result(v, err, nfev, tol)
    sol.contraction, sol.too_far, sol.jacobian = theta, False, jac
    return sol


def _natural_ratio(
    lu: tuple[NDArray[np.float64], NDArray[np.int32 | np.int64]], r: NDArray[np.float64], dv: NDArray[np.float64],
) -> float:
    """``||J^-1 R|| / ||dv||`` with ``J`` factored in ``lu`` (Lemma AC): the simplified
    Newton correction at a trial point against the correction that led there."""
    from scipy.linalg import lu_solve
    bar = lu_solve(lu, -r)
    size = float(np.linalg.norm(dv))
    if not (np.all(np.isfinite(bar)) and size > 0):
        return float("inf")
    return float(np.linalg.norm(bar)) / size


def _chord_result(
    shoot: "Shooting", v: NDArray[np.float64], err: float, nfev: int, tol: float = 0.0,
) -> ShootingSolution:
    """:meth:`solve_chord`'s result at ``v`` (``max_violation`` is not computed)."""
    x0, lam0, nu, tf = shoot.unpack(v)
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=err, success=err < tol, nfev=nfev, result=None,
                            max_violation=0.0)


def _failed_start(shoot: "Shooting", v: NDArray[np.float64], nfev: int) -> ShootingSolution:
    """The result of an iteration whose starting point cannot be propagated. Its
    residual is :meth:`_safe`'s stand-in, as before."""
    x0, lam0, nu, tf = shoot.unpack(v)
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=float(np.linalg.norm(np.full(len(v), 1e6))), success=False, nfev=nfev,
                            result=None,
                            max_violation=0.0)


def solve_newton(
    shoot: "NewtonSystem", guess: NDArray[np.float64], tol: float = 1e-10, max_iterations: int = 5,
    polish: int = 1,
) -> ShootingSolution:
    """Newton's method with a fresh Jacobian at every step, for a guess already
    close to a solution (a path solution handed to the exact problem).

    Every residual is the one evaluated with the Jacobian, the same one MINPACK
    judges convergence by: the residual alone is integrated without the
    sensitivities and can sit a little above it. A step counts only if it lowers
    ``||R||``; the iteration stops at the first that does not. Once below ``tol``,
    ``polish`` more steps are taken (convergence is quadratic there), so the answer
    is as tight as the integration allows rather than just inside ``tol``. Returns
    a ``ShootingSolution`` (``max_violation`` is not computed)."""
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    start = shoot._try(v)
    if start is None:
        return shoot._failed_start(v, nfev)
    res, jac = start
    err = float(np.linalg.norm(res))
    extra = polish
    for _ in range(max_iterations + polish):
        if not np.isfinite(err):
            break
        if err < tol:
            if extra <= 0:
                break
            extra -= 1
        try:
            dv = np.linalg.solve(jac, -res)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dv)):
            break
        trial_rj = shoot._try(v + dv)
        nfev += 1
        if trial_rj is None:
            break
        r_t, jt = trial_rj
        trial = float(np.linalg.norm(r_t))
        if not (np.isfinite(trial) and trial < err):
            break
        v, res, jac, err = v + dv, r_t, jt, trial
    return shoot._chord_result(v, err, nfev, tol)


def solve_line_newton(
    shoot: "NewtonSystem", guess: NDArray[np.float64], tol: float = 1e-10, max_iterations: int = 12,
    max_halvings: int = 8,
) -> ShootingSolution:
    """Newton's method with a fresh Jacobian at every accepted iterate and a
    backtracking line search on the residual alone (Armijo's test on ``||R||``).

    The Newton direction descends ``||R||^2`` wherever the Jacobian is nonsingular,
    so halving it finds a decrease unless the model is wrong at every length (the
    guess is outside Newton's radius in the direction itself). A trial that fails to
    propagate counts as no decrease. The Jacobian is evaluated only where a step is
    taken, and convergence is judged by the residual evaluated with it, as MINPACK
    judges. Returns a ``ShootingSolution`` (``max_violation`` is not computed)."""
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    start = shoot._try(v)
    if start is None:
        return shoot._failed_start(v, nfev)
    res, jac = start
    err = float(np.linalg.norm(res))
    for _ in range(max_iterations):
        if not np.isfinite(err) or err < tol:
            break
        try:
            dv = np.linalg.lstsq(jac, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dv)):
            break
        lam, moved = 1.0, False
        for _ in range(max_halvings):
            nfev += 1
            try:
                trial = float(np.linalg.norm(shoot.residual(v + lam * dv)))
            except (ShootingError, RuntimeError, ValueError, FloatingPointError):
                trial = np.inf
            if np.isfinite(trial) and trial < (1.0 - 1e-4 * lam) * err:
                moved = True
                break
            lam *= 0.5
        if not moved:
            break
        step = shoot._try(v + lam * dv)
        nfev += 1
        if step is None:
            break
        v = v + lam * dv
        res, jac = step
        err = float(np.linalg.norm(res))
    return shoot._chord_result(v, err, nfev, tol)


def multistart(
    shoot: "Shooting",
    sample: Sampler,
    n_tries: int = 50,
    seed: int | Generator = 0,
    deadline: float | None = None,
    method: str = "hybr",
    tol: float = 1e-10,
    budget: RootBudget | None = None,
) -> tuple[ShootingSolution | None, int]:
    """Solve from random guesses ``sample(rng) -> v`` until one succeeds.

    ``seed`` is an int or a ``numpy.random.Generator`` (to continue one
    stream across calls); ``method``, ``tol`` and ``budget`` go to :meth:`solve`.
    Returns ``(solution, tries)``. The solution is the first success, or else the
    smallest residual found (None if no draw gave a guess). A ``sample`` that raises
    :class:`ShootingError` (for example in :meth:`guess_multipliers`)
    skips that draw. No draw starts after ``deadline`` (a
    ``time.perf_counter()`` value), when one is given.
    """
    rng = np.random.default_rng(seed)
    best, tries = None, 0
    for tries in range(1, n_tries + 1):
        if deadline is not None and tries > 1 and time.perf_counter() > deadline:
            tries -= 1
            break
        try:
            guess = sample(rng)
        except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        sol = shoot.solve(guess, method=method, tol=tol, budget=budget)
        if best is None or sol.residual_norm < best.residual_norm:
            best = sol
        if sol.success:
            break
    return best, tries


class SingleShooting:
    """The single-shooting system of one problem at fixed parameters.

    Parameters
    ----------
    kernels : Kernels
        From :func:`~auto_optimal_control.build.build_kernels`.
    params : sequence of float
        The runtime parameters, in the order of ``kernels.param_names``.
    x0 : sequence of float, optional
        The fixed initial state. Defaults to the problem's. Entries for free
        initial states are ignored; they are unknowns.
    method, rtol, atol, max_switches, terminate, n_interior
        Passed to ``Kernels.propagate``. With ``terminate``, unknowns whose
        extremal violates one of those path constraints raise
        :class:`ShootingError`.
    """

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike = (),
        *,
        x0: ArrayLike | None = None,
        method: "MethodName" = "DOP853",
        rtol: float = 1e-12,
        atol: float = 1e-12,
        max_switches: int = 10000,
        terminate: bool = False,
        n_interior: int = 4,
    ) -> None:
        self.kernels = kernels
        self.failures: dict[str, int] = {}     # failed evaluations by class (ShootingError.failure)
        u = _unknowns(kernels, params, x0)
        self.params, self.t0, self.fixed_tf, self.x0 = u.params, u.t0, u.fixed_tf, u.x0
        self._x0_given, self.free_states, self.n_free = u.x0_given, u.free_states, len(u.free_states)
        #: The unknowns before any arc's (all of them here: a single shooting is a
        #: multi-arc one with no arcs).
        self.n_unknowns = self.n_base = u.n_unknowns
        self._rows, self._zcols, self._transversality = u.rows, u.zcols, u.transversality
        self.options = Integrator(rtol=rtol, atol=atol, method=method)
        self.switches = SwitchOptions(max_switches=max_switches, terminate=terminate, n_interior=n_interior)

    #: Rule R105 (Lemma SE): a state transition matrix that cannot be integrated to its
    #: tolerance (steps below round-off) is taken again at a looser one
    #: (:data:`TANGENCY_STM_RTOLS`); :attr:`relaxed_jacobians` counts the retries.
    tangency_jacobians = True
    relaxed_jacobians = 0
    # Tolerance of the state transition matrix, when it may be looser than the state's
    # (None: the same). Steps fall by half or more, but a Jacobian this rough cannot bring
    # the residual below about this level times the unknowns' size.
    jacobian_rtol: float | None = None
    #: Rule R75: riding arcs' STMs from FNI's decoupled tangent propagator at this
    #: tolerance (None: the variational equations integrated with the state).
    tangent_rtol: float | None = None
    max_nfev = MAX_NFEV
    # Use the tangential rows even with some control at its bound. In minimum time some control
    # nearly always is; one that stays there across the junction does not stop the arrival
    # being tangential. A control that has to jump does, and the solve then fails or is rejected.
    tangent_junctions = False
    # Residuals apart from the Jacobians. MINPACK asks for far more of the first, and without
    # the matrix they cost a small fraction as much. But their steps are longer, and each
    # saturation corner carries the error of its step, so they reach only about 1e-9.
    fast_residuals = False
    #: How :func:`solve_chord` treats its Jacobian between fresh evaluations: ``None``
    #: keeps it (the chord method), ``"broyden"`` updates it after each accepted step.
    chord_updates: str | None = None
    #: Rule R63 (Lemma AC 5): a fresh Newton step from the start that contracts by more
    #: than this ends the chord at once (None: never). Its backtracking could not pass.
    theta_abort: float | None = None
    #: Rule R55 (Lemma AC): :func:`solve_chord` judges a step by Newton's natural
    #: monotonicity, the simplified correction ``||J^-1 R(v + dv)||`` against
    #: ``||dv||``, instead of the residual's norm, which is not invariant under a
    #: rescaling of the equations and can grow by up to ``cond(J)`` times the contraction.
    natural_monotonicity = False
    #: Called with each point :meth:`residual_jacobian` evaluates and its residual (None:
    #: nothing), to watch a root finder's iterates.
    observer: Observer | None = None

    # The shared functions above, as methods.
    pack = pack
    unpack = unpack
    with_params = with_params
    solve = solve_root
    solve_chord = solve_chord
    solve_newton = solve_newton
    solve_line_newton = solve_line_newton
    multistart = multistart
    _failed = _count_failure
    _safe = _safe_evaluation
    _try = _try_evaluation
    _safe_residual = _safe_residual
    _chord_result = _chord_result
    _failed_start = _failed_start

    def __repr__(self) -> str:
        return (f"<SingleShooting {self.kernels.module.__name__}: {self.n_unknowns} unknowns, "
                f"params={self.params.tolist()}>")

    # -- unknowns -----------------------------------------------------------

    def pack_arcs(
        self, base: ArrayLike, arc_values: Sequence[ArrayLike],
    ) -> NDArray[np.float64]:
        """``v`` from the base unknowns: there are no arcs (as for
        :meth:`MultiArcShooting.pack_arcs` with none)."""
        if len(arc_values):
            raise ValueError("a single shooting has no arcs to take values for")
        return np.asarray(base, dtype=float).reshape(-1)[:self.n_base].copy()

    def unpack_arcs(self, v: ArrayLike) -> list[UnpackedArc]:
        """No arcs: an empty list (as :meth:`MultiArcShooting.unpack_arcs`)."""
        return []

    # -- the system ---------------------------------------------------------

    def _propagate(
        self, z0: NDArray[np.float64], tf: float, stm: bool,
    ) -> PropagationSuccess | FreePropagationSuccess:
        _check_deadline()
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        chains = self._closed_chains()
        if chains is not None:
            # Rule R23 (Lemma T): the whole trajectory is one free arc of integrator
            # chains, so its flow and STM are the closed form, not an integration.
            return chains.propagate(self.t0, z0, tf, self.params, stm=stm)
        # A bound on the work: coincident saturation corners can otherwise never finish.
        o, s = self.options, self.switches
        stm_rtol = self.jacobian_rtol if stm else None
        while True:
            r = self.kernels.propagate(self.t0, z0, tf, self.params, stm=stm, stm_rtol=stm_rtol,
                                       max_nfev=self.max_nfev, method=o.method, rtol=o.rtol, atol=o.atol,
                                       max_switches=s.max_switches, terminate=s.terminate,
                                       n_interior=s.n_interior, constraint_events=s.constraint_events)
            # Rule R105 (Lemma SE): past a tangency guard (a shadow's edge) the variational
            # equation's coefficient grows as |t - t_g|^(-1/2), integrable but out of reach
            # of a tight tolerance in steps above round-off, while the state's flow is
            # smooth. The residual stays exact; only its Jacobian is taken more roughly.
            # Only where the problem has guards of its own (its dynamics' kinks): the
            # clipped laws' corners have bounded derivatives, and the lemma says nothing there.
            looser = (_looser_stm_rtol(stm_rtol, o.rtol)
                      if stm and self.tangency_jacobians and self.kernels.system.problem.kinks else None)
            if not (isinstance(r, ArcFailure) and r.reason is PropagationFailureReason.STEP_TOO_SMALL
                    and looser is not None):
                break
            stm_rtol = looser
            self.relaxed_jacobians += 1
            if SingleShooting.sink is not None:     # the solve's diagnostics, by class
                SingleShooting.sink["stm_relaxed"] = SingleShooting.sink.get("stm_relaxed", 0) + 1
        if isinstance(r, ArcFailure):
            if r.reason is PropagationFailureReason.CONSTRAINT_VIOLATED:
                raise ShootingError(f"path constraint violated at t = {r.t}", "violated")
            raise ShootingError(f"propagation failed with status {int(r.reason)}", "free_failed")
        return r

    def _closed_chains(self) -> "IntegratorChains | None":
        """R23's closed form for this single arc, or None: off, not certified, or the
        integration must stop at a violation (``terminate``)."""
        if "_chains" not in self.__dict__:
            self._chains = (_chains_of(self.kernels)
                            if MultiArcShooting.closed_free_default
                            and not self.switches.terminate else None)
        return self._chains

    def residual(self, v: ArrayLike) -> NDArray[np.float64]:
        """``R(v)``. Raises :class:`ShootingError` if propagation fails."""
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self._propagate(z0, tf, stm=False).z
        return self.kernels.residual(z0, zf, nu, tf, self.params)[self._rows]

    def residual_jacobian(self, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(R(v), dR/dv)``, with the exact Jacobian."""
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        r = self._propagate(z0, tf, stm=True)
        zf = r.z
        res = k.residual(z0, zf, nu, tf, self.params)[self._rows]
        jac = k.residual_jacobian(z0, zf, nu, tf, self.params)
        r_z0, r_zf = jac.z0[self._rows], jac.zf[self._rows]
        phi = r.stm
        assert phi is not None, "propagated with stm=True"
        cols = [(r_z0 + r_zf @ phi)[:, self._zcols], jac.nu[self._rows]]
        if k.FREE_FINAL_TIME:
            cols.append((jac.tf[self._rows] + r_zf @ r.dz_dt1)[:, None])
        if self.observer is not None:
            self.observer(np.asarray(v, dtype=float), res)
        return res, np.hstack(cols)

    __call__ = residual_jacobian

    def parameter_jacobian(
        self, v: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(R(v), dR/dv, dR/dp)``, both derivatives exact: the parameters' columns from
        the generated sensitivities (``Psi' = A Psi + dF/dp``, with the switches'
        saltation in ``dS/dp``), the boundary kernel's ``dR/dp``, and the symbolic start
        (``dx0/dp``, ``dt0/dp``) and fixed final time (``dtf/dp``). No difference."""
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        _check_deadline()
        o, s = self.options, self.switches
        r = k.propagate(self.t0, z0, tf, self.params, stm=True, param_sensitivity=True,
                        max_nfev=self.max_nfev, method=o.method, rtol=o.rtol, atol=o.atol,
                        max_switches=s.max_switches, terminate=s.terminate, n_interior=s.n_interior,
                        constraint_events=s.constraint_events)
        if isinstance(r, ArcFailure):
            raise ShootingError(f"propagation failed with status {int(r.reason)}", "free_failed")
        zf, phi, psi = r.z, np.asarray(r.stm), np.asarray(r.dz_dp)
        res = k.residual(z0, zf, nu, tf, self.params)[self._rows]
        jb = k.residual_jacobian(z0, zf, nu, tf, self.params)
        r_z0, r_zf = jb.z0[self._rows], jb.zf[self._rows]
        cols = [(r_z0 + r_zf @ phi)[:, self._zcols], jb.nu[self._rows]]
        if k.FREE_FINAL_TIME:
            cols.append((jb.tf[self._rows] + r_zf @ r.dz_dt1)[:, None])
        jac = np.hstack(cols)
        n = k.N_STATES
        dx0, dt0, dtf = k.start_gradients(self.params)
        dz0 = np.zeros((2 * n, len(self.params)))
        fixed = np.setdiff1d(np.arange(n), self.free_states)
        if not self._x0_given:               # a given start does not move with them
            dz0[fixed] = dx0[fixed]
        # The flow from (t0, z0) to tf: z0 and both ends move with the parameters.
        f0 = np.asarray(k.rhs(self.t0, z0, self.params), dtype=float)
        dzf = phi @ dz0 + psi - np.outer(phi @ f0, dt0)
        if not k.FREE_FINAL_TIME:
            dzf += np.outer(np.asarray(r.dz_dt1, dtype=float), dtf)
        r_p = jb.p[self._rows] + r_z0 @ dz0 + r_zf @ dzf
        return res, jac, r_p

    def guess_multipliers(
        self, lam0: ArrayLike, tf: float | None = None, x0_free: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Least-squares ``nu`` for a costate guess.

        The transversality residuals are linear in ``nu``. This propagates the
        guess and fits ``nu`` to them, so only ``lam0`` (and ``tf``) need
        guessing. It returns ``pack(lam0, nu, tf, x0_free)``.
        """
        k = self.kernels
        v = self.pack(lam0, None, tf, x0_free)
        if k.N_MULTIPLIERS == 0:
            return v
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self._propagate(z0, tf, stm=False).z
        res = k.residual(z0, zf, nu, tf, self.params)[self._transversality]
        a = k.residual_jacobian(z0, zf, nu, tf, self.params).nu[self._transversality]
        nu = np.linalg.lstsq(a, -res, rcond=None)[0]
        return self.pack(lam0, nu, None if self.fixed_tf is not None else tf, x0_free)

    # -- solving ------------------------------------------------------------

    #: A dict that every instance's failed evaluations are also counted in (the
    #: solver sets it for the length of a solve; see ``Homotopy.diagnostics``).
    sink: dict[str, int] | None = None

    #: A ``time.perf_counter()`` value past which every propagation fails at once
    #: (``"deadline"``), so that a solve over its budget stops inside a root-finder or a
    #: continuation, not only between them (the solver sets it for the length of a
    #: solve from ``Homotopy.solve_seconds``).
    deadline: float | None = None

    def _max_violation(self, v: NDArray[np.float64]) -> float:
        if not self.kernels.N_CONSTRAINTS:
            return 0.0
        return float(np.max(self.constraint_violation(v)))

    def constraint_violation(self, v: NDArray[np.float64], n_points: int = 2001) -> NDArray[np.float64]:
        """Per path constraint, the largest ``max(0, g)`` along the extremal at ``v``.

        Samples the dense output at ``n_points`` times, plus the midpoints of
        the intervals on which a constraint is violated, between its crossings.
        """
        k = self.kernels
        if not k.N_CONSTRAINTS:
            return np.zeros(0)
        x0, lam0, _, tf = self.unpack(v)
        o, s = self.options, self.switches
        tr = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params, n_points=n_points,
                          method=o.method, rtol=o.rtol, atol=o.atol, max_switches=s.max_switches,
                          n_interior=s.n_interior, constraint_events=s.constraint_events)
        ts = np.concatenate([[self.t0], tr.constraint_times, [tf]])
        mids = 0.5 * (ts[:-1] + ts[1:])
        extra = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params, t_eval=mids,
                             method=o.method, rtol=o.rtol, atol=o.atol, max_switches=s.max_switches,
                             n_interior=s.n_interior, constraint_events=s.constraint_events,
                             ).g if len(mids) else np.zeros((0, 1))
        g = np.vstack([tr.g, extra])
        return np.maximum(g.max(axis=0), 0.0)

    def trajectory(
        self, v: NDArray[np.float64], n_points: int | None = None, *,
        rtol: float | None = None, atol: float | None = None,
    ) -> "Trajectory":
        """The extremal at ``v``, sampled at ``n_points`` times (201 by default); see
        ``Kernels.trajectory``. It integrates with this shooting's options (method,
        tolerances, switch handling) unless ``rtol`` or ``atol`` say otherwise: at the
        kernels' looser defaults a bang-bang extremal whose switching function nearly
        grazes zero gained a switch and missed its target (a minimum-fuel orbit raise, by
        0.018 in ``p``)."""
        n_points = 201 if n_points is None else n_points
        x0, lam0, _, tf = self.unpack(v)
        o, s = self.options, self.switches
        return self.kernels.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params,
                                       n_points=n_points, method=o.method,
                                       rtol=o.rtol if rtol is None else rtol,
                                       atol=o.atol if atol is None else atol,
                                       max_switches=s.max_switches, terminate=s.terminate,
                                       n_interior=s.n_interior, constraint_events=s.constraint_events)


class MultiArcShooting:
    """Exact extremals with constrained and singular arcs: shooting over a fixed sequence of arcs.

    ``arcs`` lists the special arcs and junctions in time order. Free arcs,
    where no limit is active and every control follows its law, lie between
    them and at both ends. Each entry is one of:

    - ``("boundary", c)``: the extremal rides path constraint ``c`` (``g = 0``),
      for a constraint of order 1 to 3. Unknowns: the entry and exit times
      and the jump multipliers ``pi`` (one per order). Conditions:
      ``N = (g, ..., g^(q-1)) = 0`` at the entry, and ``H`` continuous at both
      junctions. The costates jump by ``-dN/dx^T pi`` at the entry and are
      continuous at the exit (indirect adjoining, Bryson, Denham & Dreyfus
      1963; Maurer 1977).
    - ``("start", c)``: the start is on order-1 limit ``c`` and the motion
      rides it from ``t0``; give an ``("exit", c)`` later, unless it is ridden
      to the end. Unknown: the exit time. There is no entry or jump.
    - ``("touch", c)``: an isolated contact with a constraint of order 2
      or more. Unknowns: the contact time and the jump ``nu`` (``lambda+ =
      lambda- - nu dg/dx``). Conditions: ``g = g' = 0`` there. ``nu >= 0`` is
      necessary for optimality; see :meth:`diagnostics`. With a smooth
      control law an odd-order constraint of order 3 or more has no boundary
      arcs, only touch points (Jacobson, Lele & Speyer 1971).
    - ``("singular", u, before, after)``: switching function ``S`` of the
      bang-bang control ``u`` vanishes on an interval, an order-1 singular
      arc (kernels from ``derive(problem, singular=True)``). ``before`` and
      ``after`` are ``"lower"`` or ``"upper"``: the bound ``u`` holds on the
      free arcs on either side. Unknowns: the entry and exit times.
      Conditions: ``S = S' = 0`` at the entry. The singular control keeps
      them at zero along the arc, and ``H`` is continuous at both junctions
      because ``S = 0`` there, so the exit time is fixed by the conditions
      downstream.
    - ``("singular", u, before, after, "joined")``: a singular arc that
      starts where the boundary arc just before it ends, with no free arc
      between (riding a limit, then singular). Unknown: the exit time.
      Conditions: ``S = S' = 0`` at the junction, which replace the
      boundary arc's ``H`` continuity at its exit (``H`` is linear in ``u``
      and ``S = 0``, so it holds already). ``before`` is still the bound
      held on the last free arc before.
    - ``("switch", u)``: a bang-bang switch of a control that has a
      singular arc. Unknown: the switch time. Condition: ``S = 0`` there.
    - ``("enter", c)`` and ``("exit", c)``: a boundary arc given by its two
      junctions, so that arcs of different limits can overlap or nest:
      ``[("enter", a), ("enter", b), ("exit", a), ("exit", b)]`` rides ``a``,
      then ``a`` and ``b`` together, then ``b``. While several limits are
      ridden the segment follows their set's kernels
      (``derive(problem, simultaneous=...)``; ``kernels.boundary_set``). The
      unknowns are each arc's ``(t_in, t_out, pi)``, in the order the arcs
      are entered. ``("boundary", c)`` is ``("enter", c), ("exit", c)``.

    At the junctions of an order-1 limit, when ``H`` is regular (no
    bang-bang controls) and the free side's controls are strictly inside
    their bounds there, the control and the costates are continuous
    (Jacobson, Lele & Speyer 1971). There ``H`` continuity is replaced by
    conditions with simple roots: ``dg/dt = 0`` just before the entry (the
    arrival is tangential) and ``mu = 0`` at the exit, which gives exact
    junction times where ``H`` continuity converges only linearly.
    ``junctions="hamiltonian"`` keeps ``H`` continuity everywhere.

    ``c`` is a constraint index or name, ``u`` a switching-function index or
    the control's name. ``max_nfev`` caps the right-hand-side evaluations
    of each arc's propagation, so unknowns whose trajectory runs into a
    singularity fail fast (0 for no cap). The unknowns are :class:`SingleShooting`'s,
    followed by each arc's in order. The path constraints are not watched on
    the free arcs (their penalties stay off), so a wrong structure shows up
    as a violation on a free arc, reported by :meth:`diagnostics` and in
    ``max_violation``.

    Bounded controls (:class:`~auto_optimal_control.problem.Box`) are
    supported. On the free arcs they follow their usual law: clipped where
    ``H`` is quadratic in them, bang-bang where it is linear, with the
    switches located (and the STM jumped) as in :class:`SingleShooting`. A
    control with a singular arc in the structure is the exception: on every
    free arc it holds the bound the structure gives it, and its switches are
    the ``"switch"`` entries. Its switching function is not watched there,
    since it touches zero at a singular junction (``S = S' = 0``), where
    event location is ill-conditioned; :meth:`diagnostics` reports whether
    its sign agrees with the bound held.

    On a boundary arc the control is the one that rides the limit, and on a
    singular arc the singular control; either must stay within its bounds,
    and how far it leaves them counts toward ``max_violation`` (see
    :meth:`diagnostics`). Unit-vector control sets are not supported.

    :meth:`from_penalty` builds the structure's initial guess from an
    exterior-penalty solution, and :meth:`from_smoothed` the times of
    singular arcs and switches from a smoothed problem (``eps u^2 / 2``
    added to the running cost) whose control approaches the bang-singular
    one as ``eps`` falls. A bang-bang problem with a path constraint has no
    useful penalty solution: there the penalized optimum rides the limit on
    a singular arc. Smooth it instead, solve that with exact arcs and lower
    ``eps`` by :func:`continuation`. The unknowns of the two problems match,
    so the smoothed ``v`` is a starting point for the bang-bang one.
    """

    _SIZES: ClassVar[dict[str, int]] = {"touch": 2, "singular": 2, "singular_joined": 1, "switch": 1}

    #: Junction rows of order-1 arcs from the limit's rate (Lemma J): ``dg/dt = 0``
    #: under the arriving control at an entry and the departing control at an exit.
    rate_junctions_default = True
    junction_rows_default = "lemma J"
    #: Rule R43: an order-2 arc's junctions take Lemma H2's multiplier rows, simple
    #: roots, in place of H continuity (a double root at a tangential junction).
    order2_rows_default = False
    #: Touch points of order-1 limits, at the edge of the holdable set (Lemma L).
    order1_touches_default = False         # Lemma L: degenerate at the corner (see the note)
    #: Past the edge of the holdable set, continue an exit-bound arc on the free law
    #: (rule R9 of docs/notes/structure_certificates.md).
    past_edge_default = False
    #: A segment whose end comes before its start is integrated backward, so the
    #: residual is smooth across an arc's zero width (rule R10; Lemma E, step 1).
    backward_default = True
    #: Where riding backward fails, continue the negative-width arc on the free law
    #: (rule R10b): continuous, so Newton can step back.
    backward_fallback_default = False      # rule R10b: tried, no gain (see the note)
    #: On a boundary arc ridden at run time, stop the step where the riding's held set
    #: changes (an event per control) rather than step across the kink in the flow.
    #: The flow is continuous there, so the STM carries straight through.
    held_events_default = True
    #: Rule R78 (Lemma HE): test the held-set guards at this many points inside each
    #: step, on the interpolant, as well as at its end. A control that reaches its bound
    #: and leaves it within one step has two roots there, which the ends cancel; the
    #: held set then stays fixed and the flow leaves the riding law. 0: the ends only.
    held_interior = 0
    #: Free arcs of integrator chains in closed form, with an exact STM, where the
    #: problem is certified for it (rule R23, Lemma T; ``closed_form.py``).
    closed_free_default = True

    # SingleShooting's tunables, set per instance by the solver (see SingleShooting).
    jacobian_rtol: float | None = None
    tangent_rtol: float | None = None
    tangent_junctions = False
    fast_residuals = False
    chord_updates: str | None = None
    theta_abort: float | None = None
    natural_monotonicity = False
    observer: Observer | None = None

    # The shared functions, as methods (as in SingleShooting).
    pack = pack
    unpack = unpack
    with_params = with_params
    solve_chord = solve_chord
    solve_newton = solve_newton
    solve_line_newton = solve_line_newton
    multistart = multistart
    _failed = _count_failure
    _safe = _safe_evaluation
    _try = _try_evaluation
    _safe_residual = _safe_residual
    _chord_result = _chord_result
    _failed_start = _failed_start

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike = (),
        arcs: Sequence[ArcEntry] = (),
        *,
        x0: ArrayLike | None = None,
        method: "MethodName" = "DOP853",
        rtol: float = 1e-12,
        atol: float = 1e-12,
        max_nfev: int = 200000,
        junctions: str = "auto",
        open_end: bool = False,
        nodes: int = 1,
        order1_touches: bool | None = None,
    ) -> None:
        self.kernels = kernels
        self.failures: dict[str, int] = {}     # failed evaluations by class (ShootingError.failure)
        u = _unknowns(kernels, params, x0)
        self.params, self.t0, self.fixed_tf, self.x0 = u.params, u.t0, u.fixed_tf, u.x0
        self._x0_given, self.free_states, self.n_free = u.x0_given, u.free_states, len(u.free_states)
        self.n_unknowns = u.n_unknowns
        self._rows, self._zcols, self._transversality = u.rows, u.zcols, u.transversality
        if order1_touches is None:
            order1_touches = MultiArcShooting.order1_touches_default
        self.nodes = int(nodes)
        if self.nodes < 1:
            raise ValueError("nodes must be at least 1")
        if junctions not in ("auto", "hamiltonian"):
            raise ValueError("junctions must be 'auto' or 'hamiltonian'")
        self.junctions = junctions
        self.rate_junctions = MultiArcShooting.rate_junctions_default
        #: R7's rows (for experiments): "lemma J" (rate rows at the corner, multiplier
        #: rows elsewhere), "corner" (rate rows at the corner, the regular rows or H
        #: continuity elsewhere) or "rate" (rate rows at every order-1 junction).
        self.junction_rows = MultiArcShooting.junction_rows_default
        self.order2_rows = MultiArcShooting.order2_rows_default
        self._find_edges = False
        self.past_edge = MultiArcShooting.past_edge_default
        self.backward_segments = MultiArcShooting.backward_default
        self.backward_fallback = MultiArcShooting.backward_fallback_default
        self.held_events = MultiArcShooting.held_events_default
        self.closed_free = MultiArcShooting.closed_free_default
        self._chains = _chains_of(kernels) if self.closed_free else None
        k = kernels
        self.entries = tuple(arcs)
        #: Per arc ``(kind, limit or switching function, the limit's order)`` (order 0 for
        #: a singular arc or a switch), and its held sides (``held_sides``: a singular arc's
        #: bound before and after it, 1 for the upper; empty for the others).
        self.arcs: list[tuple[str, int, int]] = []
        self.held_sides: list[tuple[int, ...]] = []
        self.events: list[tuple[str, int]] = []   # ("in" | "out" | "touch" | "legacy", arc index)
        open_arcs = {}                   # constraint -> index of its arc entered, not yet left
        self._started = set()            # arcs ridden from t0: no entry, no jump
        sides = {}                       # singular control -> [(before, after)] in order
        for item in arcs:
            kind, c, *rest = item
            if kind == "start":
                # The start is on the limit and the motion rides it from t0 (order 1: the
                # state already satisfies the one condition an entry would impose).
                if rest:
                    raise ValueError("a start entry is ('start', constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                c = int(c)
                if not k.EXACT_ARCS[c] or k.CONSTRAINT_ORDERS[c] != 1:
                    raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: only order-1 "
                                     "limits with exact arcs can be ridden from the start")
                self._started.add(len(self.arcs))
                open_arcs[c] = len(self.arcs)
                self.arcs.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
                self.held_sides.append(())
                continue
            if kind in ("enter", "exit"):
                if rest:
                    raise ValueError(f"an {kind} entry is ({kind!r}, constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                c = int(c)
                if kind == "enter":
                    if c in open_arcs:
                        raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is entered twice without an exit")
                    if not k.EXACT_ARCS[c]:
                        why = k.system.path_constraints[c].unsupported
                        raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
                    open_arcs[c] = len(self.arcs)
                    self.events.append(("in", len(self.arcs)))
                    self.arcs.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
                    self.held_sides.append(())
                else:
                    if c not in open_arcs:
                        raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is left without being entered")
                    self.events.append(("out", open_arcs.pop(c)))
                continue
            if kind in ("boundary", "touch"):
                if rest:
                    raise ValueError(f"a {kind} entry is ({kind!r}, constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                if not k.EXACT_ARCS[c]:
                    why = k.system.path_constraints[c].unsupported
                    raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
                q = k.CONSTRAINT_ORDERS[c]
                if kind == "touch" and q < 2 and not (
                        order1_touches and k.system.problem.control_sets and not k.N_SWITCHING):
                    raise ValueError("touch points are for constraints of order 2 or more "
                                     "(or order 1 with bounded controls and no bang-bang)")
                if kind == "boundary":
                    self.events += [("in", len(self.arcs)), ("out", len(self.arcs))]
                else:
                    self.events.append(("touch", len(self.arcs)))
                self.arcs.append((kind, int(c), q))
                self.held_sides.append(())
            elif kind in ("singular", "switch"):
                c = self._switching_index(c)
                joined = kind == "singular" and len(rest) == 3 and rest[2] == "joined"
                if joined:
                    rest = rest[:2]
                    if not self.arcs or self.arcs[-1][0] != "boundary":
                        raise ValueError("a joined singular arc must follow a boundary arc")
                    kind = "singular_joined"
                if kind == "singular_joined" or kind == "singular":
                    if len(rest) != 2 or any(r not in ("lower", "upper") for r in rest):
                        raise ValueError("a singular entry is ('singular', control, before, "
                                         "after), with before and after 'lower' or 'upper', "
                                         "optionally followed by 'joined'")
                    if not k.SINGULAR_ARCS[c]:
                        why = k.system.singular_unsupported[c]
                        raise ValueError(f"no singular arc for switching function {c}: {why}")
                    sides.setdefault(c, []).append(tuple(int(r == "upper") for r in rest))
                elif rest:
                    raise ValueError("a switch entry is ('switch', control)")
                self.events.append(("legacy", len(self.arcs)))
                self.arcs.append((kind, c, 0))
                self.held_sides.append(tuple(int(r == "upper") for r in rest))
            else:
                raise ValueError("arc kind must be 'boundary', 'touch', 'singular', 'switch', "
                                 f"'enter' or 'exit', got {kind!r}")
        if open_arcs and not open_end:
            raise ValueError(f"{[k.CONSTRAINT_NAMES[c] for c in open_arcs]} entered but never left")
        # Arcs still ridden at t_f (open_end): their unknowns are (t_in, pi), with no exit.
        self._open = set(open_arcs.values())
        self._legacy = any(e[0] == "legacy" for e in self.events)
        if self._legacy and self._open:
            raise ValueError("arcs open at the end are not supported with singular arcs")
        # Overlapping: an entry or a touch while another limit is ridden.
        nested, depth = False, 0
        for e in self.events:
            if e[0] != "out" and depth > 0:
                nested = True
            depth += 1 if e[0] == "in" else -1 if e[0] == "out" else 0
        if self._legacy and nested:
            raise ValueError("overlapping boundary arcs are not supported with singular arcs")
        self._nested = nested
        # The bound each control with a singular arc holds on the first free
        # arc: walk back from its first singular arc over its switches.
        self.frozen = {}
        for c, pairs in sides.items():
            flag = pairs[0][0]
            for kind, cc, _ in self.arcs:
                if cc == c and kind in ("singular", "singular_joined"):
                    break
                if cc == c and kind == "switch":
                    flag = 1 - flag
            self.frozen[c] = flag
        flags = dict(self.frozen)
        for (kind, c, _), extra in zip(self.arcs, self.held_sides, strict=True):
            if kind == "switch":
                if c not in flags:
                    raise ValueError(f"switch entries are for controls with a singular arc; "
                                     f"switching function {c} has none")
                flags[c] = 1 - flags[c]
            elif kind in ("singular", "singular_joined"):
                if extra[0] != flags[c]:
                    raise ValueError(f"switching function {c}: a singular arc entered from "
                                     f"{'upper' if extra[0] else 'lower'} follows one at "
                                     f"{'upper' if flags[c] else 'lower'}")
                flags[c] = extra[1]
        self.n_base = self.n_unknowns
        self._arc_slices = []
        off = self.n_base
        for i, (kind, _c, q) in enumerate(self.arcs):
            if kind == "boundary" and i in self._started:
                size = 0 if i in self._open else 1   # only the exit, if it has one
            else:
                size = (1 if i in self._open else 2) + q if kind == "boundary" else self._SIZES[kind]
            self._arc_slices.append(slice(off, off + size))
            off += size
        self.n_arcs_end = off
        if self.nodes > 1 and self._legacy:
            raise ValueError("nodes > 1 needs a structure of enter, exit and touch entries")
        # Multiple shooting: each stretch between events is cut into `nodes` pieces at
        # fixed fractions of it, so a node moves with the events and cannot cross one.
        self.n_nodes = (self.nodes - 1) * (len(self.events) + 1)
        off += self.n_nodes * 2 * k.N_STATES
        self.n_unknowns = off
        self._filling = None             # a list while with_nodes reads a forward sweep
        self.options = Integrator(rtol=rtol, atol=atol, method=method)
        self.switches = SwitchOptions()      # the arcs are given: the kernels' defaults
        self.max_nfev = int(max_nfev)
        #: A cap of its own on a boundary arc's right-hand-side evaluations (None: as
        #: ``max_nfev``). A riding that cannot hold its limits runs away with ever shorter
        #: steps, and only the cap ends it.
        self.boundary_max_nfev: int | None = None
        #: The same with the STM (None: as ``boundary_max_nfev``). Integrating the STM is
        #: the dear part, and its steps are those of the motion.
        self.boundary_stm_max_nfev: int | None = None
        #: Events whose time row is a tie to the next event instead (rule R39): indices
        #: into :attr:`events`. Two limits that hand over at one instant (one leaves
        #: where the other enters) share their junction; the tied event's own row
        #: (rate, multiplier or H continuity) gives way to ``t_next - t = tie_gap * T``.
        self.tied = set()
        self.tie_gap = 1e-12
        #: Fixed initial states whose derivative the Jacobian also carries, as extra
        #: columns after the unknowns' (the STM has them: no integration). Empty for
        #: a solve, whose Jacobian is square.
        self.start_columns: tuple[int, ...] = ()
        #: The parameters' columns in the Jacobian (MultiArcShooting.parameter_jacobian):
        #: dz/dp carried after the unknowns' and the start's columns, from index
        #: ``_param_offset``; off for a solve.
        self.param_columns = False
        self._param_offset = None

    def _switching_index(self, c: str | int) -> int:
        k = self.kernels
        if isinstance(c, str):
            names = [sw.control.name for sw in k.system.switching_functions]
            if c not in names:
                raise ValueError(f"{c!r} is not a bang-bang control (those are {names})")
            index = names.index(c)
        else:
            index = int(c)
        if not 0 <= index < k.N_SWITCHING:
            raise ValueError(f"switching function index {index} out of range ({k.N_SWITCHING})")
        return index

    def __repr__(self) -> str:
        k = self.kernels

        def name(kind: str, c: int) -> str:
            if kind in ("boundary", "touch"):
                return k.CONSTRAINT_NAMES[c]
            return k.system.switching_functions[c].control.name

        arcs = ", ".join(f"{kind.replace('_', ' ')} {name(kind, c)}"
                         for kind, c, _ in self.arcs)
        return (f"<MultiArcShooting {k.module.__name__}: [{arcs}], "
                f"{self.n_unknowns} unknowns, params={self.params.tolist()}>")

    # -- unknowns -----------------------------------------------------------

    def pack_arcs(
        self, base: ArrayLike, arc_values: Sequence[ArrayLike],
    ) -> NDArray[np.float64]:
        """``v`` from :class:`SingleShooting` unknowns ``base`` and, per arc,
        ``(t_in, t_out, pi)`` for a boundary arc, ``(t_c, nu)`` for a touch,
        ``(t_in, t_out)`` for a singular arc, ``t_out`` for a joined one or
        ``t_s`` for a switch."""
        parts = [np.asarray(base, dtype=float).reshape(-1)[:self.n_base]]
        for i, ((kind, _c, q), val) in enumerate(zip(self.arcs, arc_values, strict=True)):
            if kind == "boundary":
                t_in, t_out, pi = val if isinstance(val, Sequence) else np.asarray(val, dtype=float)
                pi = np.asarray(pi, dtype=float).reshape(-1)
                if pi.shape != (q,):
                    raise ValueError(f"pi must have {q} entries for an order-{q} constraint")
                # An arc open at the end has no exit time; t_out is ignored.
                if i in self._started:
                    parts.append(np.zeros(0) if i in self._open else np.array([t_out]))
                    continue
                parts.append(np.concatenate([[t_in] if i in self._open else [t_in, t_out], pi]))
            else:
                parts.append(np.asarray(val, dtype=float).reshape(self._SIZES[kind]))
        return np.concatenate(parts)

    def with_nodes(self, v: NDArray[np.float64], z_nodes: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
        """``v`` (from :meth:`pack_arcs`, or with nodes already) with the node unknowns set.

        ``z_nodes`` is ``(n_nodes, 2 n)``, in time order; by default each node
        takes the value a forward sweep from ``v`` reaches there."""
        v = np.asarray(v, dtype=float).reshape(-1)[:self.n_arcs_end]
        full = np.concatenate([v, np.zeros(self.n_nodes * 2 * self.kernels.N_STATES)])
        if not self.n_nodes:
            return full
        if z_nodes is None:
            self._filling = []
            try:
                self._evaluate_events(full, False)
                z_nodes = np.array(self._filling)
            finally:
                self._filling = None
        full[self.n_arcs_end:] = np.asarray(z_nodes, dtype=float).reshape(-1)
        return full

    def nodes_of(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        """The node values ``(n_nodes, 2 n)`` in ``v``."""
        return np.asarray(v, dtype=float)[self.n_arcs_end:].reshape(self.n_nodes, -1)

    def unpack_arcs(self, v: ArrayLike) -> list[UnpackedArc]:
        """Per arc, ``(t_in, t_out, pi)``, ``(t_c, nu)``, ``(t_in, t_out)``, or
        ``t_out`` (joined singular) or ``t_s`` (switch)."""
        v = np.asarray(v, dtype=float).reshape(-1)
        out: list[UnpackedArc] = []
        for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices, strict=True)):
            w = v[sl]
            if kind == "boundary" and i in self._started:
                out.append((self.t0, np.nan if i in self._open else w[0], np.zeros(self.arcs[i][2])))
            elif kind == "boundary" and i in self._open:
                out.append((w[0], np.nan, w[1:].copy()))
            elif kind == "boundary":
                out.append((w[0], w[1], w[2:].copy()))
            elif kind in ("switch", "singular_joined"):
                out.append(w[0])
            else:
                out.append((w[0], w[1]))
        return out

    # -- the system ---------------------------------------------------------

    def _free_arc(self, t: float, z: NDArray[np.float64], flags: Mapping[int, int]) -> NDArray[np.intc] | None:
        """The mode flags at the start of a free arc: from the signs of the
        mode functions, with the controls that have singular arcs at ``flags``."""
        k = self.kernels
        if not k.N_MODES:
            return None
        arc = np.array(k.initial_arc(t, z, self.params), dtype=np.intc)
        for c, flag in flags.items():
            arc[c] = flag
        return arc

    def _free_hamiltonian(
        self, t: float, z: NDArray[np.float64], flags: Mapping[int, int], grad: bool = True,
    ) -> tuple[float, float, NDArray[np.float64]]:
        """``(H, dH/dt, dH/dz)`` on a free arc, with the held controls at their bounds
        (without ``grad``, zero derivatives: not computed).

        ``H`` is linear in a bang-bang control ``u`` with coefficient ``S``,
        so ``H(u_held) = H(u*) + S (u_held - u*)``, and the law ``u*`` and
        the bounds are piecewise constant in ``z``."""
        k, p = self.kernels, self.params
        ham = k.hamiltonian(t, z, p)
        h_t, h_z = k.hamiltonian_gradient(t, z, p) if grad else (0.0, np.zeros(k.N_Z))
        if not flags:
            return ham, h_t, h_z
        s = k.switching(t, z, p)
        if grad:
            st, sz, _ = k.switching_gradient(t, z, p)
        else:
            st, sz = np.zeros(k.N_SWITCHING), np.zeros((k.N_SWITCHING, k.N_Z))
        u = k.control(t, z, p)
        lo, hi = k.control_bounds(t, z, p)
        controls = list(k.system.controls)
        for c, flag in flags.items():
            j = controls.index(k.system.switching_functions[c].control)
            du = (hi[j] if flag else lo[j]) - u[j]
            if du:
                ham = ham + s[c] * du
                if grad:
                    h_t = h_t + st[c] * du
                    h_z = h_z + sz[c] * du
        return ham, h_t, h_z

    #: Rule R60 (Lemma T''): boundary arcs whose limits all bound one chain state each
    #: are integrated in closed form (needs the closed-form free arcs, R23).
    pinned_riding = False

    def _pins_of(self, c: int) -> tuple[int, ...] | None:
        """The chains pinned by riding arc ``c`` (Lemma T''), or None if the arc is not
        of that kind or R60 is off."""
        if not self.pinned_riding or self._chains is None or not self._chains.pinned_of:
            return None
        cache = self.__dict__.setdefault("_pins_cache", {})
        if c not in cache:
            of = self._chains.pinned_of
            pins = [of[cc] for cc in self.kernels.arc_constraints(c)]
            known = [j for j in pins if j is not None]
            cache[c] = None if len(known) != len(pins) else tuple(sorted(set(known)))
        return cache[c]

    def _segment(
        self,
        kind: str | None,
        c: int | None,
        ta: float,
        dta: NDArray[np.float64],
        z: NDArray[np.float64],
        d: NDArray[np.float64],
        tb: float,
        dtb: NDArray[np.float64],
        jac: bool,
        cost: bool = False,
        flags: Mapping[int, int] | None = None,
    ) -> "tuple[ArcPropagation, NDArray[np.float64]]":
        """Propagate a free (``kind is None``), boundary or singular arc; chain ``D = dz/dv``."""
        k, p = self.kernels, self.params
        if tb == ta:
            # Two events at one instant (touches seeded at one sample, as by symmetry):
            # the flow over no time is the identity, and its derivatives in the end
            # times are +-F there, the limit of the positive widths.
            if kind is None:
                f = (self._chains.rhs(z, p) if self._chains is not None and not flags
                     else k.rhs_arc(ta, z, p, self._free_arc(ta, z, flags or {})
                                    if k.N_MODES else None))
            else:
                assert c is not None, "a boundary or singular arc names its limit or switch"
                f = k.boundary_rhs(c, ta, z, p) if kind == "boundary" else k.singular_rhs(c, ta, z, p)
            r = PropagationSuccess(t=ta, z=np.array(z, dtype=float), stm=np.eye(len(z)) if jac else None,
                                   cost=0.0 if cost else None, dz_dp=None, dz_dt1=f, nfev=0)
            if jac:
                d = d + np.outer(f, dtb - dta)
            return r, d
        if not tb > ta and not (self.backward_segments and tb < ta):
            raise ShootingError(f"arc times out of order: {ta} then {tb}", "negative_width")
        with_p = bool(jac and self.param_columns)
        if with_p and kind not in (None, "boundary"):
            raise ShootingError("no parameter sensitivities on a singular arc", "other")
        stm_rtol = self.jacobian_rtol if jac else None
        pins = self._pins_of(c) if kind == "boundary" and c is not None and not with_p else None
        try:
            if kind is None and self._chains is not None and not flags and not with_p:
                r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost)
                fa = self._chains.rhs(z, p)
            elif kind is None:
                arc = self._free_arc(ta, z, flags or {})
                o = self.options
                r = k.propagate(ta, z, tb, p, stm=jac, cost=cost, arc=arc, frozen=sorted(flags or {}),
                                max_nfev=self.max_nfev, stm_rtol=stm_rtol, param_sensitivity=with_p,
                                method=o.method, rtol=o.rtol, atol=o.atol,
                                constraint_events=False)         # the arcs are given
                fa = k.rhs_arc(ta, z, p, r.arc0 if k.N_MODES else None)
            elif pins is not None and self._chains is not None:
                # Rule R60 (Lemma T''): every limit ridden bounds one chain state, so the
                # arc is the closed-form free flow with those chains' controls at 0.
                r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost, pinned=pins)
                fa = self._chains.rhs(z, p, pins)
            elif kind == "boundary":
                assert c is not None, "a boundary arc names its limit set"
                cap = ((self.boundary_stm_max_nfev if jac else None) or self.boundary_max_nfev
                       or self.max_nfev)
                o = self.options
                r = k.propagate_boundary(
                    c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=cap, held_events=self.held_events,
                    stm_rtol=stm_rtol, param_sensitivity=with_p,
                    tangent_rtol=self.tangent_rtol if jac and not with_p else None,
                    held_interior=int(self.held_interior) if self.held_events and self.held_interior else 0,
                    method=o.method, rtol=o.rtol, atol=o.atol)
                fa = k.boundary_rhs(c, ta, z, p)
            else:
                assert c is not None, "a singular arc names its switch"
                o = self.options
                r = k.propagate_singular(c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=self.max_nfev,
                                         method=o.method, rtol=o.rtol, atol=o.atol)
                fa = k.singular_rhs(c, ta, z, p)
        except RuntimeError as exc:
            if kind == "boundary" and c is not None and self._find_edges:
                edge = self._riding_edge(c, ta, z, tb)
                if edge is not None:
                    raise EdgeReachedError(f"riding failed past {edge} on [{ta}, {tb}]: {exc}",
                                           edge, ta, tb) from exc
            if kind == "boundary" and tb < ta and self.backward_fallback:
                # Rule R10b: a negative-width arc is no answer, so its residual only has
                # to be continuous for Newton to step back. Riding backward is the
                # smooth extension (Lemma E) where riding exists; where it does not,
                # the free law from the same state agrees with it at zero width.
                return self._segment(None, None, ta, dta, z, d, tb, dtb, jac, cost, flags or {})
            failure = {None: "free_failed", "boundary": "riding_failed"}.get(kind, "singular_failed")
            if tb < ta:
                failure += " backward"
            raise ShootingError(f"propagation failed on [{ta}, {tb}]: {exc}", failure) from exc
        if isinstance(r, ArcFailure):
            raise ShootingError(f"propagation failed with status {int(r.reason)}",
                                {None: "free_failed", "boundary": "riding_failed"}.get(
                                    kind, "singular_failed"))
        if jac:
            phi = r.stm
            assert phi is not None, "an STM is asked for with jac"
            d = phi @ d + np.outer(r.dz_dt1, dtb) - np.outer(phi @ fa, dta)
            if with_p:
                # Lemma RP (and Psi on a free arc): the parameters' own part of the flow.
                d[:, self._param_offset:] += np.asarray(r.dz_dp, dtype=float)
        return r, d

    def event_times(self, v: NDArray[np.float64]) -> list[float]:
        """The junction times of ``v`` in the order of ``self.events``."""
        v = np.asarray(v, dtype=float)
        out = []
        for ev, i in self.events:
            w = v[self._arc_slices[i]]
            at = (0 if i in self._started else 1) if ev == "out" else 0
            out.append(float(w[at]))
        return out

    def in_order(self, v: NDArray[np.float64], tol: float = 0.0) -> bool:
        """Whether ``v``'s junctions come in the order of the structure (with
        :attr:`backward_segments` the residual is defined either way), up to ``tol``
        of ``T``: junctions closer than that are coincident, in either order."""
        _x0, _lam0, _nu, tf = self.unpack(v)
        times = [self.t0, *self.event_times(v), tf]
        slack = tol * (tf - self.t0)
        return all(b >= a - slack for a, b in pairwise(times))

    def _arc_id(self, active: AbstractSet[int]) -> int | None:
        """The kernels' arc id for the set of constraints ``active`` (None: free)."""
        if not active:
            return None
        if len(active) == 1:
            return next(iter(active))
        return self.kernels.boundary_set(sorted(active))

    def _riding_edge(self, c: int, ta: float, z: NDArray[np.float64], tb: float, rounds: int = 30) -> float | None:
        """The last time in ``[ta, tb]`` to which riding ``c`` from ``(ta, z)`` propagates
        (by bisection), or None if it fails at once."""
        k, p = self.kernels, self.params
        z = np.asarray(z, dtype=float)[:2 * k.N_STATES]
        lo, hi = ta, tb
        for _ in range(rounds):
            mid = 0.5 * (lo + hi)
            try:
                k.propagate_boundary(c, ta, z, mid, p, max_nfev=self.boundary_max_nfev or self.max_nfev,
                                     method=self.options.method, rtol=self.options.rtol,
                                     atol=self.options.atol)
                lo = mid
            except RuntimeError:
                hi = mid
            if hi - lo <= 1e-9 * max(1.0, abs(tb - ta)):
                break
        return lo if lo > ta else None

    def pull_in_exits(self, v: NDArray[np.float64], max_rounds: int = 6) -> NDArray[np.float64] | None:
        """``v`` with boundary arcs' exits moved back to where their riding stops being
        feasible, or None if nothing moved or it still does not propagate.

        By Lemma I of ``docs/notes/structure_certificates.md`` an arc lies where its
        limits can be held, so an exit past the edge of that set is no answer's; the
        exit is pulled to just inside the edge, where Lemma J's exit row is valid."""
        v = np.asarray(v, dtype=float).copy()
        moved = False
        self._find_edges = True
        try:
            for _ in range(max_rounds):
                try:
                    self.residual(v)
                    return v if moved else None
                except EdgeReachedError as e:
                    span = max(1.0, abs(e.tb))
                    hit = None
                    for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices, strict=True)):
                        if kind != "boundary" or i in self._open:
                            continue
                        at = sl.start if i in self._started else sl.start + 1
                        if abs(v[at] - e.tb) <= 1e-9 * span:
                            hit = at
                            break
                    if hit is None:
                        return None
                    v[hit] = e.t_edge - 1e-6 * (e.t_edge - e.ta)
                    moved = True
                except ShootingError:
                    return None
            return None
        finally:
            self._find_edges = False

    def _rate_row_here(
        self, kind: str, q: int, ride_id: int | None, c: int, t: float, z: NDArray[np.float64],
    ) -> bool:
        """Rule R7: whether a junction of order-1 limit ``c`` takes the rate row
        ``dg/dt = 0`` under the control off the arc. Lemma J makes that row necessary at
        every such junction, but under a free law clipped at a bound it is flat in the
        costates, so Newton cannot use it. It is used where it is needed and well
        posed: where the riding control (of arc ``ride_id``) is at the corner of the box
        for ``c``, every control that moves ``dg/dt`` at a bound (Lemma K). Elsewhere
        the regular rows (``mu = 0``, or ``H`` continuity) are kept."""
        if not (self.rate_junctions and kind == "boundary" and q == 1
                and self.junctions == "auto" and not self.kernels.N_SWITCHING
                and self.kernels.system.problem.control_sets and ride_id is not None):
            return False
        if self.junction_rows == "rate":
            return True
        g = self._control_matrix()
        if g is None:
            return False
        # In C: a = G^T dN_c/dx moves dg/dt; every such control must hold a bound.
        return self.kernels.rate_corner(ride_id, c, t, z, self.params, g)

    def _multiplier_row_here(self, kind: str, q: int) -> bool:
        """Rule R7, off the corner: whether an order-1 junction takes a multiplier row
        (``mu = 0`` at an exit, ``mu = pi`` at an entry) in place of ``H`` continuity.
        Under C2 these hold at every junction where the riding control is not at the
        corner (Lemma J); the caller has already checked for the corner.

        Rule R43: an order-2 arc's junctions take the multiplier rows of Lemma H2,
        ``mu(t_out-) = 0`` at the exit and ``mu(t_in+) = pi_2`` at the entry (``pi_2`` the
        jump's coefficient of the gradient of dg/dt), in place of ``H`` continuity. With
        the control continuous at a junction (Lemma J), ``H`` continuity is quadratic in
        the control's mismatch there, a double root on which Newton converges only
        linearly; the multiplier rows are simple roots."""
        if not (self.rate_junctions and self.junction_rows == "lemma J"
                and kind == "boundary" and self.junctions == "auto"
                and not self.kernels.N_SWITCHING
                and self.kernels.system.problem.control_sets
                and self._control_matrix() is not None):
            return False
        return q == 1 or (q == 2 and self.order2_rows)

    #: ``df/du`` at the parameters (None where it is not constant), set on first use.
    _G: NDArray[np.float64] | None

    def _control_matrix(self) -> NDArray[np.float64] | None:
        """``df/du``, constant by certificate C1, or None if it is not."""
        if not hasattr(self, "_G"):
            # The symbolic work is done once per kernels, not once per structure tried.
            k = self.kernels
            if not hasattr(k, "_control_matrix_fn"):
                import sympy as sp
                prob = k.system.problem
                g = sp.Matrix(prob.dynamics).jacobian(list(prob.controls))
                if any(e.free_symbols & (set(prob.states) | set(prob.controls)) for e in g):
                    k._control_matrix_fn = None
                else:
                    k._control_matrix_fn = (sp.lambdify(list(k.system.params), g, "numpy"), g.shape)
            if k._control_matrix_fn is None:
                self._G = None
            else:
                fn, shape = k._control_matrix_fn
                self._G = np.ascontiguousarray(np.array(fn(*self.params), dtype=float)
                                               .reshape(shape))
        return self._G

    def _regular_junction(self, kind: str, q: int, side: int | None, t: float, z: NDArray[np.float64]) -> bool:
        """Whether a boundary arc's junction drops ``H`` continuity: an order-1
        limit when ``H`` is regular (strictly convex, or convex with clipped
        controls: no bang-bang) and the controls on the free side, ``side`` (its arc id),
        are strictly inside their bounds at ``(t, z)``. There the control and
        the costates are continuous (Jacobson, Lele & Speyer 1971): the state
        arrives tangentially, so ``dg/dt = 0`` at the entry, and ``mu``
        vanishes at the exit. Both have simple roots, where ``H`` continuity
        and ``g = 0`` alone have double ones (Newton then converges only
        linearly). A control still at its bound at the junction jumps there
        instead, and ``H`` continuity is kept. ``junctions="hamiltonian"``
        keeps it everywhere."""
        if not (kind == "boundary" and q == 1 and self.junctions == "auto"
                and not self.kernels.N_SWITCHING):
            return False
        k, p = self.kernels, self.params
        if not k.system.problem.control_sets or self.tangent_junctions:
            return True
        return k.interior_controls(side, t, z, p)

    def _rate_of(
        self, c: int, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int], grad: bool = True,
    ) -> tuple[float, float, NDArray[np.float64]]:
        """``(dg_c/dt, its t-derivative, its z-gradient)`` along the free arc
        (``arc_id`` None) or a boundary arc, for a time-invariant limit. Without
        ``grad`` (a residual alone) the derivatives are zero (not computed)."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        if arc_id is None:
            f = k.rhs_arc(t, z, p, self._free_arc(t, z, flags)) if k.N_MODES else k.rhs(t, z, p)
        else:
            f = k.boundary_rhs(arc_id, t, z, p)
        if not grad:
            _, n_x = k.tangency_first(c, t, z, p)
            return float(n_x[0] @ f[:n]), 0.0, np.zeros(k.N_Z)
        _, n_x, n_xx, n_xt = k.tangency_gradient(c, t, z, p)
        if arc_id is None:
            a = (k.jacobian(t, z, p, arc=self._free_arc(t, z, flags)) if k.N_MODES
                 else k.jacobian(t, z, p))
        else:
            a = k.boundary_jacobian(arc_id, t, z, p)
        gx = n_x[0]
        val = float(gx @ f[:n])
        gz = gx @ a[:n]
        gz[:n] += n_xx[0] @ f[:n]
        # The t-derivative at fixed z, exact: N_xt F + N_x F_t, with F_t generated (zero
        # for an autonomous problem, as N_xt is for a time-invariant limit).
        if arc_id is None:
            ft = k.dfdt(t, z, p, self._free_arc(t, z, flags) if k.N_MODES else None)
        else:
            ft = k.boundary_dfdt(arc_id, t, z, p)
        gt = float(np.asarray(n_xt, dtype=float)[0] @ f[:n] + gx @ np.asarray(ft, dtype=float)[:n])
        return val, gt, gz

    def _multiplier_of(
        self, arc_id: int, c: int, t: float, z: NDArray[np.float64], grad: bool = True,
    ) -> tuple[float, float, NDArray[np.float64]]:
        """``(mu_c, dmu_c/dt, dmu_c/dz)`` of constraint ``c`` on arc ``arc_id``; without
        ``grad`` the derivatives (a riding sensitivity solve) are zero (not computed)."""
        k, p = self.kernels, self.params
        mu = np.atleast_1d(k.boundary_multiplier(arc_id, t, z, p))
        i = list(k.arc_constraints(arc_id)).index(c)
        if not grad:
            return float(mu[i]), 0.0, np.zeros(k.N_Z)
        mt, mz = k.boundary_multiplier_gradient(arc_id, t, z, p)
        return float(mu[i]), float(mt[i]), mz[i]

    def _rate_p(
        self, c: int, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
    ) -> NDArray[np.float64]:
        """``d/dp`` of ``dg_c/dt = N_x F`` at fixed ``(t, z)`` along the free arc (``arc_id``
        None) or a boundary arc: ``N_xp^T F + N_x F_p`` (NP,), from the generated kernels."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        _, n_x = k.tangency_first(c, t, z, p)
        _, n_xp = k.tangency_pgradient(c, t, z, p)
        if arc_id is None:
            arc = self._free_arc(t, z, flags)
            f = k.rhs_arc(t, z, p, arc) if k.N_MODES else k.rhs(t, z, p)
            fp = k.dfdp(t, z, p, arc)
        else:
            f, fp = k.boundary_rhs(arc_id, t, z, p), k.boundary_dfdp(arc_id, t, z, p)
        f, fp = np.asarray(f, dtype=float), np.asarray(fp, dtype=float)
        return n_xp[0].T @ f[:n] + np.asarray(n_x, dtype=float)[0] @ fp[:n]

    def _multiplier_p(self, arc_id: int, c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """``dmu_c/dp`` (NP,) on boundary arc ``arc_id`` at fixed ``(t, z)``."""
        k = self.kernels
        i = list(k.arc_constraints(arc_id)).index(c)
        return k.boundary_multiplier_pgradient(arc_id, t, z, self.params)[i]

    def _hamiltonian_p(
        self, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int],
    ) -> NDArray[np.float64]:
        """``dH/dp`` (NP,) at fixed ``(t, z)`` on the free arc (``arc_id`` None) or a boundary
        arc, as :meth:`_set_hamiltonian` writes ``H``."""
        k = self.kernels
        if arc_id is None:
            if flags:
                raise ShootingError("no parameter Jacobian with held bang-bang controls",
                                    "other")
            return k.hamiltonian_pgradient(t, z, self.params)
        return k.hamiltonian_pgradient(t, z, self.params, boundary=arc_id)

    def parameter_jacobian(
        self, v: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(R(v), dR/dv, dR/dp)``, both exact: the parameters' columns carried through
        the evaluation with the unknowns' (Lemmas RP and PS: ``Psi`` on every segment, the
        jumps' ``N_xp``, each junction row's own parameter gradient, the boundary kernel's
        ``dR/dp``, and the symbolic start, initial and fixed final times). Raises
        :class:`ShootingError` for what it does not cover (singular arcs, switches, held
        bang-bang controls, riding past an edge)."""
        saved = self.param_columns
        self.param_columns = True
        try:
            res, jac, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
        finally:
            self.param_columns = saved
            self._param_offset = None
        po = self.n_unknowns + len(self.start_columns)
        return res, jac[:, :self.n_unknowns], jac[:, po:]

    def _set_hamiltonian(
        self, arc_id: int | None, t: float, z: NDArray[np.float64], flags: Mapping[int, int], grad: bool = True,
    ) -> tuple[float, float, NDArray[np.float64]]:
        """``(H, dH/dt, dH/dz)`` on the free arc (``arc_id`` None) or a boundary arc;
        without ``grad`` the derivatives are zero (not computed)."""
        k, p = self.kernels, self.params
        if arc_id is None:
            return self._free_hamiltonian(t, z, flags, grad)
        if not grad:
            return k.boundary_hamiltonian(arc_id, t, z, p), 0.0, np.zeros(k.N_Z)
        h_t, h_z = k.hamiltonian_gradient(t, z, p, boundary=arc_id)
        return k.boundary_hamiltonian(arc_id, t, z, p), h_t, h_z

    def _evaluate_events(
        self, v: NDArray[np.float64], jac: bool, record: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
        """The residual over boundary arcs and touch points that may overlap.

        Between consecutive events the active limits are fixed and the
        segment follows their kernels (free, one limit, or a set ridden at
        once). Entering a limit adds its tangency conditions, the costate
        jump ``-dN/dx^T pi`` and ``H`` continuity; leaving one adds ``H``
        continuity; a touch point adds ``g = g' = 0`` and its jump.
        """
        k, p = self.kernels, self.params
        # With param_columns (and the Jacobian) the parameters' columns come last: dz/dp
        # is carried with dz/dv, each row adds its own dR/dp, and the start, t0 and a fixed
        # tf move with the parameters as their symbolic expressions say.
        with_p = bool(jac and self.param_columns)
        po = self.n_unknowns + len(self.start_columns)
        npc = k.N_PARAMS if with_p else 0
        n, n_vec = k.N_STATES, po + npc
        self._param_offset = po if with_p else None
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        m = self.n_free
        d0 = np.zeros((2 * n, n_vec))
        d0[self.free_states, np.arange(m)] = 1.0
        d0[n + np.arange(n), m + np.arange(n)] = 1.0
        # The fixed start states differentiated too (columns after the unknowns).
        d0[list(self.start_columns), self.n_unknowns + np.arange(len(self.start_columns))] = 1.0
        # (no parameters' columns: their gradients are empty)
        dx0p, t0p, tfp = k.start_gradients(p) if with_p else (np.zeros((n, 0)), np.zeros(0), np.zeros(0))
        if with_p:
            fixed = np.setdiff1d(np.arange(n), self.free_states)
            if not self._x0_given:           # a given start does not move with them
                d0[fixed, po:] = dx0p[fixed]

        def pcol(vp: NDArray[np.float64]) -> NDArray[np.float64]:
            """A row's explicit parameter part, as a full gradient row."""
            e = np.zeros(n_vec)
            if with_p:
                e[po:] = vp
            return e

        def unit(j: int) -> NDArray[np.float64]:
            e = np.zeros(n_vec)
            e[j] = 1.0
            return e

        rows, grads, segments = [], [], []
        limit_rows = []                # (index in rows, c): the rows holding g_c (Lemma OF)
        starts = []                    # per segment: dz/dv at its start, dt/dv of its ends
        dt0 = np.zeros(n_vec)
        if with_p:
            dt0[po:] = t0p
        z, d, t, dt = z0, d0, self.t0, dt0
        flags = dict(self.frozen)
        active = {self.arcs[i][1] for i in self._started}
        node_index = [0]

        def stretch(
            seg: str | None,
            aid: int | None,
            t: float,
            dt: NDArray[np.float64],
            z: NDArray[np.float64],
            d: NDArray[np.float64],
            t_end: float,
            d_end: NDArray[np.float64],
        ) -> "tuple[ArcPropagation, NDArray[np.float64]]":
            """From ``(t, z)`` to ``t_end``, through the stretch's nodes."""
            ta, dta = t, dt
            for j in range(1, self.nodes):
                frac = j / self.nodes
                t_j, d_j = ta + frac * (t_end - ta), (1 - frac) * dta + frac * d_end
                d_in = d
                r, d = self._segment(seg, aid, t, dt, z, d, t_j, d_j, jac, record, flags)
                segments.append((seg, aid, t, t_j, z, dict(flags) if aid is None else None, r))
                starts.append((d_in, dt, d_j))
                start = self.n_arcs_end + 2 * n * node_index[0]
                node_index[0] += 1
                if self._filling is not None:
                    self._filling.append(r.z.copy())
                    z = r.z
                else:
                    z_next = v[start:start + 2 * n]
                    rows.extend(r.z - z_next)
                    if jac:
                        g_mat = d.copy()
                        g_mat[np.arange(2 * n), start + np.arange(2 * n)] -= 1.0
                        grads.extend(g_mat)
                        d = np.zeros((2 * n, n_vec))
                        d[np.arange(2 * n), start + np.arange(2 * n)] = 1.0
                    else:
                        grads.extend([None] * (2 * n))
                    z = z_next.copy()
                t, dt = t_j, d_j
            d_in = d
            r, d = self._segment(seg, aid, t, dt, z, d, t_end, d_end, jac, record, flags)
            segments.append((seg, aid, t, t_end, z, dict(flags) if aid is None else None, r))
            starts.append((d_in, dt, d_end))
            return r, d

        def event_time(j: int) -> tuple[float, NDArray[np.float64]]:
            ev_j, i_j = self.events[j]
            sl_j = self._arc_slices[i_j]
            at_j = (0 if i_j in self._started else 1) if ev_j == "out" else 0
            return float(v[sl_j][at_j]), unit(sl_j.start + at_j)

        def tie_row(j: int, t_ev: float, d_ev: NDArray[np.float64], back: bool = False) -> None:
            # Rule R39: this event and the next (or, ``back``, the one before) are one
            # junction, a hair apart.
            # tie_gap (tf - t0): t0 and a fixed tf move with the parameters.
            tie_p = (pcol(-self.tie_gap * ((0.0 if k.FREE_FINAL_TIME else tfp) - t0p))
                     if with_p else 0.0)
            if back:
                t_prev, d_prev = event_time(j - 1)
                rows.append(t_ev - t_prev - self.tie_gap * (tf - self.t0))
                grads.append(d_ev - d_prev + tie_p if jac else None)
            else:
                t_next, d_next = event_time(j + 1)
                rows.append(t_next - t_ev - self.tie_gap * (tf - self.t0))
                grads.append(d_next - d_ev + tie_p if jac else None)

        # A tie replaces an event's H continuity or rate row, never its multiplier row:
        # that one is the control's continuity at the junction (Lemma J), which a
        # hand-over keeps. When the earlier event's row is a multiplier row, the tie
        # moves to the later event; when both are, the two are not one junction.
        tie_pending = None
        self.tie_rows = []

        for j_ev, (ev, i) in enumerate(self.events):
            kind, c, q = self.arcs[i]
            sl = self._arc_slices[i]
            w = v[sl]
            if ev == "out":
                at = 0 if i in self._started else 1
                t_ev, d_ev = w[at], unit(sl.start + at)
            else:
                t_ev, d_ev = w[0], unit(sl.start)
            tied_here = j_ev in self.tied and j_ev + 1 < len(self.events)
            tied_back = tie_pending == j_ev - 1 and j_ev >= 1
            aid = self._arc_id(active)
            seg = None if aid is None else "boundary"
            try:
                r, d = stretch(seg, aid, t, dt, z, d, t_ev, d_ev)
            except (ShootingError, EdgeReachedError):
                # Riding past the edge of the holdable set (Lemma I) has no control. Up
                # to an exit there, R7's row is -margin under the corner control; past
                # it the motion continues on that control's free law (rule R9), so the
                # residual is defined on both sides and crosses zero at the edge.
                if not (self.past_edge and ev == "out" and kind == "boundary" and q == 1
                        and active == {c} and self.nodes == 1):
                    raise
                if with_p:
                    raise ShootingError("no parameter Jacobian past a riding edge", "other") from None
                t_e = self._riding_edge(c, t, z, t_ev)
                if t_e is None:
                    raise
                zero = np.zeros(n_vec)
                d_in = d
                r1, d = self._segment("boundary", c, t, dt, z, d, t_e, zero, jac, record, flags)
                segments.append(("boundary", c, t, t_e, z, None, r1))
                starts.append((d_in, dt, zero))
                d_in = d
                r, d = self._segment(None, None, t_e, zero, r1.z, d, t_ev, d_ev, jac, record,
                                     flags)
                segments.append((None, None, t_e, t_ev, r1.z, dict(flags), r))
                starts.append((d_in, zero, d_ev))
            z = r.z
            t, dt = t_ev, d_ev
            if ev == "out":
                after = self._arc_id(active - {c})
                rate_here = self._rate_row_here(kind, q, aid, c, t, z)
                mult_here = not rate_here and (self._regular_junction(kind, q, after, t, z)
                                               or self._multiplier_row_here(kind, q))
                if (tied_here or tied_back) and mult_here:
                    tied_here, tie_pending = False, (j_ev if tied_here else None)
                    tied_back = False
                if tied_here or tied_back:
                    tie_row(j_ev, t, dt, back=tied_back)
                    self.tie_rows.append(("out", "rate" if rate_here else "H"))
                elif rate_here:
                    # The departure is tangential: under the control that follows the
                    # exit, dg/dt = 0 (Lemma J). At the edge of the holdable set, with
                    # the riding control at the box's corner, it holds with mu_c > 0,
                    # where mu_c = 0 cannot (Lemma K).
                    val, gt, gz = self._rate_of(c, after, t, z, flags, grad=jac)
                    rows.append(val)
                    grads.append(gt * d_ev + gz @ d
                                 + (pcol(self._rate_p(c, after, t, z, flags)) if with_p else 0.0)
                                 if jac else None)
                elif mult_here:
                    # mu_c vanishes at the exit of an order-1 limit: when H is regular,
                    # and, under C2, at every exit off the corner, where a control that
                    # moves dg/dt is interior on the arc and continuity of the control
                    # forces mu_c a_k = 0 (Lemma J). A simple root, where H continuity
                    # has a double one.
                    assert aid is not None, "an exit leaves an arc"
                    val, mt, mz = self._multiplier_of(aid, c, t, z, grad=jac)
                    rows.append(val)
                    grads.append(mt * d_ev + mz @ d
                                 + (pcol(self._multiplier_p(aid, c, t, z)) if with_p else 0.0)
                                 if jac else None)
                else:
                    h1, h1t, h1z = self._set_hamiltonian(aid, t, z, flags, grad=jac)
                    h2, h2t, h2z = self._set_hamiltonian(after, t, z, flags, grad=jac)
                    rows.append(h1 - h2)
                    grads.append((h1t - h2t) * d_ev + (h1z - h2z) @ d
                                 + (pcol(self._hamiltonian_p(aid, t, z, flags)
                                         - self._hamiltonian_p(after, t, z, flags))
                                    if with_p else 0.0) if jac else None)
                active.discard(c)
                continue
            n_v = k.tangency(c, t, z, p)
            n_xx = n_xt = None
            if jac:
                n_t, n_x, n_xx, n_xt = k.tangency_gradient(c, t, z, p)
            else:
                n_t, n_x = k.tangency_first(c, t, z, p)
            n_p_, n_xp_ = (k.tangency_pgradient(c, t, z, p) if with_p
                           else (np.zeros((len(n_v), 0)), np.zeros((len(n_v), n, 0))))
            for r_ in range(1 if kind == "touch" and q == 1 else 2 if kind == "touch" else q):
                if r_ == 0:
                    limit_rows.append((len(rows), c))
                rows.append(n_v[r_])
                grads.append(n_t[r_] * d_ev + n_x[r_] @ d[:n] + (pcol(n_p_[r_]) if with_p else 0.0)
                             if jac else None)
            if kind == "touch" and q == 1:
                # An order-1 touch (Lemma L): at the edge, with the control at the corner on
                # both sides, the one-sided rates are both -margin, so dg/dt = 0 under the
                # arriving control.
                val, gt, gz = self._rate_of(c, aid, t, z, flags, grad=jac)
                rows.append(val)
                grads.append(gt * d_ev + gz @ d
                             + (pcol(self._rate_p(c, aid, t, z, flags)) if with_p else 0.0)
                             if jac else None)
            used = slice(0, 1) if kind == "touch" else slice(0, q)
            mult = w[1:2] if kind == "touch" else w[len(w) - q:]
            mult_cols = ([sl.start + 1] if kind == "touch"
                         else list(range(sl.stop - q, sl.stop)))
            zp = z.copy()
            zp[n:] -= n_x[used].T @ mult
            dp = d
            if jac:
                assert n_xx is not None and n_xt is not None
                dp = d.copy()
                for r_, mu in enumerate(mult):
                    dp[n:] -= mu * (n_xx[r_] @ d[:n] + np.outer(n_xt[r_], d_ev))
                    if with_p:
                        dp[n:, po:] -= mu * n_xp_[r_]
                dp[n:, mult_cols] -= n_x[used].T
            if kind == "boundary":
                after = self._arc_id(active | {c})
                rate_here = (self._rate_row_here(kind, q, after, c, t, zp)
                             or self._regular_junction(kind, q, aid, t, z))
                mult_here = not rate_here and self._multiplier_row_here(kind, q)
                if (tied_here or tied_back) and mult_here:
                    tied_here, tie_pending = False, (j_ev if tied_here else None)
                    tied_back = False
                if tied_here or tied_back:
                    tie_row(j_ev, t, dt, back=tied_back)
                    self.tie_rows.append(("in", "rate" if rate_here else "H"))
                elif rate_here:
                    # The arrival is tangential: g peaks there along the arc
                    # before, so dg/dt = 0 (a simple root in t_in, where g = 0
                    # alone has a double one).
                    val, gt, gz = self._rate_of(c, aid, t, z, flags, grad=jac)
                    rows.append(val)
                    grads.append(gt * d_ev + gz @ d
                                 + (pcol(self._rate_p(c, aid, t, z, flags)) if with_p else 0.0)
                                 if jac else None)
                elif mult_here:
                    # Off the corner, under C2, the entry carries mu_c(t_in+) = pi: a
                    # control that moves dg/dt is interior on the arc, and continuity of
                    # the control at the junction forces (mu_c - pi) a_k = 0 (Lemma J).
                    # Order 1: pi; order 2 (R43, Lemma H2): pi_2, the second coefficient.
                    assert after is not None, "an entry starts an arc"
                    val, mt, mz = self._multiplier_of(after, c, t, zp, grad=jac)
                    rows.append(val - float(mult[q - 1]))
                    if jac:
                        g_ = mt * d_ev + mz @ dp
                        if with_p:
                            g_ = g_ + pcol(self._multiplier_p(after, c, t, zp))
                        g_[mult_cols[q - 1]] -= 1.0
                        grads.append(g_)
                    else:
                        grads.append(None)
                else:
                    # H continuous at the entry: H(before, z-) = H(after, z+).
                    h1, h1t, h1z = self._set_hamiltonian(aid, t, z, flags, grad=jac)
                    h2, h2t, h2z = self._set_hamiltonian(after, t, zp, flags, grad=jac)
                    rows.append(h1 - h2)
                    grads.append((h1t - h2t) * d_ev + h1z @ d - h2z @ dp
                                 + (pcol(self._hamiltonian_p(aid, t, z, flags)
                                         - self._hamiltonian_p(after, t, zp, flags))
                                    if with_p else 0.0) if jac else None)
                active.add(c)
            z = zp
            if jac:
                d = dp
        d_tf = unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(n_vec)
        if with_p and not k.FREE_FINAL_TIME:
            d_tf[po:] = tfp                # a fixed final time that the parameters move
        # The last segment: free, or the limits still ridden at t_f (open_end).
        aid = self._arc_id(active)
        seg = None if aid is None else "boundary"
        r, d = stretch(seg, aid, t, dt, z, d, tf, d_tf)
        zf = r.z
        base_rows = k.residual(z0, zf, nu, tf, p)[self._rows]
        fix = None
        if aid is not None and k.FREE_FINAL_TIME:
            # H(t_f) is the last residual row, written at the free law: on an arc
            # it is H at the riding control.
            h_f, hft, hfz = self._set_hamiltonian(None, tf, zf, flags, grad=jac)
            hb, hbt, hbz = self._set_hamiltonian(aid, tf, zf, flags, grad=jac)
            base_rows[-1] += hb - h_f
            fix = (hbt - hft, hbz - hfz) if jac else None
        res = np.concatenate([base_rows, rows])
        self.limit_rows = [(len(base_rows) + i, c_) for i, c_ in limit_rows]
        #: Per segment of the last evaluation, ``(dz/dv at its start, dt/dv of its start,
        #: dt/dv of its end)`` (``dz/dv`` is None without the Jacobian): an integration
        #: from there to any time inside it gives ``dz/dv`` at that time.
        self.segment_starts = starts
        if not jac:
            if not record and self._filling is None:
                # The checks sample the extremal at the iterate Newton stopped at, whose
                # residual was the last evaluated: they reuse its segments.
                self._last_segments = (self.memo_key(v), segments)
            return res, None, segments
        jb = k.residual_jacobian(z0, zf, nu, tf, p)
        jbase = jb.z0[self._rows] @ d0 + jb.zf[self._rows] @ d
        if k.N_MULTIPLIERS:
            jbase[:, m + n:m + n + k.N_MULTIPLIERS] += jb.nu[self._rows]
        if k.FREE_FINAL_TIME:
            jbase += np.outer(jb.tf[self._rows], d_tf)
        if fix is not None:
            jbase[-1] += fix[0] * d_tf + fix[1] @ d
        if with_p:
            # The boundary kernel's own dR/dp; its z0 and zf parts are in D0 and D.
            jbase[:, po:] += jb.p[self._rows]
            if fix is not None:
                jbase[-1] += pcol(self._hamiltonian_p(aid, tf, zf, flags)
                                  - self._hamiltonian_p(None, tf, zf, flags))
        jac_full = np.vstack([jbase] + [g[None, :] for g in grads]) if grads else jbase
        return res, jac_full, segments

    @overload
    def _evaluate(
        self, v: NDArray[np.float64], jac: Literal[True], record: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Segment]]: ...

    @overload
    def _evaluate(
        self, v: NDArray[np.float64], jac: Literal[False], record: bool = False,
    ) -> tuple[NDArray[np.float64], None, list[Segment]]: ...

    @overload
    def _evaluate(
        self, v: NDArray[np.float64], jac: bool, record: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]: ...

    def _evaluate(
        self, v: NDArray[np.float64], jac: bool, record: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
        """``(R(v), dR/dv when jac else None, the segments)`` of one evaluation."""
        _check_deadline()
        if not self._legacy:
            return self._evaluate_events(v, jac, record)
        if jac and self.param_columns:
            raise ShootingError("no parameter Jacobian for switches or singular arcs", "other")
        k, p = self.kernels, self.params
        n, n_vec = k.N_STATES, self.n_unknowns + len(self.start_columns)
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        m = self.n_free
        d0 = np.zeros((2 * n, n_vec))
        d0[self.free_states, np.arange(m)] = 1.0
        d0[n + np.arange(n), m + np.arange(n)] = 1.0
        # The fixed start states differentiated too (columns after the unknowns).
        d0[list(self.start_columns), self.n_unknowns + np.arange(len(self.start_columns))] = 1.0

        def unit(j: int) -> NDArray[np.float64]:
            e = np.zeros(n_vec)
            e[j] = 1.0
            return e

        # segments: (kind, c, t_start, t_end, z_start, frozen flags, propagation)
        rows, grads, segments = [], [], []
        limit_rows = []
        z, d, t, dt = z0, d0, self.t0, np.zeros(n_vec)
        flags = dict(self.frozen)
        arcs = list(zip(self.arcs, self._arc_slices, strict=True))
        for i_arc, ((kind, c, q), sl) in enumerate(arcs):
            sides = self.held_sides[i_arc]          # a singular arc's (before, after)
            w = v[sl]
            if kind == "singular_joined":
                # Starts at the boundary arc's exit (t, dt, z, D as it left them).
                n_v, n_t, n_z = k.singular_junction(c, t, z, p)
                for i in range(2):
                    rows.append(n_v[i])
                    grads.append(n_t[i] * dt + n_z[i] @ d if jac else None)
                t_out, d_out = w[0], unit(sl.start)
                r, d = self._segment("singular", c, t, dt, z, d, t_out, d_out, jac, record)
                segments.append(("singular", c, t, t_out, z, None, r))
                z = r.z
                flags[c] = sides[1]
                t, dt = t_out, d_out
                continue
            t_in, d_in = w[0], unit(sl.start)
            r, d = self._segment(None, None, t, dt, z, d, t_in, d_in, jac, record, flags)
            segments.append((None, None, t, t_in, z, dict(flags), r))
            z = r.z
            if kind == "switch":
                # z is continuous; the jump in F enters D through dz/dt_s on
                # both sides, since t_s is an unknown.
                st, sz, _ = k.switching_gradient(t_in, z, p)
                rows.append(k.switching(t_in, z, p)[c])
                grads.append(st[c] * d_in + sz[c] @ d if jac else None)
                flags[c] = 1 - flags[c]
                t, dt = t_in, d_in
                continue
            if kind == "singular":
                n_v, n_t, n_z = k.singular_junction(c, t_in, z, p)
                for i in range(2):
                    rows.append(n_v[i])
                    grads.append(n_t[i] * d_in + n_z[i] @ d if jac else None)
                t_out, d_out = w[1], unit(sl.start + 1)
                r, d = self._segment("singular", c, t_in, d_in, z, d, t_out, d_out, jac, record)
                segments.append(("singular", c, t_in, t_out, z, None, r))
                z = r.z
                flags[c] = sides[1]
                t, dt = t_out, d_out
                continue
            n_v = k.tangency(c, t_in, z, p)
            n_t, n_x, n_xx, n_xt = k.tangency_gradient(c, t_in, z, p)
            if kind == "touch" and q == 1:
                raise ShootingError("an order-1 touch needs the event evaluator", "other")
            for i in range(2 if kind == "touch" else q):
                if i == 0:
                    limit_rows.append((len(rows), c))
                rows.append(n_v[i])
                grads.append(n_t[i] * d_in + n_x[i] @ d[:n] if jac else None)
            # The costate jump at the entry (or the touch).
            used = slice(0, 1) if kind == "touch" else slice(0, q)
            mult = w[1:2] if kind == "touch" else w[2:]
            mult_cols = [sl.start + 1] if kind == "touch" else list(range(sl.start + 2, sl.stop))
            zp = z.copy()
            zp[n:] -= n_x[used].T @ mult
            dp = d
            if jac:
                dp = d.copy()
                for i, mu in enumerate(mult):
                    dp[n:] -= mu * (n_xx[i] @ d[:n] + np.outer(n_xt[i], d_in))
                dp[n:, mult_cols] -= n_x[used].T
            if kind == "touch":
                z, t, dt = zp, t_in, d_in
                if jac:
                    d = dp
                continue
            # H continuous at the entry: H(u*, z-) = H(u_b, z+).
            h_f, hf_t, hf_z = self._free_hamiltonian(t_in, z, flags)
            hb_t, hb_z = k.hamiltonian_gradient(t_in, zp, p, boundary=c)
            rows.append(h_f - k.boundary_hamiltonian(c, t_in, zp, p))
            grads.append((hf_t - hb_t) * d_in + hf_z @ d - hb_z @ dp if jac else None)
            t_out, d_out = w[1], unit(sl.start + 1)
            r, d = self._segment("boundary", c, t_in, d_in, zp, dp, t_out,
                                 d_out, jac, record)
            segments.append(("boundary", c, t_in, t_out, zp, None, r))
            z = r.z
            t, dt = t_out, d_out
            if i_arc + 1 < len(arcs) and arcs[i_arc + 1][0][0] == "singular_joined":
                continue                 # S = S' = 0 there make H continuous
            # H continuous at the exit; the costates are continuous there.
            hb_t, hb_z = k.hamiltonian_gradient(t_out, z, p, boundary=c)
            h_f, hf_t, hf_z = self._free_hamiltonian(t_out, z, flags)
            rows.append(k.boundary_hamiltonian(c, t_out, z, p) - h_f)
            grads.append((hb_t - hf_t) * d_out + (hb_z - hf_z) @ d if jac else None)
        d_tf = unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(n_vec)
        r, d = self._segment(None, None, t, dt, z, d, tf, d_tf, jac, record, flags)
        segments.append((None, None, t, tf, z, dict(flags), r))
        zf = r.z

        res = np.concatenate([k.residual(z0, zf, nu, tf, p)[self._rows], rows])
        self.limit_rows = [(len(self._rows) + i, c_) for i, c_ in limit_rows]
        if not jac:
            return res, None, segments
        jb = k.residual_jacobian(z0, zf, nu, tf, p)
        jbase = jb.z0[self._rows] @ d0 + jb.zf[self._rows] @ d
        if k.N_MULTIPLIERS:
            jbase[:, m + n:m + n + k.N_MULTIPLIERS] += jb.nu[self._rows]
        if k.FREE_FINAL_TIME:
            jbase += np.outer(jb.tf[self._rows], d_tf)
        jac_full = np.vstack([jbase] + [g[None, :] for g in grads]) if grads else jbase
        return res, jac_full, segments

    def residual(self, v: ArrayLike) -> NDArray[np.float64]:
        return self._evaluate(np.asarray(v, dtype=float), jac=False)[0]

    def residual_jacobian(self, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        res, jac, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
        if self.observer is not None:
            self.observer(np.asarray(v, dtype=float), res)
        return res, jac

    __call__ = residual_jacobian

    def guess_multipliers(
        self, lam0: ArrayLike, tf: float | None = None, x0_free: ArrayLike | None = None,
    ) -> NoReturn:
        raise NotImplementedError("use MultiArcShooting.from_penalty or from_smoothed for a "
                                  "starting point")

    def solve_damped(
        self, guess: NDArray[np.float64], tol: float = 1e-10, max_steps: int = 80, max_seconds: float = np.inf,
    ) -> ShootingSolution:
        """Levenberg-Marquardt with the exact Jacobian and scaled columns: for node problems.

        A step counts only if it lowers ``||R||``; a step that fails to propagate
        or puts events out of order raises the damping instead. With hundreds of
        unknowns this is what keeps a guess with large defects from diverging,
        where ``"hybr"``'s Broyden updates do not. Returns a ``ShootingSolution``."""
        v = np.asarray(guess, dtype=float).copy()
        failures = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)
        damping, steps = 1e-6, 0
        try:
            res, jac = self.residual_jacobian(v)
            err = float(np.linalg.norm(res))
        except failures:
            # no step is taken: the guess is returned, failed
            res, jac, err, max_steps = np.zeros(0), np.zeros((0, len(v))), float("inf"), 0
        if not np.isfinite(err):
            max_steps = 0
        deadline = time.perf_counter() + max_seconds
        for step in range(max_steps):
            steps = step
            if err < tol or time.perf_counter() > deadline:
                break
            scale = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
            a = jac / scale
            # The minimum-norm Gauss-Newton step first: it converges fast even when the
            # rows are redundant (an arc riding into an end state on its limit).
            dv = np.zeros(len(v))
            try:
                dv = np.linalg.lstsq(a, -res, rcond=1e-8)[0] / scale
                r_t = self.residual(v + dv)
                trial = float(np.linalg.norm(r_t))
            except failures:
                trial = float("inf")
            if np.isfinite(trial) and trial < 0.5 * err:
                v = v + dv
                res, jac = self.residual_jacobian(v)
                err = float(np.linalg.norm(res))
                continue
            moved = False
            for _ in range(24):
                aug = np.vstack([a, np.sqrt(damping) * np.eye(a.shape[1])])
                dv = np.linalg.lstsq(aug, np.concatenate([-res, np.zeros(a.shape[1])]), rcond=None)[0] / scale
                try:
                    r_t = self.residual(v + dv)
                    trial = float(np.linalg.norm(r_t))
                except failures:
                    damping *= 10
                    continue
                if np.isfinite(trial) and trial < err:
                    v, moved = v + dv, True
                    damping = max(damping / 10, 1e-14)
                    break
                damping *= 10
            if not moved:
                break
            res, jac = self.residual_jacobian(v)
            err = float(np.linalg.norm(res))
        x0, lam0, nu, tf = self.unpack(v)
        violation = 0.0
        if err < tol:
            try:
                violation = self._max_violation(v)
            except failures:
                err = violation = float("inf")
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=err < tol, nfev=steps, result=None,
                                max_violation=violation)

    def solve(
        self,
        guess: ArrayLike,
        method: str | None = None,
        tol: float = 1e-10,
        budget: RootBudget | None = None,
    ) -> ShootingSolution:
        """As :func:`solve_root` (:meth:`SingleShooting.solve`). ``method`` defaults to ``"hybr"``,
        or ``"lm"`` with bang-bang controls: there the control jumps at a
        junction, ``H`` continuity reads ``|S| = 0`` (a kink at the root) and
        the Broyden updates of ``"hybr"`` stall on it, while ``"lm"`` takes the
        exact Jacobian at every step. If MINPACK stops close to but short of
        ``tol`` (within 1e-3), plain Newton steps with the exact Jacobian finish
        the solve; with bang-bang controls the Jacobian carries the sign of
        ``S``, so each is Newton's step on the smooth ``S``."""
        if method is None:
            method = "lm" if self.kernels.N_SWITCHING else "hybr"
        sol = solve_root(self, guess, method=method, tol=tol, budget=budget)
        if sol.success or not np.isfinite(sol.residual_norm) or sol.residual_norm > 1e-3:
            return sol
        v, best, steps = sol.v, sol.residual_norm, 0
        for step in range(1, 21):
            steps = step
            try:
                res, jac = self.residual_jacobian(v)
                w = v - np.linalg.lstsq(jac, res, rcond=None)[0]
                err = float(np.linalg.norm(self.residual(w)))
            except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                self._failed(exc)
                break
            if not err < best:
                break
            v, best = w, err
            if best < tol:
                break
        if best >= sol.residual_norm:
            return sol
        x0, lam0, nu, tf = self.unpack(v)
        violation = 0.0
        if best < tol:
            try:
                violation = self._max_violation(v)
            except (ShootingError, RuntimeError, ValueError):
                best = violation = float("inf")
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=best, success=best < tol,
                                nfev=sol.nfev + 2 * steps, result=sol.result,
                                max_violation=violation)

    # -- results ------------------------------------------------------------

    def cost(self, v: NDArray[np.float64]) -> float:
        """The running cost integrated over every arc."""
        from auto_optimal_control.build import running_cost

        _, _, segs = self._evaluate(np.asarray(v, dtype=float), jac=False, record=True)
        return running_cost(r for *_, r in segs)

    def memo_key(
        self, v: NDArray[np.float64], *extra: Hashable,
    ) -> MemoKey:
        """What an evaluation at ``v`` depends on: ``v``, the parameters, the
        instance's scalar settings and the class switches (``*_default``)."""
        own = tuple(sorted((k, val) for k, val in vars(self).items()
                           if not k.startswith("_memo") and isinstance(val, (bool, int, float, str))))
        switches = tuple(sorted((k, val) for k, val in vars(type(self)).items()
                                if k.endswith("_default")))
        return (np.asarray(v, dtype=float).tobytes(), np.asarray(self.params, dtype=float).tobytes(), own, switches,
                *extra)

    def memoized(
        self,
        name: str,
        key: MemoKey,
        compute: Callable[[], M],
        size: int = 4,
    ) -> M:
        """``compute()``, or its value from a recent call with the same ``key``. Arrays
        in the value are made read-only, so a caller cannot change it for the next."""
        store: dict[MemoKey, M] = self.__dict__.setdefault("_memo_" + name, {})
        if key in store:
            return store[key]
        out = compute()
        for val in (vars(out).values() if is_dataclass(out) else
                    [x for item in out for x in (item if isinstance(item, tuple) else (item,))]):
            if isinstance(val, np.ndarray):
                val.setflags(write=False)
        if len(store) >= size:
            store.pop(next(iter(store)))
        store[key] = out
        return out

    def trajectory(
        self, v: NDArray[np.float64], n_points: int | None = None, *,
        rtol: float | None = None, atol: float | None = None,
    ) -> ArcTrajectory:
        """Every arc of the extremal at ``v``, sampled (401 points by default; see
        :meth:`_sampled`) at the shooting's own tolerances: ``rtol`` and ``atol`` are
        :meth:`SingleShooting.trajectory`'s, and must be None here."""
        if rtol is not None or atol is not None:
            raise ValueError("a multi-arc trajectory is sampled at the shooting's own tolerances")
        return self._sampled(v, 401 if n_points is None else n_points)

    def _sampled(self, v: NDArray[np.float64], n_points: int = 401) -> ArcTrajectory:
        """The extremal at ``v``, sampled on every arc (see :meth:`_trajectory`), as
        :meth:`trajectory` gives it. Recent results are reused for the same ``v``,
        parameters and settings."""
        return self.memoized("trajectory", self.memo_key(v, n_points), lambda: self._trajectory(v, n_points))

    def _trajectory(self, v: NDArray[np.float64], n_points: int = 401) -> ArcTrajectory:
        """The extremal at ``v``, sampled on every arc.

        Returns a dict with ``t``, ``z``, ``u``, ``g`` (every path constraint),
        ``arc`` (on boundary arcs the kernels' arc id: the constraint, or
        ``N_CONSTRAINTS + k`` for set ``k`` of limits ridden at once; else -1),
        ``active`` (len, NC): which limits are ridden at each sample,
        ``singular`` (the switching function on singular arcs, else -1) and
        ``held`` (len, NSW): on free arcs, the bound (1 upper, 0 lower) each
        control with a singular arc holds, else -1. Plus ``junctions`` (the
        arc boundaries).
        """

        k, p = self.kernels, self.params
        v = np.asarray(v, dtype=float)
        last = self.__dict__.get("_last_segments")
        if last is not None and not self._legacy and last[0] == self.memo_key(v):
            segs = last[1]
        else:
            _, _, segs = self._evaluate(v, jac=False)
        span = segs[-1][3] - self.t0
        ts_, zs_, us_, a, sg, h_d = [], [], [], [], [], []
        for kind, c, ta, tb, za, flags, _ in segs:
            npts = max(int(n_points * (tb - ta) / span), 2)
            te = np.linspace(ta, tb, npts)
            held = np.full(k.N_SWITCHING, -1)
            pins = self._pins_of(c) if kind == "boundary" and c is not None else None
            flags = flags or {}
            chains = self._chains
            if chains is not None and ((kind is None and not flags) or pins is not None):
                # R23 / R60 (Lemmas T, T''): the closed form at the samples.
                ts = te
                zs, us = chains.sample(ta, za, te, p, pinned=pins or ())
            elif kind is None:
                # Bang-bang switches are located as in propagate.
                o = self.options
                sol = k.trajectory(ta, za, tb, p, t_eval=te, arc=self._free_arc(ta, za, flags),
                                   frozen=sorted(flags), method=o.method, rtol=o.rtol, atol=o.atol,
                                   constraint_events=False)         # the arcs are given
                ts, zs, us = sol.t, sol.z, sol.u
                for cc, flag in flags.items():
                    held[cc] = flag
                # The law at a frozen control's S may disagree with the bound held.
                if flags:
                    us = np.array(us, dtype=float)
                    for cc, flag in flags.items():
                        sw = k.system.switching_functions[cc]
                        j = list(k.system.controls).index(sw.control)
                        lo, hi = k.control_bounds_batch(ts, zs, p)
                        us[:, j] = hi[:, j] if flag else lo[:, j]
            else:
                dyn = k.BoundaryDynamics if kind == "boundary" else k.SingularDynamics
                ctl = k.boundary_control if kind == "boundary" else k.singular_control
                assert c is not None, "a boundary or singular arc names its limit or switch"
                o = self.options
                # A boundary arc's samples in one compiled call (the same steps).
                sampler = ((lambda te, c=c, o=o, ta=ta, tb=tb, za=za:
                            k.sample_boundary(c, ta, tb, za, te, p, method=o.method, rtol=o.rtol, atol=o.atol))
                           if kind == "boundary" else None)
                ts, zs = sample_segment(dyn(c, p), ta, tb, za, npts, sampler=sampler,
                                        method=o.method, rtol=o.rtol, atol=o.atol)
                us = (k.boundary_control_batch(c, ts, zs, p) if kind == "boundary"
                      else [ctl(c, ti, zi, p) for ti, zi in zip(ts, zs, strict=True)])
            npt = len(ts)
            ts_.append(np.asarray(ts, dtype=float).reshape(npt))
            zs_.append(np.asarray(zs, dtype=float).reshape(npt, -1))
            us_.append(np.asarray(us, dtype=float).reshape(npt, -1) if np.size(us)
                       else np.zeros((npt, 0)))
            a.append(np.full(npt, c if kind == "boundary" else -1))
            sg.append(np.full(npt, c if kind == "singular" else -1))
            h_d.append(np.broadcast_to(held, (npt, len(held))))
        ts_, zs_, us_ = np.concatenate(ts_), np.concatenate(zs_), np.concatenate(us_)
        g_mat = k.constraint_batch(ts_, zs_, p).reshape(len(ts_), -1)
        a = np.concatenate(a)
        sg, h_d = np.concatenate(sg), np.concatenate(h_d)
        active = np.zeros((len(ts_), k.N_CONSTRAINTS), dtype=bool)
        for aid in set(a.tolist()) - {-1}:
            active[np.ix_(aid == a, list(k.arc_constraints(aid)))] = True
        return ArcTrajectory(t=ts_, z=zs_, u=us_.reshape(len(ts_), -1), g=g_mat, arc=a,
                             active=active, singular=sg, held=h_d.reshape(len(ts_), k.N_SWITCHING),
                             junctions=np.array([s[2] for s in segs[1:]]))

    def constraint_violation(self, v: NDArray[np.float64], n_points: int = 2001) -> NDArray[np.float64]:
        """Per path constraint, the largest ``max(0, g)`` off its boundary
        arcs, or the largest bound violation of its boundary control on them."""
        tr = self.trajectory(v, n_points)
        return self._violations(tr)[0]

    def _max_violation(self, v: NDArray[np.float64], n_points: int = 2001) -> float:
        tr = self.trajectory(v, n_points)
        per_constraint, _ = self._violations(tr)
        worst = [float(np.max(per_constraint, initial=0.0))]
        worst += self._singular_bound_violation(tr)
        return max(worst)

    def _bound_violation(
        self, tr: ArcTrajectory, on: NDArray[np.bool_],
    ) -> float:
        k, p = self.kernels, self.params
        idx = np.flatnonzero(on)
        if not len(idx):
            return 0.0
        lo, hi = k.control_bounds_batch(tr.t[idx], tr.z[idx], p)
        u = tr.u[idx]
        return max(float(np.max(np.maximum(lo - u, u - hi), initial=0.0)), 0.0)

    def _singular_bound_violation(self, tr: ArcTrajectory) -> list[float]:
        return [self._bound_violation(tr, tr.singular == c)
                for kind, c, _ in self.arcs if kind.startswith("singular")]

    def _violations(
        self, tr: ArcTrajectory,
    ) -> tuple[NDArray[np.float64], list[float]]:
        """Per constraint, the largest ``max(0, g)`` where it is not ridden (free
        arcs and other limits' arcs), raised to the bound violation of the
        controls where it is; and per boundary arc that bound violation."""
        k = self.kernels
        out = np.zeros(k.N_CONSTRAINTS)
        for c in range(k.N_CONSTRAINTS):
            off = ~tr.active[:, c]
            if off.any():
                out[c] = max(float(tr.g[off, c].max()), 0.0)
        bound = []
        for kind, c, _ in self.arcs:
            if kind != "boundary":
                continue
            worst = self._bound_violation(tr, tr.active[:, c])
            bound.append(worst)
            out[c] = max(out[c], worst)
        return out, bound

    def diagnostics(self, v: NDArray[np.float64], n_points: int = 401) -> ArcDiagnostics:
        """Checks of a solution beyond the residual.

        Returns an :class:`ArcDiagnostics`: ``free_arc_violation`` (per constraint, wherever it
        is not ridden: free arcs and other limits' arcs), ``touch_nu``
        (should be >= 0), ``boundary_pi``, and per boundary arc the range of
        its multiplier ``mu`` (should be >= 0) and of its controls along the
        arc, and ``boundary_bound_violation``: how far those controls leave
        their bounds (0 when they stay inside).

        For singular arcs: per arc the range of the singular control
        (``singular_u``), how far it leaves its bounds
        (``singular_bound_violation``, 0 inside), and the range of the
        Legendre-Clebsch coefficient ``-dS''/du`` (``singular_legendre``,
        should be >= 0). ``held_sign_violation`` is, per switching function
        with a singular arc, the largest ``S`` where the free arcs hold the
        upper bound or ``-S`` where they hold the lower one (should be <= 0:
        the bound held is the one the law would pick).
        """
        k, p = self.kernels, self.params
        tr = self.trajectory(v, n_points)
        arcs = self.unpack_arcs(v)
        free = np.zeros(k.N_CONSTRAINTS)
        for c in range(k.N_CONSTRAINTS):
            off = ~tr.active[:, c]
            if off.any():
                free[c] = max(float(tr.g[off, c].max()), 0.0)
        _, bound = self._violations(tr)
        out = ArcDiagnostics(
            free_arc_violation=free,
            boundary_bound_violation=bound,
            touch_nu=[float(arc_values(a)[1]) for (kind, *_), a in zip(self.arcs, arcs, strict=True)
                      if kind == "touch"],
            boundary_pi=[np.asarray(arc_values(a)[2], dtype=float)
                         for (kind, *_), a in zip(self.arcs, arcs, strict=True) if kind == "boundary"],
            boundary_mu=[],
            boundary_mu_rise=[],
            boundary_u=[],
            singular_u=[],
            singular_legendre=[],
            singular_bound_violation=self._singular_bound_violation(tr),
            held_sign_violation={},
        )
        for kind, c, _ in self.arcs:
            if kind == "boundary":
                on = tr.active[:, c]
                mu = []
                for ti, zi, aid in zip(tr.t[on], tr.z[on], tr.arc[on], strict=True):
                    m_ = np.atleast_1d(k.boundary_multiplier(aid, ti, zi, p))
                    mu.append(float(m_[0] if aid < k.N_CONSTRAINTS
                                    else m_[list(k.arc_constraints(aid)).index(c)]))
                out.boundary_mu.append((min(mu), max(mu)))
                # mu(t) = int_t^{t_out} eta with eta >= 0 (order 1): it may not rise along an
                # arc. The largest rise within each stretch of riding c (several arcs of c are
                # separate stretches).
                idx = np.flatnonzero(on)
                rise = 0.0
                for run in np.split(np.arange(len(mu)), np.flatnonzero(np.diff(idx) > 1) + 1):
                    m_run = np.asarray(mu, dtype=float)[run]
                    if len(m_run):
                        rise = max(rise, float(np.max(m_run - np.minimum.accumulate(m_run))))
                out.boundary_mu_rise.append(rise)
                out.boundary_u.append((tr.u[on].min(axis=0), tr.u[on].max(axis=0)))
            elif kind.startswith("singular"):
                on = tr.singular == c
                lc = [k.singular_legendre(c, ti, zi, p)
                      for ti, zi in zip(tr.t[on], tr.z[on], strict=True)]
                out.singular_legendre.append((min(lc), max(lc)))
                out.singular_u.append((tr.u[on].min(axis=0), tr.u[on].max(axis=0)))
        for c in self.frozen:
            on = np.flatnonzero(tr.held[:, c] >= 0)
            worst = -np.inf
            for i in on:
                s = k.switching(tr.t[i], tr.z[i], p)[c]
                worst = max(worst, s if tr.held[i, c] == 1 else -s)
            out.held_sign_violation[c] = float(worst)
        return out

    # -- starting points ----------------------------------------------------

    @classmethod
    def from_penalty(
        cls,
        kernels: "Kernels",
        params: Sequence[float],
        arcs: Sequence[ArcEntry],
        solution: ShootingSolution,
        penalty_params: Sequence[float],
        **options: Unpack[MultiArcOptions],
    ) -> tuple[Self, NDArray[np.float64]]:
        """A :class:`MultiArcShooting` and an initial guess, from a penalty solution.

        ``solution`` solves :class:`SingleShooting` at ``penalty_params`` (the
        same problem with a large penalty weight). Its crossings of ``g = 0``
        give the junction times: a boundary arc runs from the first to the
        last crossing of its violated interval (the penalty solution may dip
        back below the limit in between), and a touch sits at its middle. The
        costates come from ``solution``. The entry jump ``pi`` is fitted to
        the costates: integrating the boundary arc back from the penalty
        state at the exit gives ``lambda`` just after the entry, and the jump
        from the penalty ``lambda`` just before it is fitted to
        ``-dN/dx^T pi``. Only boundary arcs and touches are supported.

        Returns ``(shooting, v0)``.
        """
        shoot = cls(kernels, params, arcs, **options)
        if any(kind.startswith("singular") or kind == "switch" for kind, _, _ in shoot.arcs):
            raise ValueError("from_penalty supports boundary arcs and touches; for singular "
                             "arcs use from_smoothed")
        k = kernels
        z0 = solution.z0
        # The options given, else propagate's own defaults.
        r = k.propagate(solution.t0, z0, solution.tf, penalty_params, method=options.get("method", "DOP853"),
                        rtol=options.get("rtol", 1e-10), atol=options.get("atol", 1e-12))
        times, index = r.constraint_times, r.constraint_index
        n = k.N_STATES

        def state_at(t: float) -> NDArray[np.float64]:
            return k.propagate(solution.t0, z0, t, penalty_params).z

        # Per constraint, the violated intervals [entry, exit] of the penalty
        # solution, grouped into as many arcs as the structure has for it: a
        # penalized boundary arc can dip back below the limit, so separate
        # arcs at the longest feasible gaps.
        spans = {}
        for c in {c for _, c, _ in shoot.arcs}:
            mine = times[index == c]
            n_arcs = sum(1 for _, cc, _ in shoot.arcs if cc == c)
            if len(mine) < 2 * n_arcs or len(mine) % 2:
                raise ValueError(f"the penalty solution crosses {k.CONSTRAINT_NAMES[c]!r} "
                                 f"{len(mine)} times; the structure needs {n_arcs} violated "
                                 "intervals")
            entries, exits = mine[0::2], mine[1::2]
            gaps = entries[1:] - exits[:-1]
            cuts = np.sort(np.argsort(gaps)[::-1][:n_arcs - 1])
            bounds = np.concatenate([[-1], cuts, [len(entries) - 1]])
            spans[c] = [(entries[bounds[i] + 1], exits[bounds[i + 1]]) for i in range(n_arcs)]
        used = dict.fromkeys(spans, 0)

        values = []
        for kind, c, _q in shoot.arcs:
            a, b = spans[c][used[c]]
            used[c] += 1
            if kind == "touch":
                tc = 0.5 * (a + b)
                _, n_x, _, _ = k.tangency_gradient(c, tc, state_at(tc), params)
                jump = state_at(a)[n:] - state_at(b)[n:]
                nu = np.linalg.lstsq(n_x[:1].T, jump, rcond=None)[0][0]
                values.append((tc, nu))
                continue
            za = state_at(a)
            back = k.propagate_boundary(c, b, state_at(b), a, params).z
            _, n_x, _, _ = k.tangency_gradient(c, a, za, params)
            pi = np.linalg.lstsq(n_x.T, za[n:] - back[n:], rcond=None)[0]
            values.append((a, b, pi))
        return shoot, shoot.pack_arcs(solution.v, values)

    @classmethod
    def from_smoothed(
        cls,
        kernels: "Kernels",
        params: Sequence[float],
        arcs: Sequence[ArcEntry],
        base: NDArray[np.float64],
        t: NDArray[np.float64],
        u: NDArray[np.float64],
        *,
        margin: float = 0.02,
        **options: Unpack[MultiArcOptions],
    ) -> tuple[Self, NDArray[np.float64]]:
        """A :class:`MultiArcShooting` and an initial guess, from a smoothed control history.

        ``t`` and ``u`` (len, NU) sample the control of a smoothed version of
        the problem: ``eps u^2 / 2`` added to the running cost, with the same
        states, bounds and boundary conditions, so its control is clipped
        rather than bang-bang. ``base`` is its solution's
        :class:`SingleShooting` unknowns (``ShootingSolution.v``); the
        unknowns of the two problems match.

        Per control with a singular arc, each sample is at its upper bound,
        at its lower bound (within ``margin`` of the range) or between. The
        longest stretches between bounds, as many as the structure has
        singular arcs of that control, give their entry and exit times. The
        switches are where the control crosses mid-range outside them.
        Only singular arcs and switches are supported.

        Returns ``(shooting, v0)``.
        """
        shoot = cls(kernels, params, arcs, **options)
        if any(kind in ("boundary", "touch") for kind, _, _ in shoot.arcs):
            raise ValueError("from_smoothed supports singular arcs and switches; for boundary "
                             "arcs use from_penalty")
        k = kernels
        t = np.asarray(t, dtype=float).reshape(-1)
        u = np.asarray(u, dtype=float).reshape(len(t), -1)
        x = np.zeros(k.N_Z)
        found = {}
        for c in shoot.frozen:
            sw = k.system.switching_functions[c]
            j = list(k.system.controls).index(sw.control)
            lo, hi = k.control_bounds(t[0], x, shoot.params)
            lo, hi = lo[j], hi[j]
            between = (u[:, j] > lo + margin * (hi - lo)) & (u[:, j] < hi - margin * (hi - lo))
            # Runs of samples between the bounds: [start, stop) index pairs.
            edges = np.flatnonzero(np.diff(np.concatenate([[0], between.astype(int), [0]])))
            runs = list(zip(edges[0::2], edges[1::2], strict=True))
            n_sing = sum(1 for kind, cc, _ in shoot.arcs if kind == "singular" and cc == c)
            if len(runs) < n_sing:
                raise ValueError(f"the smoothed control {sw.control} leaves its bounds "
                                 f"{len(runs)} times; the structure has {n_sing} singular arcs")
            longest = sorted(sorted(runs, key=lambda r: t[r[1] - 1] - t[r[0]])[::-1][:n_sing])
            singular = [(t[max(a - 1, 0)], t[min(b, len(t) - 1)]) for a, b in longest]
            mid = 0.5 * (lo + hi)
            side = u[:, j] > mid
            crossings = []
            for i in np.flatnonzero(side[1:] != side[:-1]):
                if any(t[a] <= t[i] <= t[b - 1] for a, b in longest):
                    continue
                s = (mid - u[i, j]) / (u[i + 1, j] - u[i, j])
                crossings.append(t[i] + s * (t[i + 1] - t[i]))
            found[c] = (singular, crossings)
        values = []
        used = {c: [0, 0] for c in found}
        for kind, c, _ in shoot.arcs:
            singular, crossings = found[c]
            if kind == "singular":
                values.append(singular[used[c][0]])
                used[c][0] += 1
            else:
                if used[c][1] >= len(crossings):
                    name = k.system.switching_functions[c].control
                    raise ValueError(f"the smoothed control {name} has {len(crossings)} "
                                     "switches outside its singular arcs; the structure "
                                     "needs more")
                values.append(crossings[used[c][1]])
                used[c][1] += 1
        return shoot, shoot.pack_arcs(base, values)


@dataclass(frozen=True)
class ShootingOptions:
    """The options of :class:`SingleShooting` (its constructor's), with its defaults."""

    x0: ArrayLike | None = None
    method: "MethodName" = "DOP853"
    rtol: float = 1e-12
    atol: float = 1e-12
    max_switches: int = 10000
    terminate: bool = False
    n_interior: int = 4


@dataclass(frozen=True)
class SolveOptions:
    """The options of :meth:`SingleShooting.solve`, with its defaults."""

    method: str = "hybr"
    tol: float = 1e-10
    budget: "RootBudget | None" = None


class ContinuationOptions(TypedDict, total=False):
    """The keyword options of :func:`continuation`."""

    min_step: float
    shrink: float
    max_solves: int


def parameter_continuation(
    kernels: "Kernels",
    params: ArrayLike,
    name: str | int,
    values: NDArray[np.float64],
    v0: NDArray[np.float64],
    *,
    shooting_options: ShootingOptions | None = None,
    solve_options: SolveOptions | None = None,
    **continuation_options: Unpack[ContinuationOptions],
) -> list[tuple[float, ShootingSolution]]:
    """:func:`continuation` in one runtime parameter, such as a penalty weight.

    Builds a :class:`SingleShooting` at ``params`` with parameter ``name``
    (or index) set to each value in turn, solving from the previous solution.
    ``v0`` must solve the system at ``params`` as given. Returns the list of
    ``(value, ShootingSolution)``.
    """
    params = np.asarray(params, dtype=float).reshape(-1).copy()
    i = list(kernels.param_names).index(name) if isinstance(name, str) else int(name)
    so = shooting_options or ShootingOptions()
    solving = solve_options or SolveOptions()

    def solve_at(value: float, guess: NDArray[np.float64]) -> ShootingSolution:
        p = params.copy()
        p[i] = value
        shoot = SingleShooting(kernels, p, x0=so.x0, method=so.method, rtol=so.rtol, atol=so.atol,
                               max_switches=so.max_switches, terminate=so.terminate, n_interior=so.n_interior)
        return shoot.solve(guess, method=solving.method, tol=solving.tol, budget=solving.budget)

    return continuation(solve_at, params[i], values, v0, **continuation_options)


def continuation(
    solve_at: Callable[[float, NDArray[np.float64]], ShootingSolution],
    start: float,
    values: NDArray[np.float64] | Sequence[float],
    v0: NDArray[np.float64],
    *,
    min_step: float = 1e-7,
    shrink: float = 0.5,
    max_solves: int = 2000,
) -> list[tuple[float, ShootingSolution]]:
    """Natural-parameter continuation from a solution ``v0`` at ``start``.

    ``solve_at(value, guess)`` returns a :class:`ShootingSolution` (or any
    object with ``v`` and ``success``) and is called for each target in
    ``values``, warm-started from the last solution. When it fails, a target
    partway (``shrink``) from the last solved value is inserted. Raises
    ``RuntimeError`` when that step falls below ``min_step`` (relative), or
    after ``max_solves`` calls (a path that creeps forward in ever smaller
    steps is stalled too). Returns the list of ``(value, solution)``; the last entry is at
    ``values[-1]``.
    """
    path = []
    v, current = np.asarray(v0, dtype=float), start
    targets = list(values)
    i = solves = 0
    while i < len(targets):
        target = targets[i]
        if solves >= max_solves:
            raise RuntimeError(f"continuation stalled at {current} after {solves} solves")
        solves += 1
        sol = solve_at(target, v)
        if sol.success:
            path.append((target, sol))
            v, current = sol.v, target
            i += 1
            continue
        mid = current + shrink * (target - current)
        if abs(mid - current) < min_step * max(1.0, abs(current)):
            raise RuntimeError(f"continuation stalled at {current} "
                               f"(residual {getattr(sol, 'residual_norm', float('nan')):.2e})")
        targets.insert(i, mid)
    return path
