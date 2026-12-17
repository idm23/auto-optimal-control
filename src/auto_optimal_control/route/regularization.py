"""The smoothed, exact and barrier versions of a problem, their kernels and parameters."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, Tolerances
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.build import build_kernels
from auto_optimal_control.kernels.sampled import running_cost
from auto_optimal_control.policy import Lexicographic, SecondaryCost, _effort, _penalized
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.route.constants import (
    BAR,
    EPS,
    FAILURES,
    FIRST_EPS_FRACTION,
    OFF,
    PATH_JACOBIAN_RTOL,
    RHO,
    WEIGHT,
)
from auto_optimal_control.symbolic.control_laws import bang_bang_controls
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.policy import Analysis

# =============================================================================
# The regularized and exact problems
# =============================================================================

def copy_problem(
    problem: OptimalControlProblem,
    *,
    name: str,
    running_cost: sp.Expr,
    params: Sequence[sp.Symbol],
    path_constraints: Sequence[PathConstraint],
) -> OptimalControlProblem:
    """The problem with another name, running cost, parameters and path constraints.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    name : str
        The copy's name.
    running_cost : sp.Expr
        Its running cost.
    params : Sequence[sp.Symbol]
        Its parameters.
    path_constraints : Sequence[PathConstraint]
        Its path constraints.

    Returns
    -------
    OptimalControlProblem
        The copy.
    """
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

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    bang_bang : Sequence[sp.Symbol] | None, default None
        The bang-bang controls (default: found from the Hamiltonian).

    Returns
    -------
    tuple[OptimalControlProblem, sp.Symbol | None, tuple[sp.Symbol, ...]]
        The problem, the smoothing weight (``None`` without bang-bang controls) and the penalty weights.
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
    reg = copy_problem(problem, name=(problem.name or "problem") + "_regularized", running_cost=cost,
                params=params + list(rhos) + list(offs), path_constraints=limits)
    return reg, eps, rhos


def exact(problem: OptimalControlProblem) -> OptimalControlProblem:
    """The problem with its path-constraint penalties removed.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    return copy_problem(problem, name=problem.name or "problem", running_cost=problem.running_cost,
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

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    bang_bang : tuple[sp.Symbol, ...] | None, default None
        The bang-bang controls (default: found from the Hamiltonian).

    Returns
    -------
    tuple[OptimalControlProblem, sp.Symbol | None, tuple[sp.Symbol, ...]]
        The problem, the smoothing weight (``None`` without bang-bang controls) and the barrier weights.
    """
    reg, eps, rhos = regularize(problem, bang_bang)
    deltas = tuple(sp.Symbol(BAR + c.name, nonnegative=True) for c in problem.path_constraints)
    swap = dict(zip(rhos, deltas, strict=True))
    bar = copy_problem(reg, name=(problem.name or "problem") + "_barrier", running_cost=reg.running_cost,
                params=[swap.get(q, q) for q in reg.params],
                path_constraints=[PathConstraint(c.expr, c.name, barrier=d)
                                  for c, d in zip(reg.path_constraints, deltas, strict=True)])
    return bar, eps, deltas


def weighted(
    stated: OptimalControlProblem,
    problem: OptimalControlProblem,
    policy: Lexicographic | SecondaryCost | None,
    analysis: "Analysis",
) -> tuple[OptimalControlProblem, sp.Symbol | None, float | None]:
    """The problem the kernels are built for: a numeric secondary weight as a parameter.

    The weight comes after the problem's own parameters, so that rule R24 can walk it down
    to its value along the route.

    Parameters
    ----------
    stated : OptimalControlProblem
        The problem as the user stated it.
    problem : OptimalControlProblem
        The problem with the policy applied.
    policy : Lexicographic, SecondaryCost or None
        The resolved policy.
    analysis : Analysis
        What :func:`~auto_optimal_control.policy.analyze` found in ``stated``.

    Returns
    -------
    tuple
        The problem, the weight's symbol and its value; ``(problem, None, None)`` without a
        numeric secondary weight.
    """
    if not isinstance(policy, SecondaryCost) or not sp.sympify(policy.weight).is_number:
        return problem, None, None
    w = sp.Symbol(WEIGHT, positive=True)
    controls = _penalized(analysis) if policy.controls is None else tuple(policy.controls)
    weighted_problem = copy_problem(
        stated, name=problem.name,
        running_cost=stated.running_cost + w * _effort(stated, controls),
        params=[*stated.params, w], path_constraints=stated.path_constraints)
    return weighted_problem, w, float(policy.weight)


def exact_kernels(self: "Homotopy") -> "Kernels":
    """Kernels of the exact problem: singular arcs derived when there are
    bang-bang controls; otherwise the regularized kernels (at ``rho = 0``
    they are the exact ones).

    Returns
    -------
    Kernels
        The kernels.
    """
    if self._kx is None:
        if self.bang_bang:
            self._kx = build_kernels(derive(exact(self.problem), singular=True,
                                            outline_above=self.outline_above),
                                     cache_dir=self.cache_dir)
        else:
            self._kx = self.kr
    return self._kx


def barrier_kernels(self: "Homotopy") -> "Kernels":
    """Kernels of the barrier problem (:func:`barrier`), built on first use: the
    barrier route's (rule R104).

    Returns
    -------
    Kernels
        The kernels.
    """
    if self._kb is None:
        problem = barrier(self.regularized_source, self.bang_bang)[0]
        self._kb = build_kernels(derive(problem, penalties_when_riding=False,
                                        outline_above=self.outline_above),
                                 cache_dir=self.cache_dir)
    return self._kb


def exact_params(self: "Homotopy") -> NDArray[np.float64]:
    """The parameter vector of :attr:`Homotopy.exact_kernels`.

    Returns
    -------
    NDArray[np.float64]
        The parameter values.
    """
    if self.bang_bang:
        return self.params.copy()
    return self.regularized_params(None, np.zeros(self.nc))


def regularized_params(
    self: "Homotopy", eps: float | None, rho: NDArray[np.float64], off: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """The regularized problem's parameter vector at smoothing ``eps``, penalty
    weights ``rho`` and limit offsets ``off`` (default zero: the exact limits).

    Parameters
    ----------
    eps : float | None
        The smoothing weight, ``None`` without one.
    rho : NDArray[np.float64]
        The penalty weights.
    off : NDArray[np.float64] | None, default None
        The limits' offsets.

    Returns
    -------
    NDArray[np.float64]
        The parameter values.
    """
    p = list(self.params)
    if self.weight_symbol is not None:
        # On a problem without bang-bang controls ``eps`` is the secondary weight
        # (rule R24); None is its value.
        p.append(self.weight_value if self.bang_bang or eps is None else eps)
    if self.bang_bang:
        p.append(eps)
    off = np.zeros(self.nc) if off is None else off
    return np.array(p + list(rho) + list(off), dtype=float)


def weight_route(self: "Homotopy") -> bool:
    """Rule R24 applies: a numeric secondary weight and no bang-bang smoothing (with
    smoothing the route walks eps, and a weight route would repeat the first).

    Returns
    -------
    bool
        Whether it applies.
    """
    return self.weight_symbol is not None and not self.bang_bang


def eps_at(self: "Homotopy", le: float) -> np.float64 | None:
    """The ``eps`` argument of :meth:`regularized_params` at route coordinate ``le``:
    the smoothing weight, the secondary weight while rule R24 has it away from its
    value, else None.

    Parameters
    ----------
    le : float
        Log10 of the weight the route moves.

    Returns
    -------
    np.float64 | None
        The weight, or ``None``.
    """
    if self.bang_bang:
        return 10.0 ** le
    if self.weight_symbol is not None and abs(le - np.log10(self.weight_value)) > 1e-12:
        return 10.0 ** le
    return None


def weight_moved(
    self: "Homotopy", sol: "ShootingSolution", le_from: float, le_to: float, tol: float = 1e-10,
) -> "tuple[ShootingSolution, float] | None":
    """Rule R24: the unconstrained solution ``sol`` at secondary weight ``10^le_from``
    carried to ``10^le_to`` by Newton steps along ``log w`` (halved on failure):
    ``(sol, le_to)``, or None. Off the limits the path is smooth in ``w``.

    Parameters
    ----------
    sol : ShootingSolution
        The solution.
    le_from : float
        Log10 of the weight ``sol`` was solved at.
    le_to : float
        Log10 of the weight wanted.
    tol : float, default 1e-10
        The residual's norm at convergence.

    Returns
    -------
    tuple[ShootingSolution, float] | None
        The solution and its weight, or ``None``.
    """
    le, v, ds, r = le_from, np.asarray(sol.v, dtype=float), le_to - le_from, sol
    while abs(le_to - le) > 1e-12:
        if abs(ds) < 1e-3:
            return None
        nxt = le_to if abs(ds) >= abs(le_to - le) else le + ds
        shoot = self._smoothed([], self._eps_at(nxt), np.zeros(self.nc))
        try:
            attempt = shoot.solve_newton(v, tol=tol, max_iterations=12)
        except FAILURES:
            attempt = None
        if attempt is None or not attempt.success:
            ds *= 0.5
            continue
        le, v, r = nxt, attempt.v, attempt
    return r, le_to


def smoothed(
    self: "Homotopy", arcs: Sequence[ArcEntry], eps: float | None, off: NDArray[np.float64],
) -> MultiArcShooting | SingleShooting:
    """Shooting on the regularized kernels with exact arcs ``arcs`` and penalties off.

    Parameters
    ----------
    arcs : Sequence[ArcEntry]
        The structure's arcs.
    eps : float | None
        The smoothing weight, ``None`` without one.
    off : NDArray[np.float64]
        Offset of each limit.

    Returns
    -------
    MultiArcShooting | SingleShooting
        The shooting problem.
    """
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


def first_eps(self: "Homotopy", params: ArrayLike) -> float:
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
    and the initial state; a control without such a term leaves 1.

    Parameters
    ----------
    params : ArrayLike
        Parameter values.

    Returns
    -------
    float
        The weight.
    """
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


def regularized_cost(self: "Homotopy", shoot: SingleShooting, v: NDArray[np.float64]) -> float:
    """The cost of a regularized solution, its penalties and smoothing included.

    Parameters
    ----------
    shoot : SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    x0, lam0, _, tf = shoot.unpack(v)
    r = shoot.kernels.propagate(shoot.t0, np.concatenate([x0, lam0]), tf, shoot.params,
                                cost=True, rtol=self.options.rtol, atol=self.options.atol)
    xf = r.z[:shoot.kernels.N_STATES]
    return running_cost([r]) + float(self._terminal(tf, list(xf), list(self.params)))
