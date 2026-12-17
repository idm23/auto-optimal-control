"""The smoothed, exact and barrier versions of a problem, their kernels and parameters."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.policy import Lexicographic, SecondaryCost, _effort, _penalized
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.route.constants import (
    BAR,
    EPS,
    OFF,
    RHO,
    WEIGHT,
)
from auto_optimal_control.symbolic.control_laws import bang_bang_controls

if TYPE_CHECKING:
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
