"""Pontryagin's minimum principle: from an optimal control problem to a TPBVP.

:func:`derive` turns an :class:`~auto_optimal_control.problem.OptimalControlProblem`
into a :class:`PontryaginSystem`, which holds every expression an indirect
(shooting) solver needs:

- the Hamiltonian ``H = L + lambda . f`` (normal case, ``lambda_0 = 1``);
- the optimal control law ``u*(t, x, lambda, p)``, which minimizes ``H``;
- switching functions for bang-bang controls;
- the augmented dynamics of ``z = [x, lambda]``:
  ``x' = dH/dlambda``, ``lambda' = -dH/dx``, evaluated at ``u*``;
- for each path constraint ``g <= 0``, its order and time derivatives, and
  the exterior penalty it adds to the running cost, if it has a weight;
- the boundary arcs that ride one limit, or several at once
  (``boundary_sets``: up to ``simultaneous`` limits, at most one per
  control), with their controls, multipliers and dynamics;
- the boundary-condition residuals: fixed initial states (or
  ``lambda_i(t_0) = 0`` for free ones), terminal constraints, transversality
  ``lambda(t_f) = dPhi/dx`` with ``Phi = phi + nu . psi``, and, for a free
  final time, ``H(t_f) + dPhi/dt = 0``.

The controls are eliminated one control set at a time, in this order:

1. :class:`~auto_optimal_control.problem.UnitVector` sets. ``H`` must be
   linear in the vector, with coefficient ``b``; then ``u* = -b / ||b||``.
2. :class:`~auto_optimal_control.problem.Box` controls. If ``H`` is linear in
   ``u`` with coefficient ``S`` (the switching function), ``u* = upper`` where
   ``S < 0`` and ``lower`` where ``S > 0`` (bang-bang). Where ``S`` vanishes
   on an interval the arc is singular; ``derive(problem, singular=True)``
   derives the singular control (see :class:`SingularArc`), which
   :class:`~auto_optimal_control.shooting.MultiArcShooting` follows on arcs
   the structure names. If ``H`` is a convex
   quadratic in ``u``, ``u*`` is the unconstrained minimizer clipped to the
   bounds.
3. Unconstrained controls, from ``dH/du = 0`` solved jointly, keeping the
   solution where the Hessian is positive definite.

While a direction is eliminated, a bounded control with ``lower >= 0`` is
treated as nonnegative. This is what turns ``||T delta lambda_v / m||`` into
``T delta ||lambda_v|| / m`` in a thrust-magnitude-and-direction problem, so
the Hamiltonian stays linear in the throttle ``delta``. Declare positive
quantities (masses, thrust, exhaust speed) with ``positive=True`` so SymPy can
simplify the same way.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.problem import OptimalControlProblem, UnitVector
from auto_optimal_control.symbolic.algebra import is_zero, new_symbol, simplified
from auto_optimal_control.symbolic.boundary_arcs import (
    arcs_of_sets,
    constraint_derivatives,
    outline_limits,
    sets_at_run_time,
    state_constraints,
)
from auto_optimal_control.symbolic.control_laws import bang_bang_controls, derive_control_law, substitute_law
from auto_optimal_control.symbolic.expressions import substitute
from auto_optimal_control.symbolic.system import (
    BoundaryArc,
    BoundaryConditions,
    PontryaginSystem,
    RiddenAtRunTime,
    RidingSystem,
    SingularArc,
    StateConstraint,
    SwitchingFunction,
)

if TYPE_CHECKING:
    pass

__all__ = [
    "BARRIER_POWER",
    "OUTLINE_ABOVE_OPS",
    "BoundaryArc",
    "BoundaryConditions",
    "PontryaginSystem",
    "RidingSystem",
    "SingularArc",
    "StateConstraint",
    "SwitchingFunction",
    "bang_bang_controls",
    "constraint_derivatives",
    "derive",
    "derive_boundary_conditions",
    "derive_singular_arc",
]


def derive_boundary_conditions(
    problem: OptimalControlProblem, h_star: sp.Expr, costates: Sequence[sp.Symbol], taken: set[str],
) -> BoundaryConditions:
    """The residuals a solution makes zero at its two ends.

    Fixed initial states, or zero costates for free ones; the terminal
    constraints; transversality with their multipliers; and ``H + dPhi/dt = 0``
    at a free final time.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h_star : sp.Expr
        The Hamiltonian at the optimal control.
    costates : Sequence[sp.Symbol]
        The costate symbols.
    taken : set[str]
        Symbol names in use; the new symbols' names are added.

    Returns
    -------
    BoundaryConditions
        The conditions and their symbols.
    """
    x = problem.states
    t = problem.time
    x0 = tuple(new_symbol(f"{s.name}(t_0)", taken, real=True) for s in x)
    xf = tuple(new_symbol(f"{s.name}(t_f)", taken, real=True) for s in x)
    lam0 = tuple(new_symbol(f"{lam_k.name}(t_0)", taken, real=True) for lam_k in costates)
    lamf = tuple(new_symbol(f"{lam_k.name}(t_f)", taken, real=True) for lam_k in costates)
    nu = tuple(new_symbol(f"nu_{k}", taken, real=True)
               for k in range(len(problem.terminal_constraints)))
    t0 = problem.initial_time
    tf = problem.final_time if problem.final_time is not None else new_symbol("t_f", taken, real=True)

    at_final = dict(zip(x, xf, strict=True))
    phi = problem.terminal_cost + sp.Add(*[n * c for n, c in zip(nu, problem.terminal_constraints, strict=True)])

    initial = []
    for s, s0, l0 in zip(x, x0, lam0, strict=True):
        if s in problem.initial_state:
            initial.append(s0 - problem.initial_state[s].subs(t, t0))
        else:
            initial.append(l0)
    terminal = [substitute(substitute(c, at_final), {t: tf}) for c in problem.terminal_constraints]
    transversality = [lf - substitute(substitute(sp.diff(phi, s), at_final), {t: tf})
                      for s, lf in zip(x, lamf, strict=True)]
    hamiltonian = []
    if problem.free_final_time:
        h_f = substitute(h_star.subs({**at_final, **dict(zip(costates, lamf, strict=True))}), {t: tf})
        hamiltonian.append(h_f + substitute(substitute(sp.diff(phi, t), at_final), {t: tf}))

    free_tf: tuple[sp.Symbol, ...] = ()
    if problem.free_final_time:
        assert isinstance(tf, sp.Symbol), "a free final time is a symbol"
        free_tf = (tf,)
    unknowns = x0 + lam0 + nu + free_tf
    residuals = tuple(initial + terminal + transversality + hamiltonian)
    assert len(residuals) == len(unknowns)
    return BoundaryConditions(
        t0=t0, tf=tf, x0=x0, lam0=lam0, xf=xf, lamf=lamf, nu=nu,
        unknowns=unknowns, residuals=residuals, initial=tuple(initial),
        terminal=tuple(terminal), transversality=tuple(transversality),
        hamiltonian=tuple(hamiltonian))


# A path constraint longer than this written out goes on a tape.
OUTLINE_ABOVE_OPS = 200
#: The power of a path constraint's interior penalty ``w (-g)^-n`` (Lemma IP needs
#: ``alpha gamma(alpha) -> oo`` as the margin ``alpha -> 0``: a power above 1 has it, a
#: logarithm has not).
BARRIER_POWER = 2


def derive_singular_arc(
    problem: OptimalControlProblem,
    h: sp.Expr,
    law: Mapping[sp.Symbol, sp.Expr],
    costates: Sequence[sp.Symbol],
    sw: SwitchingFunction,
) -> tuple[SingularArc | None, str]:
    """The :class:`SingularArc` of switching function ``sw``, or ``(None, reason)``.

    The singular expressions are not simplified: ``simplify`` on the
    singular control of Goddard's rocket takes minutes, and code
    generation shares the common subexpressions anyway.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr
        The Hamiltonian, with the controls symbolic.
    law : Mapping[sp.Symbol, sp.Expr]
        The control law.
    costates : Sequence[sp.Symbol]
        The costate symbols.
    sw : SwitchingFunction
        The switching function.

    Returns
    -------
    tuple[SingularArc | None, str]
        The arc and an empty reason, or ``None`` and the reason.
    """
    if any(isinstance(cs, UnitVector) for cs in problem.control_sets):
        return None, "unit-vector control sets are not supported with singular arcs"
    u = sw.control
    others = {w: e for w, e in law.items() if w != u}
    if any(e.has(sp.Piecewise, sp.Min, sp.Max) for e in others.values()):
        return None, "the other controls must have smooth laws (no bounds) on a singular arc"
    t, z = problem.time, (*problem.states, *costates)
    # The flow with u symbolic: H is linear in u, so u enters only there.
    rhs = [substitute(f, others) for f in problem.dynamics] + [
        -substitute(sp.diff(h, x), others) for x in problem.states]

    def rate(e: sp.Expr) -> sp.Expr:
        return sp.diff(e, t) + sp.Add(*[sp.diff(e, zi) * fi for zi, fi in zip(z, rhs, strict=True)])

    s = sw.expr
    s1 = rate(s)
    if not is_zero(sp.diff(s1, u)):         # cannot happen for one control (Kelley et al.)
        return None, f"S' depends on {u}"
    s1 = sp.factor_terms(s1.subs(u, 0))
    s2 = rate(s1)
    b = sp.diff(s2, u)
    if not is_zero(sp.diff(b, u)):
        return None, f"S'' is not linear in {u}"
    if is_zero(b):
        return None, (f"{u} does not appear in S'': the arc has order 2 or more, where "
                      "bang-singular junctions chatter (Fuller's phenomenon)")
    a = s2.subs(u, 0)
    u_s = -a / b
    sing = {u: u_s, **{w: e.subs(u, u_s) for w, e in others.items()}}
    xdot = tuple(substitute(f, sing) for f in problem.dynamics)
    lamdot = tuple(-substitute(sp.diff(h, x), sing) for x in problem.states)
    return SingularArc(control=u, derivatives=(s, s1, s2), law=sing, dynamics=xdot + lamdot,
                       hamiltonian=substitute(h, sing), running_cost=substitute(problem.running_cost, sing),
                       legendre_clebsch=-b, lower=sw.lower,
                       upper=sw.upper), ""


def derive(
    problem: OptimalControlProblem,
    singular: bool = False,
    simultaneous: int | None = None,
    outline_above: int = OUTLINE_ABOVE_OPS,
    penalties_when_riding: bool = True,
) -> PontryaginSystem:
    """Derive the first-order necessary conditions of ``problem``.

    With ``singular=True``, also derive the singular arc of each bang-bang
    control (:class:`SingularArc`), for exact shooting over structures with
    singular arcs. ``simultaneous`` is the largest number of path
    constraints an exact arc may ride at once (:attr:`PontryaginSystem.boundary_sets`);
    1 derives single limits only; by default it is 2, or, when the arcs are
    solved at run time, as many as the controls allow while the sets number at
    most :data:`MAX_RUN_TIME_SETS`. A path constraint with more than
    ``outline_above`` operations written out goes on a tape (a
    :class:`hybrid_variational_compiler.Graph`), and its arcs, when they qualify, are
    solved at run time (:mod:`~auto_optimal_control.kernels.riding`); ``None`` keeps
    everything symbolic. A path constraint's barrier (:class:`PathConstraint`) depends
    on the states alone, so like a penalty it is added to ``H``, ``L`` and ``-lambda'``
    after the control law, as it is; a problem with barriers has no boundary arcs (a
    barrier is infinite on them). Returns a :class:`PontryaginSystem`.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    singular : bool, default False
        Derive the singular arcs too.
    simultaneous : int | None, default None
        The most limits an exact arc may ride at once.
    outline_above : int, default OUTLINE_ABOVE_OPS
        Operations above which a path constraint is kept on a graph.
    penalties_when_riding : bool, default True
        Keep the penalties of limits ridden at run time.

    Returns
    -------
    PontryaginSystem
        The necessary conditions.
    """
    taken = {s.name for s in (problem.time, *problem.states, *problem.controls, *problem.params)}
    costates = tuple(new_symbol(f"lam_{s.name}", taken, real=True) for s in problem.states)

    h = problem.running_cost + sp.Add(*[lam_k * f for lam_k, f in zip(costates, problem.dynamics, strict=True)])
    # H_star comes out of the elimination, where each direction contributed
    # -||b||; substituting u* into H gives the same value in a messier form.
    law, switching, h_star = derive_control_law(problem, h)

    # dH/dx with the controls still symbolic, then u* substituted: correct
    # for interior, saturated and bang-bang controls alike.
    state_dynamics = tuple(simplified(substitute_law(f, law)) for f in problem.dynamics)
    costate_dynamics = tuple(simplified(-substitute_law(sp.diff(h, s), law)) for s in problem.states)

    # Path-constraint penalties depend on the state only, so they leave the
    # control law alone and add w max(0, g) dg/dx to -lambda'.
    outlined = outline_limits(problem, outline_above)
    # A problem with barriers has no boundary arcs: a barrier is infinite on them.
    barred = any(c.barrier is not None for c in problem.path_constraints)
    constraints = state_constraints(problem, None if barred else h, costates, outlined)
    if not penalties_when_riding and any(isinstance(c.boundary, RiddenAtRunTime)
                                         for c in constraints):
        constraints = tuple(replace(c, penalty=None) for c in constraints)
    penalized = [(c, c.penalty) for c in constraints if c.penalty is not None]
    penalty = sp.Add(*[w / 2 * sp.Max(0, c.expr) ** 2 for c, w in penalized])
    costate_dynamics = tuple(
        e - sp.Add(*[w * sp.Max(0, c.expr) * sp.diff(c.expr, s) for c, w in penalized])
        for e, s in zip(costate_dynamics, problem.states, strict=True))
    # Interior penalties (Lemma IP): d/dx w (-g)^-n = w n (-g)^-(n+1) dg/dx.
    n_bar = BARRIER_POWER
    barrier = sp.Add(*[c.barrier * (-c.expr) ** (-n_bar) for c in constraints
                       if c.barrier is not None])
    costate_dynamics = tuple(
        e - sp.Add(*[c.barrier * n_bar * (-c.expr) ** (-n_bar - 1) * sp.diff(c.expr, s)
                     for c in constraints if c.barrier is not None])
        for e, s in zip(costate_dynamics, problem.states, strict=True))
    penalty_and_barrier = penalty + barrier

    singular_arcs, singular_unsupported = [], []
    for sw in switching:
        arc, why = (derive_singular_arc(problem, h, law, costates, sw) if singular
                    else (None, "not derived: use derive(problem, singular=True)"))
        singular_arcs.append(arc)
        singular_unsupported.append(why)

    riding = None
    if outlined is not None and all(isinstance(c.boundary, RiddenAtRunTime) for c in constraints):
        _, tape, roots, root_of, sign_of = outlined
        orders = [1] * len(roots)
        for c, k in enumerate(root_of):
            orders[k] = constraints[c].order
        riding = RidingSystem(tape, roots, root_of, sign_of, orders=tuple(orders))
        sets = sets_at_run_time(riding.root_of, len(problem.controls), simultaneous,
                                 riding.orders)
    elif outlined is not None:
        sets = ()
    else:
        simultaneous = 2 if simultaneous is None else simultaneous
        sets = (arcs_of_sets(problem, h, constraints, simultaneous)
                if simultaneous > 1 and not barred else ())
    boundary = derive_boundary_conditions(problem, h_star + penalty_and_barrier, costates, taken)
    return PontryaginSystem(
        problem=problem, time=problem.time, states=problem.states, costates=costates,
        controls=problem.controls, params=problem.params,
        hamiltonian_full=h + penalty_and_barrier, control_law=law,
        switching_functions=switching, hamiltonian=h_star + penalty_and_barrier,
        running_cost=simplified(substitute(problem.running_cost, law)) + penalty_and_barrier,
        state_dynamics=state_dynamics, costate_dynamics=costate_dynamics, boundary=boundary,
        path_constraints=constraints, penalty=penalty, barrier=barrier,
        singular_arcs=tuple(singular_arcs),
        singular_unsupported=tuple(singular_unsupported), boundary_sets=sets, riding=riding)
