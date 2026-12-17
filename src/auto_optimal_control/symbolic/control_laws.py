"""The control that minimizes the Hamiltonian, for each kind of control set."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector
from auto_optimal_control.symbolic.algebra import SIMPLIFY_LIMIT_OPS, is_zero, new_symbol, simplified
from auto_optimal_control.symbolic.expressions import as_expr, substitute
from auto_optimal_control.symbolic.system import SwitchingFunction

if TYPE_CHECKING:
    pass


def _eliminate_unit_vector(h: sp.Expr, cs: UnitVector) -> tuple[dict[sp.Symbol, sp.Expr], sp.Expr]:
    b = [sp.diff(h, u) for u in cs.controls]
    for bi in b:
        for u in cs.controls:
            if not is_zero(sp.diff(bi, u)):
                raise ValueError(f"H must be linear in the unit vector {cs.controls}")
    # A large b (an orbit transfer's) is past simplify(), which would cancel its common
    # factors (thrust, throttle, mass) between b and ||b||: take them out first, so the
    # direction does not depend on the throttle (it was substituted in, and the law grew
    # tenfold).
    # factor() exposes common factors (thrust, throttle, mass) that the
    # square root can then pull out by their sign assumptions.
    norm = sp.sqrt(sp.factor(sp.Add(*[bi ** 2 for bi in b])))
    raw = [-bi / norm for bi in b]
    if all(sp.count_ops(e) <= SIMPLIFY_LIMIT_OPS for e in raw):
        law = {u: sp.simplify(e) for u, e in zip(cs.controls, raw, strict=True)}
    else:
        common = _common_nonnegative_factor(b)
        b_dir = [sp.factor_terms(bi) / common for bi in b]
        unit_norm = sp.sqrt(sp.factor(sp.Add(*[bi ** 2 for bi in b_dir])))
        norm = common * unit_norm
        law = {u: simplified(-bi / unit_norm) for u, bi in zip(cs.controls, b_dir, strict=True)}
    # H is linear in u, so H(u*) = H(0) + b . u* = H(0) - ||b||.
    h_star = h.subs(dict.fromkeys(cs.controls, 0)) - norm
    return law, h_star


def _common_nonnegative_factor(exprs: Sequence[sp.Expr]) -> sp.Expr:
    """The product of the factors, known to be nonnegative, that every nonzero one of
    ``exprs`` has once its common terms are taken out (``factor_terms``)."""
    common = None
    for e in exprs:
        if e == 0:
            continue
        counts = {}
        for f in sp.Mul.make_args(sp.factor_terms(e)):
            base, n = f.as_base_exp()
            if n.is_Integer and base.is_nonnegative:
                counts[base] = counts.get(base, 0) + int(n)
        common = counts if common is None else {
            x: (min(n, common[x]) if n > 0 else max(n, common[x]))
            for x, n in counts.items() if x in common and (n > 0) == (common[x] > 0)}
    return sp.Mul(*[x ** n for x, n in (common or {}).items()])


def _eliminate_box(h: sp.Expr, cs: Box) -> tuple[dict[sp.Symbol, sp.Expr], SwitchingFunction | None]:
    u = cs.control
    d1 = sp.diff(h, u)
    d2 = simplified(sp.diff(d1, u))
    if d2 == 0:
        if not (cs.lower.is_finite and cs.upper.is_finite):
            raise ValueError(f"H is linear in {u}: both of its bounds must be finite")
        s = simplified(d1)
        law = sp.Piecewise((cs.upper, s < 0), (cs.lower, True))
        return {u: law}, SwitchingFunction(u, s, cs.lower, cs.upper)
    if not is_zero(sp.diff(d2, u)):
        raise NotImplementedError(f"H is neither linear nor quadratic in the bounded control {u}")
    if d2.is_positive is not True:
        raise ValueError(
            f"cannot show d2H/d{u}2 = {d2} is positive. Declare the symbols it depends on "
            f"with positive=True if it is (a negative value means H has no minimum in {u})")
    u_free = u - d1 / d2
    # Past simplify(), u would stay in its own law: d1 is linear in u, so the minimizer
    # is -d1(u = 0) / d2 exactly.
    u_free = -d1.subs(u, 0) / d2 if sp.count_ops(u_free) > SIMPLIFY_LIMIT_OPS else sp.simplify(u_free)
    law = u_free
    # Evaluating Max and Min compares their arguments (factor_terms on each), which on
    # a large law (a regularized throttle under J2) ran for over an hour: built as
    # they stand above the limit, as simplified leaves a large expression alone.
    evaluate = sp.count_ops(u_free) <= SIMPLIFY_LIMIT_OPS
    if cs.lower.is_finite is not False:
        law = sp.Max(law, cs.lower, evaluate=evaluate)
    if cs.upper.is_finite is not False:
        law = sp.Min(law, cs.upper, evaluate=evaluate)
    return {u: law}, None


def _positive_definite(m: sp.MatrixBase) -> bool | None:
    if m.shape == (1, 1):
        return m[0, 0].is_positive
    return m.is_positive_definite


def _eliminate_unconstrained(h: sp.Expr, controls: Sequence[sp.Symbol]) -> dict[sp.Symbol, sp.Expr]:
    eqs = [sp.diff(h, u) for u in controls]
    solutions = sp.solve(eqs, controls, dict=True)
    if not solutions:
        raise ValueError(f"dH/du = 0 has no closed-form solution for {controls}")
    hessian = sp.hessian(h, controls)
    graded = []
    for sol in solutions:
        if set(sol) != set(controls):
            continue                     # not an isolated stationary point
        pd = _positive_definite(sp.simplify(hessian.subs(sol)))
        if pd is not False:
            graded.append((pd, sol))
    certain = [sol for pd, sol in graded if pd]
    if len(certain) == 1:
        return certain[0]
    if len(graded) == 1:
        return graded[0][1]
    raise ValueError(
        f"dH/du = 0 does not give a unique minimizer for {controls}: {solutions}. "
        "For a direction, use a UnitVector control set; for bounds, a Box.")


def _resolve(law: Mapping[sp.Symbol, sp.Expr], controls: Sequence[sp.Symbol]) -> dict[sp.Symbol, sp.Expr]:
    """Substitute laws into each other until no control symbol remains."""
    resolved = dict(law)
    for _ in range(len(controls) + 1):
        changed = False
        for u, expr in resolved.items():
            if not expr.free_symbols & resolved.keys():
                continue          # subs() would only walk it: minutes on an orbit's law
            new = substitute(expr, resolved)
            if new != expr:
                resolved[u] = new
                changed = True
        if not changed:
            break
    for u, expr in resolved.items():
        left = expr.free_symbols & set(controls)
        if left:
            raise ValueError(f"control law for {u} still depends on {sorted(map(str, left))}")
    return resolved


def derive_control_law(
    problem: OptimalControlProblem, h: sp.Expr,
) -> tuple[dict[sp.Symbol, sp.Expr], tuple[SwitchingFunction, ...], sp.Expr]:
    """The control that minimizes the Hamiltonian, one control set at a time.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr
        The Hamiltonian, with the controls symbolic.

    Returns
    -------
    tuple[dict[sp.Symbol, sp.Expr], tuple[SwitchingFunction, ...], sp.Expr]
        The law by control, the switching functions, and the Hamiltonian at the optimal control.
    """
    in_set = set()
    boxes, vectors = [], []
    for cs in problem.control_sets:
        in_set.update(cs.controls)
        (vectors if isinstance(cs, UnitVector) else boxes).append(cs)
    free = [u for u in problem.controls if u not in in_set]

    # Treat bounded controls with a nonnegative (nonpositive) range as such
    # while directions are eliminated, so norms factor them out.
    signed = {}
    for cs in boxes:
        if cs.lower.is_nonnegative:
            signed[cs.control] = sp.Dummy(cs.control.name, nonnegative=True)
        elif cs.upper.is_nonpositive:
            signed[cs.control] = sp.Dummy(cs.control.name, nonpositive=True)
    unsigned = {d: u for u, d in signed.items()}

    law, switching = {}, []
    h_s = h.subs(signed)
    for cs in vectors:
        part, h_s = _eliminate_unit_vector(h_s, cs)
        law.update({u: e.subs(unsigned) for u, e in part.items()})
    h_s = h_s.subs(unsigned)
    for cs in boxes:
        part, sw = _eliminate_box(h_s, cs)
        law.update(part)
        if sw is not None:
            switching.append(sw)
        h_s = substitute(h_s, part)
    if free:
        part = _eliminate_unconstrained(h_s, free)
        law.update(part)
        h_s = substitute(h_s, part)

    law = _resolve(law, problem.controls)
    # Switching functions may still contain controls of other sets.
    switching = [SwitchingFunction(sw.control, simplified(sw.expr.subs(law)), sw.lower, sw.upper)
                 for sw in switching]
    return {u: law[u] for u in problem.controls}, tuple(switching), simplified(h_s)


def bang_bang_controls(problem: OptimalControlProblem) -> tuple[sp.Symbol, ...]:
    """The controls the Hamiltonian is linear in, on a :class:`Box`: the control law alone.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.

    Returns
    -------
    tuple[sp.Symbol, ...]
        The controls.
    """
    if not any(isinstance(cs, Box) for cs in problem.control_sets):
        return ()
    taken = {s.name for s in (problem.time, *problem.states, *problem.controls, *problem.params)}
    costates = tuple(new_symbol(f"lam_{s.name}", taken, real=True) for s in problem.states)
    h = problem.running_cost + sp.Add(*[lam_k * f for lam_k, f in zip(costates, problem.dynamics, strict=True)])
    return tuple(sw.control for sw in derive_control_law(problem, h)[1])


def substitute_law(expr: sp.Expr, law: Mapping[sp.Symbol, sp.Expr]) -> sp.Expr:
    """Replace the controls by their laws, as ``expr.subs(law)`` does but structurally.

    A law may hold a control eliminated after it. ``subs`` tries every subexpression
    against every key, which on a problem with many controls and large laws costs
    minutes.

    Parameters
    ----------
    expr : sp.Expr
        The expression.
    law : Mapping[sp.Symbol, sp.Expr]
        The law by control.

    Returns
    -------
    sp.Expr
        The expression, free of the controls.
    """
    controls = set(law)
    for _ in range(len(law) + 1):
        if not expr.free_symbols & controls:
            return expr
        expr = as_expr(expr.xreplace(law))
    return substitute(expr, law)
