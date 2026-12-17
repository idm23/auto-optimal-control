"""Riding path constraints: the controls and multipliers of each arc, in closed form or at run time."""

import itertools
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from hybrid_variational_compiler import Graph, Outlined, Unsupported
from numpy.typing import NDArray

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector
from auto_optimal_control.symbolic.algebra import is_zero, solve_linear, tidy
from auto_optimal_control.symbolic.expressions import substitute
from auto_optimal_control.symbolic.functions import greater, lesser
from auto_optimal_control.symbolic.system import BoundaryArc, RiddenAtRunTime, StateConstraint

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.functions import Greater, Lesser

MAX_CONSTRAINT_ORDER = 8


def constraint_derivatives(problem: OptimalControlProblem, expr: sp.Expr) -> tuple[sp.Expr, ...]:
    """``(g, g', ..., g^(q))`` along the dynamics, stopping at the first that involves a control.

    Each derivative is ``dg/dt + dg/dx . f(t, x, u, p)`` with the controls
    symbolic, so ``q`` is the order of the constraint ``g <= 0``.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    expr : sp.Expr
        The constraint's ``g``.

    Returns
    -------
    tuple[sp.Expr, ...]
        The constraint and its derivatives.

    Raises
    ------
    ValueError
        If no control appears within :data:`MAX_CONSTRAINT_ORDER` derivatives.
    """
    t, controls = problem.time, problem.controls
    g = sp.sympify(expr)
    derivatives = [g]
    for _ in range(MAX_CONSTRAINT_ORDER):
        g = sp.diff(g, t) + sp.Add(*[sp.diff(g, x) * f for x, f in
                                     zip(problem.states, problem.dynamics, strict=True)])
        if not g.has(Outlined):
            g = sp.simplify(g)
        derivatives.append(g)
        if any(not is_zero(sp.diff(g, u)) for u in controls):
            return tuple(derivatives)
    raise ValueError(f"no control appears in the first {MAX_CONSTRAINT_ORDER} time derivatives "
                     f"of the path constraint {expr} <= 0: the controls cannot influence it")


def derive_boundary_arc(
    problem: OptimalControlProblem, h: sp.Expr, costates: Sequence[sp.Symbol], derivatives: Sequence[sp.Expr],
) -> tuple[BoundaryArc | None, str]:
    """The :class:`BoundaryArc` of a constraint with ``g^(q) = derivatives[-1]``,
    or ``(None, reason)``.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr
        The Hamiltonian, with the controls symbolic.
    costates : Sequence[sp.Symbol]
        The costate symbols.
    derivatives : Sequence[sp.Expr]
        The constraint and its derivatives (:func:`constraint_derivatives`).

    Returns
    -------
    tuple[BoundaryArc | None, str]
        The arc and an empty reason, or ``None`` and the reason.
    """
    order = len(derivatives) - 1
    if order > 3:
        return None, f"order {order}: exact arcs are supported for orders 1 to 3"
    if any(isinstance(cs, UnitVector) for cs in problem.control_sets):
        return None, "unit-vector control sets are not supported with exact arcs"
    if any(problem.time in e.free_symbols for e in derivatives[:order]):
        # At the entry H then jumps by pi . dN/dt, which shooting does not model.
        return None, "g, ..., g^(q-1) depend on time: exact arcs need a time-invariant limit"
    arc = riding_law(problem, h, [derivatives[-1]])
    if arc is None:
        return None, "g^(q) = 0 and dH/du + mu dg^(q)/du = 0 have no unique solution for u, mu"
    return arc, ""


def riding_law(
    problem: OptimalControlProblem, h: sp.Expr, gqs: Sequence[sp.Expr], constraints: tuple[int, ...] = (),
) -> BoundaryArc | None:
    """The arc that rides several limits at once, or ``None`` when that is not unique.

    The controls and the multipliers ``mu`` solve
    ``dH/du + sum mu_i dg_i^(q)/du = 0`` and ``g_i^(q) = 0``; the costates follow
    ``-d(H + sum mu_i g_i^(q))/dx``.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr
        The Hamiltonian, with the controls symbolic.
    gqs : Sequence[sp.Expr]
        The top derivative of each limit ridden.
    constraints : tuple[int, ...], default ()
        The limits' indices.

    Returns
    -------
    BoundaryArc | None
        The arc, or ``None`` when its controls or multipliers are not unique.
    """
    mus = [sp.Symbol(f"mu_b{i}" if len(gqs) > 1 else "mu_b") for i in range(len(gqs))]
    lagrangian = h + sp.Add(*[m * g for m, g in zip(mus, gqs, strict=True)])
    unknowns = [*problem.controls, *mus]
    eqs = [sp.diff(lagrangian, u) for u in problem.controls] + list(gqs)
    sol = solve_linear(eqs, unknowns)
    if sol is None:
        if len(gqs) > 1:
            return None
        try:
            sols = sp.solve(eqs, unknowns, dict=True)
        except NotImplementedError:
            sols = []
        if len(sols) != 1 or any(u not in sols[0] for u in unknowns):
            return None
        sol = sols[0]
    sol = {k: tidy(v) for k, v in sol.items()}
    sol = clipped_on_line(problem, lagrangian, gqs, mus, sol)
    law = {u: sol[u] for u in problem.controls}
    xdot = tuple(tidy(substitute(f, law)) for f in problem.dynamics)
    lamdot = tuple(tidy(-substitute(sp.diff(lagrangian, x), sol)) for x in problem.states)
    bounds = {cs.control: (cs.lower, cs.upper) for cs in problem.control_sets if isinstance(cs, Box)}
    multipliers = tuple(sol[m] for m in mus)
    return BoundaryArc(control=law, multiplier=multipliers[0], dynamics=xdot + lamdot,
                       hamiltonian=tidy(substitute(h, law)),
                       running_cost=tidy(substitute(problem.running_cost, law)),
                       bounds=bounds, constraints=tuple(constraints), multipliers=multipliers)


def _sample_values(symbols: Sequence[sp.Symbol], n: int, seed: int = 0) -> list[NDArray[np.float64]]:
    """Random values of ``symbols``: positive ones in [0.5, 2], others in [-2, 2]."""
    rng = np.random.default_rng(seed)
    return [rng.uniform(0.5, 2.0, n) if s.is_positive else rng.uniform(-2.0, 2.0, n)
            for s in symbols]


def _pivot(gqs: Sequence[sp.Expr], controls: Sequence[sp.Symbol]) -> sp.Symbol | None:
    """The control to keep as the free parameter of the line ``g^(q) = 0``: the one
    whose complement's coefficient matrix stays farthest from singular at random
    points (so the others can be solved for along the whole arc); None if no
    complement's determinant is a number there."""
    best, best_score = None, -1.0
    symbols = sorted({s for g in gqs for s in g.free_symbols if isinstance(s, sp.Symbol)} - set(controls), key=str)
    values = _sample_values(symbols, 64)
    for p in controls:
        others = [u for u in controls if u != p]
        a = sp.Matrix([[sp.diff(g, u) for u in others] for g in gqs])
        det = sp.lambdify(symbols, a.det(), "numpy")(*values)
        score = float(np.min(np.abs(np.broadcast_to(det, (64,)))))
        if score > best_score:
            best, best_score = p, score
    return best


def clipped_on_line(
    problem: OptimalControlProblem,
    lagrangian: sp.Expr,
    gqs: Sequence[sp.Expr],
    mus: Sequence[sp.Symbol],
    sol: Mapping[sp.Symbol, sp.Expr],
) -> Mapping[sp.Symbol, sp.Expr]:
    """``sol`` with the controls kept within their :class:`Box` bounds, when riding
    leaves a line of controls (one more control than limits ridden).

    ``g^(q) = 0`` then leaves one free parameter ``s``: the control kept free
    (:func:`_pivot`), with the others affine in it. Each bound on a control
    is an interval of ``s``, and with ``H`` convex the best point within all
    of them is the unconstrained ``s*`` clipped to their intersection. The
    multipliers come from the stationarity rows of the controls not at a
    bound, so they change branch where the clip does. Otherwise ``sol`` is
    returned as it is (and shooting reports how far the controls leave their
    bounds).

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    lagrangian : sp.Expr
        The Hamiltonian with the limits' multipliers.
    gqs : Sequence[sp.Expr]
        The top derivative of each limit ridden.
    mus : Sequence[sp.Symbol]
        The multipliers' symbols.
    sol : Mapping[sp.Symbol, sp.Expr]
        The unclipped controls and multipliers.

    Returns
    -------
    Mapping[sp.Symbol, sp.Expr]
        The controls and multipliers.
    """
    controls = list(problem.controls)
    boxes = {cs.control: cs for cs in problem.control_sets
             if isinstance(cs, Box) and cs.lower.is_finite and cs.upper.is_finite}
    if len(controls) != len(gqs) + 1 or not boxes:
        return sol
    p = _pivot(gqs, controls)
    if p is None:
        return sol
    others = [u for u in controls if u != p]
    along = solve_linear(list(gqs), others)
    if along is None:
        return sol
    # Candidate ends of the interval of s, with the control each one saturates.
    lows, highs = [], []
    if p in boxes:
        lows.append((boxes[p].lower, p))
        highs.append((boxes[p].upper, p))
    for u in others:
        if u not in boxes:
            continue
        beta = sp.diff(along[u], p)
        if is_zero(beta):
            continue                     # fixed by the limits alone: only checked
        alpha = along[u].subs(p, 0)
        a, b = (boxes[u].lower - alpha) / beta, (boxes[u].upper - alpha) / beta
        lows.append((lesser(a, b), u))
        highs.append((greater(a, b), u))
    if not lows:
        return sol
    s_star = sol[p]
    low = greater(*[e for e, _ in lows])
    high = lesser(*[e for e, _ in highs])
    s = lesser(greater(s_star, low), high)
    clipped = {p: s, **{u: along[u].subs(p, s) for u in others}}

    def at_end(
        ends: "Sequence[tuple[sp.Expr | Greater | Lesser, sp.Symbol]]", is_low: bool,
    ) -> dict[sp.Symbol, sp.Expr] | None:
        """Per multiplier, its value when the tightest of ``ends`` binds; None if the
        rows give the multipliers no unique solution."""
        values = []
        for _e, u in ends:
            # The rows of every control but the saturated one give the multipliers.
            rows = [substitute(sp.diff(lagrangian, v), clipped) for v in controls if v != u]
            m = solve_linear(rows, mus)
            if m is None:
                return None
            values.append(m)
        out = {}
        for mu in mus:
            # The tightest end: the largest low, or the smallest high. Each test is a
            # single comparison (SymPy's Piecewise can recurse on compound ones).
            pick = values[-1][mu]
            for k in range(len(ends) - 2, -1, -1):
                e = ends[k][0]
                # End k binds if it is at least as tight as every later one (an
                # earlier one that is tighter was picked before it).
                tests = [(e - f >= 0) if is_low else (f - e >= 0) for f, _ in ends[k + 1:]]
                pick = sp.Piecewise((values[k][mu], sp.And(*tests)), (pick, True))
            out[mu] = pick
        return out

    below, above = at_end(lows, True), at_end(highs, False)
    if below is None or above is None:
        return sol
    out = dict(clipped)
    for mu in mus:
        out[mu] = sp.Piecewise((below[mu], s_star - low < 0), (above[mu], s_star - high > 0),
                               (sol[mu], True))
    return out


def _exclusive(problem: OptimalControlProblem, a: StateConstraint, b: StateConstraint) -> bool:
    """Whether limits ``a`` and ``b`` can never be active together: ``g_a + g_b``
    does not depend on the states (a lower and an upper bound on one quantity)."""
    total = sp.simplify(a.expr + b.expr)
    return not (total.free_symbols & set(problem.states)) and total != 0


def arcs_of_sets(
    problem: OptimalControlProblem, h: sp.Expr, constraints: Sequence[StateConstraint], simultaneous: int,
) -> tuple[tuple[tuple[int, int], BoundaryArc], ...]:
    """Boundary arcs riding several limits at once: ``((indices, BoundaryArc), ...)``.

    Every set of up to ``simultaneous`` limits with exact arcs (and at most one
    per control) whose riding controls and multipliers are unique, leaving
    out pairs that exclude each other.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr
        The Hamiltonian, with the controls symbolic.
    constraints : Sequence[StateConstraint]
        The path constraints, with the arcs derived for each alone.
    simultaneous : int
        The most limits ridden at once.

    Returns
    -------
    tuple[tuple[tuple[int, int], BoundaryArc], ...]
        The indices and the arc of each set.
    """
    exact = [i for i, c in enumerate(constraints) if c.boundary is not None]
    largest = min(int(simultaneous), len(problem.controls), len(exact))
    out = []
    for size in range(2, largest + 1):
        for idx in itertools.combinations(exact, size):
            if any(_exclusive(problem, constraints[a], constraints[b])
                   for a, b in itertools.combinations(idx, 2)):
                continue
            arc = riding_law(problem, h, [constraints[i].derivatives[-1] for i in idx], idx)
            if arc is not None:
                out.append((idx, arc))
    return tuple(out)


def outline_limits(
    problem: OptimalControlProblem, above: int,
) -> tuple[list[sp.Expr], Graph, tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
    """Put large path constraints on a tape: ``(exprs, tape, roots, root_of, sign_of)``, or None.

    None when every constraint has at most ``above`` operations written out,
    or one uses something a tape does not record; the constraints then stay
    ordinary SymPy expressions.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    above : int
        Operations above which a constraint is large.

    Returns
    -------
    tuple[list[sp.Expr], Graph, tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None
        The constraints as expressions, the tape, its roots, and each constraint's root and sign.
    """
    limits = problem.path_constraints
    if above is None or not any(sp.count_ops(c.expr) > above for c in limits):
        return None
    variables = {problem.time, *problem.states}
    tape, rng = Graph(), np.random.default_rng(0)
    points = [{}, {}]

    def values(i: int) -> NDArray[np.float64]:
        for point in points:
            for name in tape.input_names(i):
                point.setdefault(name, float(rng.uniform(0.5, 1.5)))
        return np.array([tape.evaluate([i], point)[0] for point in points])

    exprs, roots, seen, root_of, sign_of = [], [], [], [], []
    for c in limits:
        terms = sp.Add.make_args(c.expr)
        state = sp.Add(*[e for e in terms if e.free_symbols & variables])
        rest = sp.Add(*[e for e in terms if not e.free_symbols & variables])
        try:
            step = tape.from_sympy(state)
        except Unsupported:
            return None
        v = values(step)
        scale = 1e-9 * max(1.0, float(np.max(np.abs(v))))
        match = None                      # (root, sign) of a root seen before
        for j, other in enumerate(seen):
            if np.all(np.abs(v - other) < scale):
                match = (j, 1)
            elif np.all(np.abs(v + other) < scale):
                match = (j, -1)
            if match is not None:
                break
        if match is None:
            match = (len(roots), 1)
            roots.append(step)
            seen.append(v)
        k, sign = match
        root_of.append(k)
        sign_of.append(sign)
        exprs.append(sign * tape.outlined(roots[k]) + rest)
    return exprs, tape, tuple(roots), tuple(root_of), tuple(sign_of)


def rides_at_run_time(problem: OptimalControlProblem, derivatives_of: Sequence[Sequence[sp.Expr]]) -> str:
    """Whether boundary arcs of these limits can be solved at run time, or why not.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    derivatives_of : Sequence[Sequence[sp.Expr]]
        Each limit and its derivatives.

    Returns
    -------
    str
        An empty text when they can, else the reason.
    """
    if any(not isinstance(cs, Box) for cs in problem.control_sets):
        return "unit-vector control sets are not supported with exact arcs"
    z_free_bounds = {problem.time, *problem.states}
    if any((cs.lower.free_symbols | cs.upper.free_symbols) & z_free_bounds
           for cs in problem.control_sets if isinstance(cs, Box)):
        return "limits this large need control bounds free of the states and time"
    if any(not 2 <= len(d) <= 4 for d in derivatives_of):
        return "limits this large are supported at orders 1 to 3"
    t, u = problem.time, problem.controls
    z_free = {problem.time, *problem.states}
    h_like = [problem.running_cost, *problem.dynamics]
    if any(t in e.free_symbols for e in h_like):
        return "limits this large need autonomous dynamics and cost"
    if any(sp.diff(f, a, b) != 0 for f in problem.dynamics for a in u for b in u):
        return "limits this large need dynamics affine in the controls"
    second = [sp.diff(problem.running_cost, a, b) for a in u for b in u]
    if any(e.free_symbols & z_free for e in second):
        return "limits this large need a running cost quadratic in the controls"
    if sp.Matrix(len(u), len(u), second).is_zero_matrix:
        return "limits this large need a running cost strictly convex in the controls"
    return ""


# Sets of limits ridden at once, solved at run time, beyond which a larger set size is
# not derived by default (the table of sets goes into the compiled module, a few bytes
# per set). Rate and torque limits on six joints have 94,424 sets of two to six: an
# optimal motion can ride as many limits as there are controls, and a route that meets
# a set it cannot ride stalls against it.
MAX_RUN_TIME_SETS = 1 << 17


def sets_at_run_time(
    root_of: Sequence[int], n_controls: int, simultaneous: int | None, orders: Sequence[int] = (),
) -> tuple[tuple[tuple[int, int], None], ...]:
    """Each set of up to ``simultaneous`` limits, at most one per root and per control.

    Limits of order 3 or more are left out: they are only touched, never ridden.
    ``simultaneous=None`` takes sets as large as the controls allow, but stops
    before the size whose sets would take the count past :data:`MAX_RUN_TIME_SETS`
    (with rate and torque limits on six joints, every size up to six).

    Parameters
    ----------
    root_of : Sequence[int]
        Each limit's root on the tape.
    n_controls : int
        Number of controls.
    simultaneous : int | None
        The most limits ridden at once, or ``None``.
    orders : Sequence[int], default ()
        Each root's order.

    Returns
    -------
    tuple[tuple[tuple[int, int], None], ...]
        The sets' indices, each with no symbolic arc.
    """
    by_root = {}
    for c, k in enumerate(root_of):
        if orders and orders[k] >= 3:
            continue
        by_root.setdefault(k, []).append(c)
    largest = min(n_controls if simultaneous is None else simultaneous, n_controls, len(by_root))
    out = []
    for size in range(2, largest + 1):
        these = [(tuple(sorted(limits)), None)
                 for chosen in itertools.combinations(sorted(by_root), size)
                 for limits in itertools.product(*[by_root[k] for k in chosen])]
        if simultaneous is None and len(out) + len(these) > MAX_RUN_TIME_SETS:
            break
        out += these
    return tuple(out)


def state_constraints(
    problem: OptimalControlProblem,
    h: sp.Expr | None = None,
    costates: Sequence[sp.Symbol] = (),
    outlined: tuple[Sequence[sp.Expr], Graph, Sequence[int], Sequence[int], Sequence[int]] | None = None,
) -> tuple[StateConstraint, ...]:
    """Each path constraint with its order, its derivatives and its boundary arc.

    Warns about a constraint of order 4 or more, whose optimal arcs can chatter.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    h : sp.Expr | None, default None
        The Hamiltonian, with the controls symbolic; ``None`` derives no arcs.
    costates : Sequence[sp.Symbol], default ()
        The costate symbols.
    outlined : tuple[Sequence[sp.Expr], Graph, Sequence[int], Sequence[int], Sequence[int]] | None, default None
        The constraints on a tape (:func:`outline_limits`).

    Returns
    -------
    tuple[StateConstraint, ...]
        The constraints.
    """
    out = []
    exprs = [c.expr for c in problem.path_constraints] if outlined is None else outlined[0]
    derivatives_of = [constraint_derivatives(problem, e) for e in exprs]
    why_not = rides_at_run_time(problem, derivatives_of) if outlined is not None else ""
    for c, expr, derivatives in zip(problem.path_constraints, exprs, derivatives_of, strict=True):
        order = len(derivatives) - 1
        if order >= 4:
            warnings.warn(
                f"path constraint {c.name!r} has order {order}. Optimal solutions that ride a "
                "constraint of order 4 or more can chatter (infinitely many touch points), "
                "so only its penalty and termination are meaningful", stacklevel=3)
        if outlined is not None:
            arc, why = (None, why_not) if why_not else (RiddenAtRunTime(), "")
        else:
            arc, why = (None, "") if h is None else derive_boundary_arc(problem, h, costates, derivatives)
        out.append(StateConstraint(name=c.name, expr=expr, order=order,
                                   derivatives=derivatives, penalty=c.penalty, boundary=arc,
                                   unsupported=why, barrier=c.barrier))
    return tuple(out)
