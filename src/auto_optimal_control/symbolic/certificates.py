"""Properties of a problem's expressions that solver rules may rely on.

Each :class:`Certificate` states a property, whether it holds (``True``,
``False``, or ``None`` when it could not be decided), and how that was
established:

- ``"exact"``: proved from the SymPy expressions.
- ``"by construction"``: proved by a lemma about how the expression was built,
  with the lemma's inputs checked (the constructor records it in
  ``problem.certified``).
- ``"unknown"``: not decided; rules that need it stay off.

The properties and the rules they license are set out in
``docs/notes/structure_certificates.md``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import sympy as sp

if TYPE_CHECKING:
    from auto_optimal_control.problem import OptimalControlProblem

D = TypeVar("D")


@dataclass(frozen=True, eq=False)
class ControlAffineDetail:
    """C1's evidence: the control matrix ``G`` and its rank (None unless constant)."""

    G: sp.Matrix
    rank: int | None


@dataclass(frozen=True, eq=False)
class ConvexDetail:
    """C2's evidence: the running cost's Hessian in the controls."""

    R: sp.Matrix


@dataclass(frozen=True)
class SaturationDetail:
    """C5's evidence: the controls a bound clips, by name."""

    clipped: list[str]


@dataclass(frozen=True)
class ReversalDetail:
    """C6's evidence: the reversal's signs (None: none found), and with them how the
    limits map (None: the dynamics do not reverse, so no limit was mapped) and the lemma
    a mapping known by construction rests on (None: mapped exactly)."""

    state_signs: list[int] | None
    control_signs: list[int] | None
    limit_map: list[int | None] | None = None
    lemma: str | None = None


@dataclass(frozen=True)
class Certificate(Generic[D]):
    """One property of a problem: whether it holds, how that is known, and details."""

    name: str
    holds: bool | None            # None: undecided
    how: str                      # "exact", "by construction" or "unknown"
    detail: D

    def __bool__(self) -> bool:
        return self.holds is True


def _free_of(expr: sp.Expr, symbols: Sequence[sp.Symbol]) -> bool:
    return not (sp.sympify(expr).free_symbols & set(symbols))


@dataclass(frozen=True)
class Certificates:
    """Every certificate :func:`certify` gives, each with its own evidence."""

    control_affine: Certificate[ControlAffineDetail]
    strictly_convex_in_control: Certificate[ConvexDetail]
    smooth_except_saturation: Certificate[SaturationDetail]
    cyclic_states: Certificate[list[sp.Symbol]]
    time_reversible: Certificate[ReversalDetail]
    mass_matrix_positive_definite: Certificate[str | None]
    limit_control_rows: Certificate[dict[str, tuple[int, int]] | None]


def certify(problem: "OptimalControlProblem") -> Certificates:
    """The certificates of ``problem``, by name (see the module docstring).

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.

    Returns
    -------
    Certificates
        The certificates.
    """
    t, x, u = problem.time, list(problem.states), list(problem.controls)
    f = sp.Matrix(problem.dynamics)

    # C1: dynamics affine in the controls, with a constant control matrix of full column rank.
    g_mat = f.jacobian(u) if u else sp.zeros(len(x), 0)
    affine = all(_free_of(e, u) for e in g_mat)
    constant = affine and all(_free_of(e, [t, *x]) for e in g_mat)
    rank = g_mat.rank() if constant else None
    control_affine = Certificate("control_affine", affine and constant and rank == len(u), "exact",
                                 ControlAffineDetail(G=g_mat, rank=rank))

    # C2: Hessian of the running cost in the controls constant and positive definite.
    ell = sp.sympify(problem.running_cost)
    hess = sp.hessian(ell, u) if u else sp.zeros(0, 0)
    const_r = all(_free_of(e, [t, *x, *u]) for e in hess)
    pd = None
    if const_r and u:
        if hess.is_diagonal():
            signs = [sp.sympify(d).is_positive for d in hess.diagonal()]
            pd = True if all(s is True for s in signs) else (False if any(s is False for s in signs) else None)
        else:
            pd = hess.is_positive_definite
    convex = Certificate("strictly_convex_in_control", (const_r and pd) if pd is not None else None,
                         "exact" if pd is not None else "unknown", ConvexDetail(R=hess))

    # C5: the control law is smooth except where a bounded control saturates.
    bounded = [str(getattr(cs, "control", cs)) for cs in problem.control_sets]
    smooth = Certificate("smooth_except_saturation", True, "exact", SaturationDetail(clipped=bounded))

    # C7: cyclic coordinates, in no dynamics, cost or limit: their costates are constant.
    used = set()
    for e in [*problem.dynamics, problem.running_cost, problem.terminal_cost,
              *[c.expr if hasattr(c, "expr") else c for c in problem.path_constraints]]:
        used |= sp.sympify(e).free_symbols
    cyclic = [s for s in x if s not in used]
    cyclic_states = Certificate("cyclic_states", bool(cyclic), "exact", cyclic)

    # C6: time reversal. Signs r on the states and s on the controls with
    # f(r x, s u) = -r f(x, u), found along chains x_i' = x_k and x_i' = u_k.
    found = _reversal_signs(problem)
    signs, controls_sign = found if found is not None else (None, None)
    lemma: str | None = None
    limit_map: list[int | None] | None = None
    how = "exact"
    rev = False
    sub: dict[sp.Basic, sp.Basic] = {}
    if signs is not None and controls_sign is not None:
        sub = {**{s: r * s for s, r in zip(x, signs, strict=True)},
               **{v: c * v for v, c in zip(u, controls_sign, strict=True)}}
        rev = all(sp.expand(fe.xreplace(sub) + r * fe) == 0 for fe, r in zip(problem.dynamics, signs, strict=True))
        rev = rev and sp.expand(ell.xreplace(sub) - ell) == 0 and _free_of(ell, [t]) and \
            all(_free_of(e, [t]) for e in problem.dynamics)
    if rev:
        limits = [c.expr if hasattr(c, "expr") else c for c in problem.path_constraints]
        claimed = problem.certified.limits_time_reversible
        # Reversal must map the set of limits to itself (a rate limit's two sides swap).
        names = [c.name if hasattr(c, "name") else str(i) for i, c in enumerate(problem.path_constraints)]
        small = [i for i, e in enumerate(limits) if sp.count_ops(e) <= 2000]
        pool = {i: sp.expand(limits[i]) for i in small}
        image = {}
        for i in small:
            mapped = sp.expand(limits[i].xreplace(sub))
            image[i] = next((k for k, e in pool.items() if e == mapped), None)
        exact_ok = all(v is not None for v in image.values())
        if len(small) == len(limits):
            rev = exact_ok
        elif claimed is not None and exact_ok:
            lemma, by_name = claimed
            how = "by construction"
            for i, nm in enumerate(names):
                if i not in image:
                    image[i] = names.index(by_name.get(nm, nm)) if by_name.get(nm, nm) in names else None
            rev = all(v is not None for v in image.values())
        else:
            rev, how = None, "unknown"
        limit_map = [image.get(i) for i in range(len(limits))]
    detail = ReversalDetail(state_signs=signs, control_signs=controls_sign, limit_map=limit_map, lemma=lemma)
    reversible = Certificate("time_reversible", rev, how if rev is not None else "unknown", detail)

    # C3/C4 by construction, from the constructor.
    mass = problem.certified.mass_matrix_positive_definite
    rows = problem.certified.limit_control_rows
    return Certificates(
        control_affine=control_affine,
        strictly_convex_in_control=convex,
        smooth_except_saturation=smooth,
        cyclic_states=cyclic_states,
        time_reversible=reversible,
        mass_matrix_positive_definite=(
            Certificate("mass_matrix_positive_definite", mass[0], "by construction", mass[1])
            if mass is not None else Certificate("mass_matrix_positive_definite", None, "unknown", None)),
        limit_control_rows=(
            Certificate("limit_control_rows", rows[0], "by construction", rows[1])
            if rows is not None else Certificate("limit_control_rows", None, "unknown", None)),
    )


def _reversal_signs(problem: "OptimalControlProblem") -> tuple[list[int], list[int]] | None:
    """State and control signs for time reversal, from chains ``x_i' = +-x_k`` or ``+-u_k``.

    Reversal maps ``x(t) -> r x(T - t)``, so ``x_i' = x_k`` needs ``r_k = -r_i``. None
    when some state's derivative is not a single signed state or control, or the signs
    conflict."""
    x, u = list(problem.states), list(problem.controls)
    r: dict[sp.Basic, int | None] = dict.fromkeys(x)
    c: dict[sp.Basic, int | None] = dict.fromkeys(u)
    links = []
    for s, fe in zip(x, problem.dynamics, strict=True):
        fe = sp.sympify(fe)
        sign, var = (1, fe) if fe.is_Symbol else ((-1, -fe) if (-fe).is_Symbol else (None, None))
        if var is None or sign is None or (var not in r and var not in c):
            return None
        links.append((s, var, sign))
    # Positions (states nothing else integrates into) take +1, then propagate.
    targets = {var for _, var, _ in links}
    for s in x:
        if s not in targets:
            r[s] = 1
    for _ in range(len(x) + len(u)):
        for s, var, _sign in links:
            rs = r[s]
            if rs is None:
                continue
            want = -rs                    # x~ = r x(T - t): x_i' = +-x_k needs r_k = -r_i
            book = r if var in r else c
            if book[var] is None:
                book[var] = want
            elif book[var] != want:
                return None
    state_signs = [v for v in (r[s] for s in x) if v is not None]
    control_signs = [v for v in (c[w] for w in u) if v is not None]
    if len(state_signs) != len(x) or len(control_signs) != len(u):
        return None
    return state_signs, control_signs
