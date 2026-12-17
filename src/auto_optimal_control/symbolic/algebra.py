"""The symbolic tools the derivation shares: new symbols, cautious simplification, linear solves."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import sympy as sp

if TYPE_CHECKING:
    pass


def new_symbol(name: str, taken: set[str], **assumptions: bool) -> sp.Symbol:
    """A symbol whose name the problem does not use yet.

    Parameters
    ----------
    name : str
        The symbol's name.
    taken : set[str]
        Names in use; ``name`` is added.
    **assumptions : bool
        The symbol's SymPy assumptions.

    Returns
    -------
    sp.Symbol
        The symbol.

    Raises
    ------
    ValueError
        If the name is taken.
    """
    if name in taken:
        raise ValueError(f"cannot create symbol {name!r}: a problem symbol already uses that name")
    taken.add(name)
    return sp.Symbol(name, **assumptions)


def is_zero(expr: sp.Expr) -> bool:
    """Whether an expression simplifies to zero.

    Parameters
    ----------
    expr : sp.Expr
        The expression.

    Returns
    -------
    bool
        Whether it does.
    """
    return sp.simplify(expr) == 0


# derive() simplifies the expressions it writes out: they read best that way, and on
# the small expressions of most problems it costs little (the largest state or costate
# rate of the examples and benchmarks has 153 operations written out, the cart-pole's).
# On a large one, such as a low-thrust transfer in equinoctial elements (orbits.py),
# simplify() runs for many minutes, mostly in trigsimp, while code generation shares
# common subexpressions anyway; an expression above this many operations is kept as it is.
SIMPLIFY_LIMIT_OPS = 400


def simplified(expr: sp.Expr) -> sp.Expr:
    """``simplify(expr)``, or ``expr`` as it is above :data:`SIMPLIFY_LIMIT_OPS`.

    Parameters
    ----------
    expr : sp.Expr
        The expression.

    Returns
    -------
    sp.Expr
        The simplified expression, or ``expr``.
    """
    if sp.count_ops(expr) > SIMPLIFY_LIMIT_OPS:
        return expr
    return sp.simplify(expr)


# simplify() is kept for small expressions, where it reads best; on larger
# ones it can take minutes (trigsimp on a two-link arm's boundary arcs), and
# code generation shares their common subexpressions anyway.
SIMPLIFY_MAX_OPS = 40


def tidy(expr: sp.Expr) -> sp.Expr:
    """``simplify(expr)`` when it is small, else ``expr`` as it is.

    Parameters
    ----------
    expr : sp.Expr
        The expression.

    Returns
    -------
    sp.Expr
        The simplified expression, or ``expr``.
    """
    if sp.count_ops(expr) <= SIMPLIFY_MAX_OPS:
        return sp.simplify(expr)
    return expr


def solve_linear(eqs: Sequence[sp.Expr], unknowns: Sequence[sp.Symbol]) -> dict[sp.Symbol, sp.Expr] | None:
    """The unique solution of equations linear in ``unknowns``, or None.

    None when they are not linear (the caller falls back to ``sp.solve``) or
    have no unique solution.

    Parameters
    ----------
    eqs : Sequence[sp.Expr]
        Expressions to make zero.
    unknowns : Sequence[sp.Symbol]
        The unknowns.

    Returns
    -------
    dict[sp.Symbol, sp.Expr] | None
        The value of each unknown, or ``None``.
    """
    try:
        a, b = sp.linear_eq_to_matrix(eqs, unknowns)
    except ValueError:                # sympy's NonlinearError is one
        return None
    if a.shape[0] != a.shape[1]:
        return None
    det = sp.cancel(a.det())
    if det == 0:
        return None
    x = a.LUsolve(b)
    return dict(zip(unknowns, x, strict=True))
