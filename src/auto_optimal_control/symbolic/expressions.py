"""SymPy calls typed for expressions.

``Basic.subs`` takes a mapping keyed by ``Basic | complex`` (a ``dict[Symbol, Expr]``
is not one: a mapping's keys are invariant) and returns ``Basic``. :func:`substitute`
takes any mapping of SymPy objects to SymPy objects or numbers, passes SymPy a ``dict``
(so the substitution is the same unordered one ``subs`` makes of a dict), and returns
an expression; :func:`as_expr` checks that what ``xreplace`` or ``replace`` returns is
one. SymPy annotates calling a :class:`~sympy.Function` class as returning a class (as
it does for an undefined function); :func:`applied` calls a defined one and returns the
expression it makes.
"""

from collections.abc import Mapping
from typing import TypeVar

import sympy as sp

K = TypeVar("K", bound=sp.Basic)


def substitute(expr: sp.Basic, mapping: Mapping[K, sp.Basic | complex]) -> sp.Expr:
    """``expr.subs(mapping)``, which must be an expression.

    Parameters
    ----------
    expr : sp.Basic
        The expression.
    mapping : Mapping[K, sp.Basic | complex]
        What replaces what.

    Returns
    -------
    sp.Expr
        The result.
    """
    pairs: dict[sp.Basic | complex, sp.Basic | complex] = dict(mapping.items())
    out = expr.subs(pairs)
    if not isinstance(out, sp.Expr):
        raise TypeError(f"substituting into {expr!r} gave {out!r}, not an expression")
    return out



def as_expr(value: sp.Basic) -> sp.Expr:
    """Check that a value is an expression.

    ``xreplace``, ``replace`` and the like are typed to return ``Basic`` even where an
    expression went in.

    Parameters
    ----------
    value : sp.Basic
        The value.

    Returns
    -------
    sp.Expr
        ``value``.
    """
    if not isinstance(value, sp.Expr):
        raise TypeError(f"{value!r} is not an expression")
    return value


def applied(fn: type[sp.Function], *args: sp.Basic | complex) -> sp.Expr:
    """``fn(*args)``, the expression a defined SymPy function makes of its arguments.

    Parameters
    ----------
    fn : type[sp.Function]
        The function.
    *args : sp.Basic | complex
        Its arguments.

    Returns
    -------
    sp.Expr
        The expression.
    """
    out = fn(*args)
    if not isinstance(out, sp.Expr):
        raise TypeError(f"{fn.__name__}{args} is not an expression")
    return out
