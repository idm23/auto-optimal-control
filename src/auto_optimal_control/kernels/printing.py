"""SymPy expressions as C99 text, and the smooth pieces the generated kernels are written in."""

import re

import sympy as sp
from sympy.printing.c import C99CodePrinter

from auto_optimal_control.symbolic.expressions import as_expr
from auto_optimal_control.symbolic.functions import greater, lesser


class _Printer(C99CodePrinter):
    """C99 printer that expands small integer and half-integer powers."""

    def print_pow(self, expr: sp.Pow) -> str:
        base, exp = expr.args
        if exp.is_Integer and 2 <= exp <= 4:
            b = self.parenthesize(base, 100)
            return "(" + "*".join([b] * int(exp)) + ")"
        if exp == -1:
            return f"(1.0/{self.parenthesize(base, 100)})"
        if exp.is_Integer and -4 <= exp <= -2:
            b = self.parenthesize(base, 100)
            return "(1.0/(" + "*".join([b] * int(-exp)) + "))"
        if exp == sp.Rational(1, 2):
            return f"sqrt({self._print(base)})"
        if exp == -sp.Rational(1, 2):
            return f"(1.0/sqrt({self._print(base)}))"
        if exp == sp.Rational(3, 2):
            b = self._print(base)
            return f"(({b})*sqrt({b}))"
        if exp == -sp.Rational(3, 2):
            b = self._print(base)
            return f"(1.0/(({b})*sqrt({b})))"
        return super()._print_Pow(expr)

    def print_true(self, expr: sp.logic.boolalg.BooleanTrue) -> str:
        return "1"

    def print_false(self, expr: sp.logic.boolalg.BooleanFalse) -> str:
        return "0"


# SymPy's printers dispatch on ``_print_<class name>``: bind the handlers under those names.
for _name, _handler in {"_print_Pow": _Printer.print_pow, "_print_BooleanTrue": _Printer.print_true,
                        "_print_BooleanFalse": _Printer.print_false}.items():
    setattr(_Printer, _name, _handler)


_PRINTER = _Printer()


def c_text(expr: sp.Basic) -> str:
    """An expression printed as C.

    Parameters
    ----------
    expr : sp.Basic
        The expression.

    Returns
    -------
    str
        The text.

    Raises
    ------
    TypeError
        If SymPy gives something other than text.
    """
    out = _PRINTER.doprint(expr)
    if not isinstance(out, str):
        raise TypeError(f"{expr!r} printed as {out!r}, not as C")
    return out


def c_identifier(name: str) -> str:
    """A C identifier derived from ``name``.

    Parameters
    ----------
    name : str
        The name.

    Returns
    -------
    str
        The identifier.
    """
    ident = re.sub(r"\W", "_", name or "problem")
    if not ident or ident[0].isdigit():
        ident = "p_" + ident
    return ident


def as_piecewise_abs(a: sp.Expr) -> sp.Expr:
    """``|a|`` as a Piecewise, which differentiates for any real ``a``.

    Parameters
    ----------
    a : sp.Expr
        The argument.

    Returns
    -------
    sp.Expr
        The expression.
    """
    return sp.Piecewise((a, a >= 0), (-a, True))


def arc_smooth(expr: sp.Expr) -> sp.Expr:
    """:func:`smooth` for boundary-arc kernels: Abs as Piecewise, and Min/Max as the
    unevaluated :mod:`~auto_optimal_control.symbolic.functions` (clipped riding controls
    are built with those already; see there for why).

    Parameters
    ----------
    expr : sp.Expr
        The expression.

    Returns
    -------
    sp.Expr
        The expression.
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = as_expr(expr.replace(sp.Abs, as_piecewise_abs))
    if expr.has(sp.Min, sp.Max):
        expr = as_expr(expr.replace(sp.Min, lesser).replace(sp.Max, greater))
    return expr


def smooth(expr: sp.Expr) -> sp.Expr:
    """Min/Max (saturated controls) and Abs as Piecewise, so they differentiate and print.

    SymPy differentiates ``Abs`` through ``re``/``im`` unless it can prove the
    argument real; as a Piecewise its derivative is the plain ``sign(a) a'``.

    Parameters
    ----------
    expr : sp.Expr
        The expression.

    Returns
    -------
    sp.Expr
        The expression.
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = as_expr(expr.replace(sp.Abs, as_piecewise_abs))
    if expr.has(sp.Min, sp.Max):
        expr = expr.rewrite(sp.Piecewise)
    return expr
