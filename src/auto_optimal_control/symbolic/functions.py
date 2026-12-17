"""Min, max and the unit step, left unevaluated for large symbolic expressions.

SymPy's ``Min`` and ``Max`` re-simplify their arguments (``gcd_terms`` and
argument collapsing) each time an expression holding them is rebuilt, by
``subs``, ``xreplace`` or ``diff``. As a ``Piecewise``, the result is folded
and its conditions simplified. On the clipped boundary-arc laws of a two-link
arm either takes minutes. These functions do nothing on construction. They
differentiate into :class:`Step`, print as ``fmin``/``fmax`` in C and as
``numpy.minimum``/``numpy.maximum`` through ``lambdify``.
"""

from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.symbolic.expressions import applied, as_expr

if TYPE_CHECKING:
    from sympy.printing.printer import Printer

    from auto_optimal_control.kernels.printing import _Printer


class Step(sp.Function):
    """The unit step, 1/2 at zero. Its derivative is taken as zero: it only appears
    in the first derivatives of clipped laws."""

    nargs = 1

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        """The derivative: zero.

        Parameters
        ----------
        argindex : int, default 1
            Which argument, counted from 1.

        Returns
        -------
        sp.Expr
            Zero.
        """
        return sp.S.Zero

    def _ccode(self, printer: "_Printer") -> str:
        a = printer._print(self.args[0])
        return f"((({a}) > 0) ? 1.0 : ((({a}) < 0) ? 0.0 : 0.5))"

    def _numpycode(self, printer: "Printer") -> str:
        return f"numpy.heaviside({printer._print(self.args[0])}, 0.5)"


class Lesser(sp.Function):
    """``min(a, b)``, unevaluated."""

    nargs = 2

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        """The derivative: a :class:`Step`, one where this argument is the smaller.

        Parameters
        ----------
        argindex : int, default 1
            Which argument, counted from 1.

        Returns
        -------
        sp.Expr
            The derivative.
        """
        a, b = (as_expr(e) for e in self.args)
        return applied(Step, b - a) if argindex == 1 else applied(Step, a - b)

    def _ccode(self, printer: "_Printer") -> str:
        return f"fmin({printer._print(self.args[0])}, {printer._print(self.args[1])})"

    def _numpycode(self, printer: "Printer") -> str:
        return f"numpy.minimum({printer._print(self.args[0])}, {printer._print(self.args[1])})"


class Greater(sp.Function):
    """``max(a, b)``, unevaluated."""

    nargs = 2

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        """The derivative: a :class:`Step`, one where this argument is the larger.

        Parameters
        ----------
        argindex : int, default 1
            Which argument, counted from 1.

        Returns
        -------
        sp.Expr
            The derivative.
        """
        a, b = (as_expr(e) for e in self.args)
        return applied(Step, a - b) if argindex == 1 else applied(Step, b - a)

    def _ccode(self, printer: "_Printer") -> str:
        return f"fmax({printer._print(self.args[0])}, {printer._print(self.args[1])})"

    def _numpycode(self, printer: "Printer") -> str:
        return f"numpy.maximum({printer._print(self.args[0])}, {printer._print(self.args[1])})"


def lesser(*args: sp.Expr | float) -> sp.Expr:
    """The smallest of ``args``, as nested :class:`Lesser`.

    Parameters
    ----------
    *args : sp.Expr | float
        The expressions.

    Returns
    -------
    sp.Expr
        The expression.
    """
    out = as_expr(sp.sympify(args[0]))
    for a in args[1:]:
        out = applied(Lesser, out, a)
    return out


def greater(*args: sp.Expr | float) -> sp.Expr:
    """The largest of ``args``, as nested :class:`Greater`.

    Parameters
    ----------
    *args : sp.Expr | float
        The expressions.

    Returns
    -------
    sp.Expr
        The expression.
    """
    out = as_expr(sp.sympify(args[0]))
    for a in args[1:]:
        out = applied(Greater, out, a)
    return out
