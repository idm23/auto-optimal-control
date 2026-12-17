"""The tape: values, derivatives and outlined steps, against SymPy."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from hybrid_variational_compiler import Graph as Tape
from hybrid_variational_compiler import Outlined, Unsupported

if TYPE_CHECKING:
    pass

# -- tapes ------------------------------------------------------------------------

x, y = sp.symbols("x y", real=True)


# -- tapes ------------------------------------------------------------------------

x, y = sp.symbols("x y", real=True)


EXPRESSIONS = [
    x * y + sp.sin(x) ** 2 * sp.cos(y) - 3,
    sp.exp(x * y) / (1 + x ** 2),
    sp.log(1 + x ** 2) * sp.tan(y / 4) - x ** -3,
    (1 + x ** 2) ** sp.Rational(3, 2) * y,
    -(x + y) * (x - y) + (y - x) ** 3,
]


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_tape_values_and_derivatives_match_sympy(expr: sp.Expr) -> None:
    """A tape's values and derivatives match SymPy's."""
    tape = Tape()
    step = tape.from_sympy(expr)
    point = {"x": 0.7, "y": -1.3}
    subs = {x: 0.7, y: -1.3}
    assert tape.evaluate([step], point)[0] == pytest.approx(float(expr.subs(subs)), rel=1e-13)
    forward = [tape.diff(step, n) for n in "xy"]
    reverse = tape.gradient(step, ["x", "y"])
    along = tape.directional(step, {"x": tape.const(2.0), "y": tape.const(-0.5)})
    exact = [float(sp.diff(expr, s).subs(subs)) for s in (x, y)]
    assert tape.evaluate(forward, point) == pytest.approx(exact, rel=1e-12)
    assert tape.evaluate(reverse, point) == pytest.approx(exact, rel=1e-12)
    assert tape.evaluate([along], point)[0] == pytest.approx(2 * exact[0] - 0.5 * exact[1], rel=1e-12)
    second = tape.diff(tape.diff(step, "x"), "y")
    assert tape.evaluate([second], point)[0] == pytest.approx(
        float(sp.diff(expr, x, y).subs(subs)), rel=1e-11)


def test_tape_merges_what_a_tree_writes_out() -> None:
    """A tape holds once what an expression tree repeats."""
    # Doubling a sum again and again: 2^40 terms written out, 40 steps recorded.
    tape, e = Tape(), x + y
    for _ in range(40):
        e = sp.Mul(e, x + 1, evaluate=False) + sp.Mul(e, y + 1, evaluate=False)
    step = tape.from_sympy(e)
    assert len(tape.reachable([step])) < 200
    assert np.isfinite(tape.evaluate([tape.diff(step, "x")], {"x": 0.01, "y": 0.02})[0])


def test_tape_refuses_what_it_cannot_differentiate() -> None:
    """A function the tape cannot differentiate is refused."""
    with pytest.raises(Unsupported):
        Tape().from_sympy(sp.floor(x))


def test_outlined_differentiates_through_sympy() -> None:
    """SymPy differentiates an outlined function."""
    tape = Tape()
    expr = sp.sin(x) * y ** 2
    o = tape.outlined(tape.from_sympy(expr))
    assert isinstance(o, Outlined)
    assert sp.diff(o, x).has(Outlined) and sp.diff(sp.diff(o, x), x, y).has(Outlined)
    assert sp.diff(o, sp.Symbol("unrelated")) == 0
    # d^3 / dx^2 dy, carried by the tape behind ordinary sp.diff calls.
    d = sp.diff(o, x, x, y)
    node = next(iter(d.atoms(Outlined)))
    index = node.args[0]
    assert isinstance(index, sp.Integer)
    value = float(d / node) * tape.evaluate([int(index)], {"x": 0.3, "y": 2.0})[0]
    assert value == pytest.approx(float(sp.diff(expr, x, x, y).subs({x: 0.3, y: 2.0})))


def test_outlined_second_derivative_after_a_substitution() -> None:
    """An outlined function's second derivative is right after a substitution."""
    # Code generation substitutes C names first and differentiates after.
    tape = Tape()
    expr = sp.sin(x) * y ** 2
    a, b = sp.Symbol("z[0]"), sp.Symbol("z[1]")
    o = tape.outlined(tape.from_sympy(expr)).xreplace({x: a, y: b})
    d = sp.diff(o, a, b)
    assert d != 0 and d.free_symbols == {a, b}
    index = d.args[0]
    assert isinstance(index, sp.Integer)
    assert tape.evaluate([int(index)], {"x": 0.3, "y": 2.0})[0] == pytest.approx(
        float(sp.diff(expr, x, y).subs({x: 0.3, y: 2.0})))
