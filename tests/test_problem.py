"""Validation of OptimalControlProblem and its control sets."""

from collections.abc import Mapping, Sequence

import pytest
import sympy as sp

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector

t, x, v, u, w = sp.symbols("t x v u w", real=True)
k = sp.Symbol("k")


#: A field of :class:`OptimalControlProblem`, as the tests override it.
Override = (
    str | Sequence[int | tuple[sp.Symbol, int, int] | sp.Expr | Box | None] | Mapping[sp.Symbol, int] | sp.Symbol | None
)


def make(**overrides: Override) -> OptimalControlProblem:
    """A double integrator, with any field replaced."""
    kw = {"time": t, "states": [x, v], "controls": [u], "dynamics": [v, u], "running_cost": 1,
          "initial_state": [0, 0], "final_state": {x: 1, v: 0}}
    kw.update(overrides)
    return OptimalControlProblem(**kw)


def test_basic_attributes() -> None:
    """A problem's fields are what it was given."""
    p = make(params=[k], dynamics=[v, k * u], control_sets=[Box(u, -1, 1)])
    assert p.states == (x, v) and p.controls == (u,) and p.params == (k,)
    assert p.free_final_time
    assert p.initial_state == {x: 0, v: 0}
    assert p.terminal_constraints == (x - 1, v)
    assert "free final time" in repr(p)


def test_initial_state_forms() -> None:
    """The initial state may be a list, with gaps, or a dict, or be left free."""
    assert make(initial_state={v: 2}).initial_state == {v: 2}
    assert make(initial_state=[None, 3]).initial_state == {v: 3}
    assert make(initial_state=None).initial_state == {}
    with pytest.raises(ValueError, match="entries"):
        make(initial_state=[0])
    with pytest.raises(ValueError, match="not a state"):
        make(initial_state={u: 0})


@pytest.mark.parametrize("overrides,match", [
    ({"dynamics": [v]}, "1 dynamics for 2 states"),
    ({"dynamics": [v, u + w]}, "undeclared symbols"),
    ({"running_cost": w}, "undeclared symbols"),
    ({"terminal_cost": u}, "undeclared symbols"),
    ({"initial_state": [x, 0]}, "undeclared symbols"),
    ({"states": [x, x]}, "duplicates"),
    ({"controls": [x], "dynamics": [v, x]}, "both states and controls"),
    ({"control_sets": [Box(w, 0, 1)]}, "not a control"),
    ({"control_sets": [Box(u, 0, 1), Box(u, -1, 1)]}, "more than one control set"),
    ({"final_state": {x: 1, v: 0}, "terminal_constraints": [x + v, x - v]}, "more terminal constraints"),
    ({"states": []}, "at least one state"),
])
def test_invalid_problems(
    overrides: Mapping[str, Sequence[int | sp.Expr | Box] | Mapping[sp.Symbol, int] | sp.Symbol], match: str,
) -> None:
    """Inconsistent problems are refused with a reason."""
    with pytest.raises(ValueError, match=match):
        make(**overrides)


def test_type_errors() -> None:
    """Fields of the wrong type are refused."""
    with pytest.raises(TypeError):
        make(time="t")
    with pytest.raises(TypeError):
        make(states=[x, 2 * v])
    with pytest.raises(TypeError):
        make(control_sets=[(u, 0, 1)])
    with pytest.raises(ValueError, match="at least two"):
        UnitVector([u])


def test_box_defaults_are_infinite() -> None:
    """A box without bounds is unbounded."""
    b = Box(u)
    assert b.lower == -sp.oo and b.upper == sp.oo and b.controls == (u,)
