"""The barrier route (rule R104, Lemma IP): interior penalties, tightened limits, and the
structure read where the margins are small."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import pytest
import sympy as sp

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess, barrier, exact, regularize
from auto_optimal_control.pontryagin import BARRIER_POWER, derive
from auto_optimal_control.problem import OptimalControlProblem, PathConstraint
from auto_optimal_control.route.constants import BAR

if TYPE_CHECKING:
    from pathlib import Path


def bryson_denham_cost(ell: float) -> float:
    """The closed-form cost on the boundary arc, ``ell < 1/6``."""
    return 4 / (9 * ell)                   # ell < 1/6: an order-2 boundary arc


def test_the_barrier_problem_takes_the_penalty_weights_places() -> None:
    """The barrier problem's weights take the places of the penalty's."""
    problem = examples.jerk_limited_move()
    reg, _, rhos = regularize(problem)
    bar, _eps, deltas = barrier(problem)
    assert [str(d) for d in deltas] == [BAR + c.name for c in problem.path_constraints]
    swap = dict(zip(rhos, deltas, strict=True))
    assert list(bar.params) == [swap.get(q, q) for q in reg.params]
    assert bar.running_cost == reg.running_cost
    for c, b, d in zip(reg.path_constraints, bar.path_constraints, deltas, strict=True):
        assert b.expr == c.expr and b.penalty is None and b.barrier == d


def test_a_barrier_enters_h_and_the_costates_after_the_control_law() -> None:
    """``derive`` adds ``w (-g)^-n`` to ``H`` and ``-d/dx`` of it to the costate rates,
    leaves the control law alone, and derives no boundary arcs."""
    problem = examples.bryson_denham()
    plain = derive(exact(problem))
    w = sp.Symbol("w", positive=True)
    c, = problem.path_constraints
    barred = derive(OptimalControlProblem(
        name="bd_barrier", time=problem.time, states=problem.states,
        controls=problem.controls, params=[*problem.params, w], dynamics=problem.dynamics,
        running_cost=problem.running_cost, initial_state=dict(problem.initial_state),
        terminal_constraints=problem.terminal_constraints, final_time=problem.final_time,
        path_constraints=[PathConstraint(c.expr, c.name, barrier=w)]))
    b = w * (-c.expr) ** (-BARRIER_POWER)
    assert barred.control_law == plain.control_law
    assert sp.simplify(barred.hamiltonian_full - plain.hamiltonian_full - b) == 0
    for s, e0, e1 in zip(problem.states, plain.costate_dynamics, barred.costate_dynamics, strict=True):
        assert sp.simplify(e1 - e0 + sp.diff(b, s)) == 0
    assert all(sc.boundary is None for sc in barred.path_constraints)


@pytest.mark.parametrize("ell, kind", [(0.1, "boundary"), (0.2, "touch")])
def test_the_barrier_route_finds_bryson_denhams_structure(kernel_cache: "Path", ell: float, kind: str) -> None:
    """The barrier route finds the boundary arc of Bryson and Denham's problem."""
    h = Homotopy(examples.bryson_denham(), cache_dir=kernel_cache)
    h.settings.barrier_route = True
    r = h.solve([ell, 0.0], ([-10, -10], [10, 10]))
    assert isinstance(r, HomotopySuccess) and r.message.endswith("(barrier)"), r.message
    assert r.arcs == ((kind, "x_max"),)
    if kind == "boundary":
        assert abs(r.objective - bryson_denham_cost(ell)) < 1e-9


@pytest.mark.parametrize("j, accel, vmax, dist, arcs", [
    (1.0, 1.0, 2.0, 10.0, ("a_max", "v_max", "a_min")),    # every limit reached
    pytest.param(1.0, 1.0, 0.5, 10.0, ("v_max",), marks=[pytest.mark.slow, pytest.mark.xfail(
        reason="work in progress: the barrier route does not finish here and the active-set "
               "fallback solves it (Observation O23)", strict=False)]),   # A never reached
])
def test_the_barrier_route_finds_the_s_curve(
    kernel_cache: "Path", j: float, accel: float, vmax: float, dist: float, arcs: Sequence[str],
) -> None:
    """The S-curve, whose acceleration arcs the penalty route cannot read at eps = 1."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache)
    h.settings.barrier_route = True
    r = h.solve([j, accel, vmax, dist], ([-3, -3, -3], [3, 3, 3]), (0.5, 30.0))
    assert isinstance(r, HomotopySuccess) and r.message.endswith("(barrier)"), r.message
    tf, _, _ = examples.jerk_limited_min_time(j, accel, vmax, dist)
    assert isinstance(r, HomotopySuccess), r.message
    assert r.solution.tf == pytest.approx(tf, abs=1e-9)
    assert tuple(name for _, name in r.arcs) == arcs
