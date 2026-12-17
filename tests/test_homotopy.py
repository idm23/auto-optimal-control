"""The automatic homotopy: regularization, structure reading and exact solves.

Every solve here is given only the problem, its parameters and a box (or a
function) to draw initial costates (and ``t_f``) from.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from auto_optimal_control import examples
from auto_optimal_control.examples import GODDARD_PARAMS
from auto_optimal_control.homotopy import Homotopy, HomotopyFailure, HomotopySuccess, Regularized, exact, regularize
from auto_optimal_control.policy import analyze
from auto_optimal_control.pontryagin import OUTLINE_ABOVE_OPS
from auto_optimal_control.problem import OptimalControlProblem, PathConstraint
from auto_optimal_control.route import arc_values, path_problem, structures, tangents
from auto_optimal_control.route.constants import EPS, FIRST_EPS_FRACTION, OFF, RHO
from auto_optimal_control.route.family import ProblemFamily

if TYPE_CHECKING:
    from pathlib import Path


def bryson_denham_cost(ell: float) -> float:
    """The closed-form cost: a boundary arc for ``ell < 1/6``, a touch point above."""
    if ell < 1 / 6:
        return 4 / (9 * ell)
    a, b = -4 + 12 * ell, 4 - 16 * ell
    c0, c1, duration = 2 * a, 6 * b, 0.5
    return c0 ** 2 * duration + c0 * c1 * duration ** 2 + c1 ** 2 * duration ** 3 / 3


def _family(problem: OptimalControlProblem) -> ProblemFamily:
    """A problem's versions, with no kernels built."""
    return ProblemFamily(problem, problem, None, analyze(problem), None, OUTLINE_ABOVE_OPS)


def test_the_smoothing_starts_where_a_controls_own_cost_holds_it_past_its_bound() -> None:
    """The smoothing starts where a control's own cost still holds it past its bound."""
    # Minimum fuel: the throttle's cost is T_max delta / c, so a = T_max / c and
    # half = 1/2; minimum time and Goddard's rocket have no such term and start at 1.
    fuel = examples.planar_low_thrust_fuel()
    params = {"mu": 1.0, "T_max": 0.05, "c": 2.0, "m_0": 1.0, "r_0": 1.0, "r_f": 1.5, "t_f": 6.0}
    eps = _family(fuel).first_eps([params[str(p)] for p in fuel.params])
    assert eps == pytest.approx(FIRST_EPS_FRACTION * 0.05 / 2.0 / 2)
    # At zero costates the smoothed throttle, mid - a half^2 / eps, is below 0.
    assert 0.5 - (0.05 / 2.0) * 0.25 / eps < 0
    for problem, values in ((examples.double_integrator_min_time(), [1.0, 1.0, 0.0]),
                            (examples.goddard(), list(GODDARD_PARAMS))):
        assert _family(problem).first_eps(values) == 1.0


def test_regularize_adds_smoothing_and_penalties() -> None:
    """Regularizing adds a smoothing term and a penalty for each limit."""
    problem = examples.goddard(dynamic_pressure=True)
    reg, eps, rhos = regularize(problem)
    names = [str(p) for p in reg.params]
    assert names[:len(problem.params)] == [str(p) for p in problem.params]
    assert names[len(problem.params):] == [EPS, RHO + "q_max", OFF + "q_max"]
    u = problem.controls[0]
    # eps ((u - 1.75) / 1.75)^2 / 2 for 0 <= u <= u_max.
    umax = next(p for p in problem.params if str(p) == "u_max")
    extra = sp.simplify(reg.running_cost - problem.running_cost
                        - eps * ((u - umax / 2) / (umax / 2)) ** 2 / 2)
    assert extra == 0
    assert [c.penalty for c in reg.path_constraints] == list(rhos)
    # Each limit carries an offset: g - off <= 0.
    off = sp.Symbol(OFF + "q_max", real=True)
    assert sp.simplify(reg.path_constraints[0].expr - problem.path_constraints[0].expr + off) == 0


def test_regularize_without_bang_bang_controls() -> None:
    """Without bang-bang controls only the penalties are added."""
    reg, eps, rhos = regularize(examples.bryson_denham())
    assert eps is None
    assert [str(r) for r in rhos] == [RHO + "x_max"]
    assert reg.running_cost == examples.bryson_denham().running_cost


def test_exact_drops_penalties() -> None:
    """The exact problem has no penalties left."""
    problem = exact(examples.bryson_denham())
    assert all(c.penalty is None for c in problem.path_constraints)


@pytest.mark.slow
def test_free_final_time_needs_a_distribution(kernel_cache: "Path") -> None:
    """A free final time without a range to draw from is refused."""
    h = Homotopy(examples.speed_limited_min_time(), cache_dir=kernel_cache)
    with pytest.raises(ValueError, match="final_time"):
        h.solve([1.0, 3.0, 1.0], ([-3, -3], [0, 3]))


@pytest.mark.parametrize("ell, kind", [(0.2, "touch"), (0.1, "boundary")])
def test_bryson_denham_finds_its_structure(kernel_cache: "Path", ell: float, kind: str) -> None:
    """Bryson and Denham's structure is found for each limit."""
    h = Homotopy(examples.bryson_denham(), cache_dir=kernel_cache)
    r = h.solve([ell, 0.0], ([-10, -10], [10, 10]))
    assert isinstance(r, HomotopySuccess), r.message
    assert r.arcs == ((kind, "x_max"),)
    assert abs(r.objective - bryson_denham_cost(ell)) < 1e-9


@pytest.mark.slow
def test_velocity_limit_with_force_bound(kernel_cache: "Path") -> None:
    """The velocity-limited move with a bounded force is solved exactly."""
    v, umax = 1.2, 8.0
    h = Homotopy(examples.velocity_limited_move(bounded=True), cache_dir=kernel_cache)
    r = h.solve([v, 0.0, umax], ([-20, -20], [20, 20]))
    assert isinstance(r, HomotopySuccess) and r.arcs == (("boundary", "v_max"),)
    cost, _, _ = examples.velocity_limited_move_bounded_exact(v, umax)
    assert abs(r.objective - cost) < 1e-9


@pytest.mark.slow
@pytest.mark.parametrize("vmax, dist, umax", [(1.0, 3.0, 1.0), (2.0, 10.0, 0.5)])
def test_speed_limit_bang_bang_with_boundary_arc(kernel_cache: "Path", vmax: float, dist: float, umax: float) -> None:
    """The speed-limited run is found: a bound, the limit, the other bound."""
    h = Homotopy(examples.speed_limited_min_time(), cache_dir=kernel_cache)
    r = h.solve([vmax, dist, umax], ([-3, -3], [0, 3]), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.arcs == (("boundary", "v_max"),), r.message
    assert abs(r.solution.tf - (dist / vmax + vmax / umax)) < 1e-9


@pytest.mark.slow
def test_a_solve_starts_from_a_neighbours_answer(kernel_cache: "Path") -> None:
    """``solve(start=)``: the exact answer at nearby parameters is continued to these,
    its structure (here a boundary arc on the speed limit) held, without the costate
    draws; a start with another structure, or none, leaves the solve as it was."""
    h = Homotopy(examples.speed_limited_min_time(), cache_dir=kernel_cache)
    near = h.solve([1.0, 3.0, 1.0], ([-3, -3], [0, 3]), (1.0, 20.0))
    assert isinstance(near, HomotopySuccess)
    vmax, dist, umax = 1.1, 3.4, 0.9
    r = h.solve([vmax, dist, umax], ([-3, -3], [0, 3]), (1.0, 20.0), start=near)
    assert isinstance(r, HomotopySuccess) and r.message.startswith("exact from a neighbour"), r.message
    assert r.arcs == near.arcs
    assert isinstance(r, HomotopySuccess), r.message
    assert abs(r.solution.tf - (dist / vmax + vmax / umax)) < 1e-9
    # A list is tried in order, past the ones that are no exact answer.
    inexact = HomotopyFailure(last=Regularized(near.solution, near.shooting), message="not exact")
    listed = h.solve([vmax, dist, umax], ([-3, -3], [0, 3]), (1.0, 20.0), start=[None, inexact, near])
    assert isinstance(listed, HomotopySuccess) and listed.message.startswith("exact from a neighbour"), listed.message
    plain = h.solve([vmax, dist, umax], ([-3, -3], [0, 3]), (1.0, 20.0), start=None)
    assert isinstance(plain, HomotopySuccess) and not plain.message.startswith("exact from a neighbour")
    assert abs(plain.solution.tf - r.solution.tf) < 1e-9


@pytest.mark.slow
def test_singular_regulator(kernel_cache: "Path") -> None:
    """The regulator's singular arc is found, with its closed-form cost."""
    a = 1.0
    h = Homotopy(examples.singular_regulator(), cache_dir=kernel_cache)
    r = h.solve([4.0, a], ([-3], [3]))
    assert isinstance(r, HomotopySuccess) and r.arcs == (("singular", "u", "lower", "upper"),)
    assert abs(r.objective - 2 * a ** 3 / 3) < 1e-10


GODDARD_BOX = (([-6, -0.5, -0.1], [-1, 0, 0.1]), (0.15, 0.3))


@pytest.mark.slow
def test_goddard_finds_its_singular_arc(kernel_cache: "Path") -> None:
    """Goddard's rocket is found to climb on a singular arc."""
    h = Homotopy(examples.goddard(), cache_dir=kernel_cache)
    r = h.solve(examples.GODDARD_PARAMS, *GODDARD_BOX)
    assert isinstance(r, HomotopySuccess) and r.arcs == (("singular", "u", "upper", "lower"),)
    assert abs(-r.objective - 1.012836918) < 1e-9
    assert isinstance(r, HomotopySuccess), r.message
    assert abs(r.solution.tf - 0.1988562621) < 1e-9


@pytest.mark.slow
def test_goddard_with_dynamic_pressure_limit(kernel_cache: "Path") -> None:
    """Goddard's rocket is solved with a limit on the dynamic pressure."""
    h = Homotopy(examples.goddard(True), cache_dir=kernel_cache)
    r = h.solve(examples.GODDARD_Q_PARAMS, *GODDARD_BOX)
    assert isinstance(r, HomotopySuccess), r.message
    assert r.arcs == (("boundary", "q_max"), ("singular", "u", "upper", "lower", "joined"))
    assert abs(-r.objective - 1.012717683) < 1e-9
    assert isinstance(r, HomotopySuccess), r.message
    assert r.solution.max_violation < 1e-9


@pytest.mark.slow
def test_order_three_limit_is_reported_inexact(kernel_cache: "Path") -> None:
    """x''' = u with x <= l: order 3, so no exact structure; the penalty
    solution comes back, flagged."""
    t, x, v, a, u = sp.symbols("t x v a u", real=True)
    ell = sp.Symbol("l", positive=True)
    problem = OptimalControlProblem(
        name="triple_integrator_limit", time=t, states=[x, v, a], controls=[u], params=[ell],
        dynamics=[v, a, u], running_cost=u ** 2 / 2, initial_state=[0, 1, 0],
        final_state={x: 0, v: -1, a: 0}, final_time=1,
        path_constraints=[PathConstraint(x - ell, "x_max")])
    h = Homotopy(problem, cache_dir=kernel_cache)
    r = h.solve([0.1], ([-50, -50, -50], [50, 50, 50]), max_steps=40)
    assert isinstance(r, HomotopyFailure) and r.last is not None
    assert r.last.solution.success     # the last penalty solution
    assert "no exact structure" in r.message


@pytest.mark.parametrize("jerk, accel, vmax, dist, arcs", [
    (1.0, 1.0, 2.0, 10.0, ("a_max", "v_max", "a_min")),    # every limit reached
    pytest.param(1.0, 1.0, 2.0, 4.0, ("a_max", "a_min"), marks=pytest.mark.slow),   # no cruise
    pytest.param(1.0, 1.0, 0.5, 10.0, ("v_max",), marks=pytest.mark.slow),          # A never reached
    pytest.param(1.0, 1.0, 2.0, 1.0, (), marks=pytest.mark.slow),                   # bang-bang only
])
def test_jerk_limited_move_matches_the_s_curve(
    kernel_cache: "Path", jerk: float, accel: float, vmax: float, dist: float, arcs: Sequence[str],
) -> None:
    """The S-curve of motion control, found by tightening the limits."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache)
    r = h.solve([jerk, accel, vmax, dist], ([-3, -3, -3], [3, 3, 3]), (0.5, 30.0))
    assert isinstance(r, HomotopySuccess), r.message
    tf, _, _ = examples.jerk_limited_min_time(jerk, accel, vmax, dist)
    assert isinstance(r, HomotopySuccess), r.message
    assert r.solution.tf == pytest.approx(tf, abs=1e-9)
    assert tuple(name for _, name in r.arcs) == arcs
    assert all(kind == "boundary" for kind, _ in r.arcs)


def test_r95_s_tangent_follows_a_bang_bang_route(kernel_cache: "Path") -> None:
    """Where Lemma WS does not apply (a bang-bang problem's route lowers its smoothing
    weight eps), R95's tangent is ``-J^-1 dR/dp dq/ds`` from the exact parameter
    Jacobian (Lemmas PS and RP). From a smoothed answer with the S-curve's arcs, it agrees
    with a central difference of the path's solutions at +-d along log10 eps (d = 1e-2;
    below it the path's solves carry noise from J's conditioning at small eps, of the
    order of the difference's accuracy, so a smaller d is no sharper test)."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache)
    r = h.solve([1.0, 1.0, 2.0, 10.0], ([-3, -3, -3], [3, 3, 3]), (0.5, 30.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert h.family.bang_bang and not h.family.weight_scales
    at = h.at([1.0, 1.0, 2.0, 10.0])
    entries, _ = structures.mas_entries(at, *arc_values.arcs_of(r.shooting, r.solution.v))
    le, off = -3.0, np.zeros(h.family.nc)
    smoothed = path_problem.smoothed(at, entries, 10.0 ** le, off)
    s0 = smoothed.solve_newton(np.asarray(r.solution.v, dtype=float), tol=1e-12, max_iterations=30)
    assert s0.residual_norm < 1e-10
    v0 = np.asarray(s0.v, dtype=float)
    t = tangents.exact_tangent(at, smoothed, v0, 1.0, off)
    assert t is not None
    d = 1e-2
    sides = []
    for sign in (1.0, -1.0):
        s = path_problem.smoothed(at, entries, 10.0 ** (le + sign * d), off).solve_newton(
            v0 + sign * d * t, tol=1e-13, max_iterations=20)
        assert s.residual_norm < 1e-10
        sides.append(np.asarray(s.v, dtype=float))
    fd = (sides[0] - sides[1]) / (2 * d)
    assert np.linalg.norm(fd - t) < 1e-3 * np.linalg.norm(t), np.linalg.norm(fd - t) / np.linalg.norm(t)
