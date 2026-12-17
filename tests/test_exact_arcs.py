"""Exact boundary arcs and touch points: MultiArcShooting against closed forms.

- Bryson-Denham (order 2), ``l = 0.1``: the limit ``x = l`` is ridden on
  ``[3l, 1 - 3l]``, ``lam0 = (2/(9 l^2), 2/(3 l))``, cost ``4/(9 l)``.
- Bryson-Denham, ``l = 0.2``: a touch at ``t = 1/2``, ``lam0 = (4.8, 3.2)``,
  jump ``nu = 9.6``, cost 2.24.
- Velocity-limited move (order 1), ``V = 1.2``: the limit ``v = V`` is ridden
  on ``[1/4, 3/4]``, cost ``4 V^2 / (3 t1) = 7.68``.
- The same move with the force clipped to ``|u| <= 8``: full force first,
  then a ramp onto the limit (``velocity_limited_move_bounded_exact``).
- Minimum time over ``D = 3`` with ``|u| <= 1`` and ``v <= 1``: bang-bang,
  full power to ``t = 1``, coast to ``t = 3``, brake to ``t_f = 4``.

The smooth ones start from an exterior-penalty solution via
``MultiArcShooting.from_penalty``. The bang-bang one starts from its smoothed
variant (``1 + eps u^2/2``), solved with exact arcs and ``eps`` lowered.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import Columns, arc_values
from auto_optimal_control.arcs.segments import Front, propagate_segment
from auto_optimal_control.examples import velocity_limited_move_bounded_exact
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.pontryagin import BoundaryArc, derive
from auto_optimal_control.problem import OptimalControlProblem, PathConstraint, UnitVector
from auto_optimal_control.shooting import (
    MultiArcShooting,
    ShootingError,
    SingleShooting,
    SolveOptions,
    continuation,
    parameter_continuation,
)

if TYPE_CHECKING:
    from _pytest.fixtures import TopRequest

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.numeric import NumericSystem
    from auto_optimal_control.pontryagin import PontryaginSystem
    from auto_optimal_control.shooting import ShootingSolution


def penalty_solution(
    k: "Kernels", first: float, rho_max: float, guess: tuple[float, float, int, int] = (0, 2.0, 0, 0),
) -> "tuple[float, ShootingSolution]":
    """The last weight and solution of a continuation in the penalty."""
    v0 = SingleShooting(k, [first, 1.0]).solve(list(guess)).v
    path = parameter_continuation(k, [first, 1.0], "rho", np.logspace(0, np.log10(rho_max), 13),
                                  v0, solve_options=SolveOptions(tol=1e-9))
    return path[-1]


def exact(
    k: "Kernels",
    first: float,
    arcs: Sequence[tuple[str, str]],
    rho_max: float,
    guess: tuple[float, float, int, int] = (0, 2.0, 0, 0),
) -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """The exact-arc shooting seeded from a penalty solution, its guess and its solution."""
    rho, pen = penalty_solution(k, first, rho_max, guess)
    shoot, v = MultiArcShooting.from_penalty(k, [first, 0.0], arcs, pen, [first, rho])
    return shoot, v, shoot.solve(v)


def fd_jacobian(
    f: Callable[[NDArray[np.float64]], NDArray[np.float64]], v: NDArray[np.float64], h: float = 1e-7,
) -> NDArray[np.float64]:
    """The Jacobian of ``f`` by central differences."""
    return np.array([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))]).T


@pytest.fixture(scope="module")
def bd(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> "Kernels":
    """Kernels of Bryson and Denham's problem."""
    return compiled["bryson_denham"][2]


@pytest.fixture(scope="module")
def vel(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> "Kernels":
    """Kernels of the velocity-limited move."""
    return compiled["velocity_limited_move"][2]


@pytest.fixture(scope="module")
def bd_boundary(bd: "Kernels") -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """Bryson and Denham's boundary arc, at ``l = 0.1``."""
    return exact(bd, 0.1, [("boundary", "x_max")], 1e4)


@pytest.fixture(scope="module")
def bd_touch(bd: "Kernels") -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """Bryson and Denham's touch point, at ``l = 0.2``."""
    return exact(bd, 0.2, [("touch", "x_max")], 1e4)


@pytest.fixture(scope="module")
def vel_boundary(vel: "Kernels") -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """The velocity-limited move on its limit."""
    return exact(vel, 1.2, [("boundary", "v_max")], 1e2, guess=(12.0, 6.0, 0, 0))


@pytest.fixture(scope="module")
def vel_bounded(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """The same move with a bounded force."""
    k = compiled["velocity_limited_move_bounded"][2]
    v0 = SingleShooting(k, [1.2, 1.0, 8.0]).solve([12.0, 6.0, 0, 0]).v
    rho, pen = parameter_continuation(k, [1.2, 1.0, 8.0], "rho", np.logspace(0, 2, 9), v0)[-1]
    shoot, v = MultiArcShooting.from_penalty(k, [1.2, 0.0, 8.0], [("boundary", "v_max")], pen,
                                             [1.2, rho, 8.0])
    return shoot, v, shoot.solve(v)


TRAIN = [1.0, 3.0, 1.0]          # V, D, u_max: t_f = D/V + V/u_max = 4


@pytest.fixture(scope="module")
def train_smoothed(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> "list[tuple[float, ShootingSolution]]":
    """The smoothed run with exact arcs, from eps = 1 down to 1e-4."""
    k = compiled["speed_limited_min_time_smoothed"][2]
    single = SingleShooting(k, [*TRAIN, 1.0, 1.0])
    v0 = single.solve(single.pack([-0.85, -1.5], tf=3.8)).v
    rho, pen = parameter_continuation(k, [*TRAIN, 1.0, 1.0], "rho", np.logspace(0, 1.5, 7), v0,
                                      solve_options=SolveOptions(tol=1e-9))[-1]
    arcs = [("boundary", "v_max")]
    shoot, v = MultiArcShooting.from_penalty(k, [*TRAIN, 1.0, 0.0], arcs, pen, [*TRAIN, 1.0, rho])
    v = shoot.solve(v).v

    def solve_at(eps: float, guess: NDArray[np.float64]) -> "ShootingSolution":
        return MultiArcShooting(k, [*TRAIN, eps, 0.0], arcs).solve(guess)

    return continuation(solve_at, 1.0, np.logspace(0, -4, 17), v)


@pytest.fixture(scope="module")
def train(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
    train_smoothed: "Sequence[tuple[float, ShootingSolution]]",
) -> "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]":
    """The speed-limited run in minimum time, from its smoothed solution."""
    shoot = MultiArcShooting(compiled["speed_limited_min_time"][2], TRAIN, [("boundary", "v_max")])
    v = train_smoothed[-1][1].v
    return shoot, v, shoot.solve(v)


# --- derivation and kernels --------------------------------------------------------------------

def test_boundary_arc_derivation(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """The held control and the multiplier of a boundary arc are derived."""
    arc = compiled["bryson_denham"][0].path_constraints[0].boundary
    assert isinstance(arc, BoundaryArc)
    u = compiled["bryson_denham"][0].controls[0]
    lam_x, lam_v = compiled["bryson_denham"][0].costates
    assert arc.control == {u: 0}
    assert arc.multiplier == -lam_v
    assert arc.dynamics[2:] == (0, -lam_x)
    sc = compiled["velocity_limited_move"][0].path_constraints[0]
    assert sc.order == 1 and len(sc.tangency) == 1


def test_bounded_controls_get_exact_arcs(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """A constraint on a bounded control's state gets an exact arc."""
    arc = compiled["velocity_limited_move_bounded"][0].path_constraints[0].boundary
    assert isinstance(arc, BoundaryArc)
    u = compiled["velocity_limited_move_bounded"][0].controls[0]
    umax = compiled["velocity_limited_move_bounded"][0].params[2]
    assert arc.control == {u: 0} and arc.bounds == {u: (-umax, umax)}
    pmp = compiled["speed_limited_min_time"][0]
    assert len(pmp.switching_functions) == 1         # bang-bang, and still an exact arc
    speed_arc = pmp.path_constraints[0].boundary
    assert isinstance(speed_arc, BoundaryArc) and speed_arc.control == {u: 0}


def test_saturation_guards(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """A clipped control gets one guard per bound, zero where it saturates."""
    k = compiled["velocity_limited_move_bounded"][2]
    assert k.N_KINKS == 2 and compiled["velocity_limited_move"][2].N_KINKS == 0
    z, p = np.array([0.0, 0.0, -3.0, -8.0]), [1.2, 0.0, 8.0]     # u_free = -lam_v = 8
    np.testing.assert_allclose(sorted(np.abs(k.kinks(0.0, z, p))), [0.0, 16.0], atol=1e-14)
    lo, hi = k.control_bounds(0.0, z, p)
    assert lo[0] == -8.0 and hi[0] == 8.0
    lo, hi = compiled["velocity_limited_move"][2].control_bounds(0.0, z, [1.2, 0.0])
    assert lo[0] == -np.inf and hi[0] == np.inf


def test_unsupported_constraints_say_why() -> None:
    """A constraint without an exact arc carries the reason."""
    t, p, v, a, j, s = sp.symbols("t p v a j s", real=True)
    # A position limit with jerk control has order 3: supported (touched, not ridden).
    prob = OptimalControlProblem(
        name="jerk", time=t, states=[p, v, a], controls=[j], dynamics=[v, a, j],
        running_cost=j ** 2 / 2, initial_state=[0, 0, 0], final_state={p: 1, v: 0, a: 0},
        final_time=5, path_constraints=[PathConstraint(p - 3, "p_max")])
    sc = derive(prob).path_constraints[0]
    assert sc.order == 3 and sc.boundary is not None
    # With snap control it has order 4: not supported, and it says so.
    prob = OptimalControlProblem(
        name="snap", time=t, states=[p, v, a, j], controls=[s], dynamics=[v, a, j, s],
        running_cost=s ** 2 / 2, initial_state=[0, 0, 0, 0],
        final_state={p: 1, v: 0, a: 0, j: 0}, final_time=5,
        path_constraints=[PathConstraint(p - 3, "p_max")])
    with pytest.warns(UserWarning, match="order 4"):
        sc = derive(prob).path_constraints[0]
    assert sc.boundary is None and "order 4" in sc.unsupported
    ux, uy = sp.symbols("u_x u_y", real=True)
    x, y = sp.symbols("x y", real=True)
    prob = OptimalControlProblem(
        name="steer", time=t, states=[x, y], controls=[ux, uy], dynamics=[ux, uy],
        running_cost=1, initial_state=[0, 0], final_state={x: 1, y: 1},
        control_sets=[UnitVector([ux, uy])], path_constraints=[PathConstraint(y - 0.5, "y_max")])
    assert "unit-vector" in derive(prob).path_constraints[0].unsupported
    prob = OptimalControlProblem(
        name="rising", time=t, states=[p, v], controls=[a], dynamics=[v, a],
        running_cost=a ** 2 / 2, initial_state=[0, 0], final_state={p: 1, v: 0}, final_time=1,
        path_constraints=[PathConstraint(v - 1 - t / 4, "v_max")])
    assert "time-invariant" in derive(prob).path_constraints[0].unsupported


@pytest.mark.parametrize("name, point", [
    ("bryson_denham", ([0.13, -0.4, 3.0, 1.5], [0.1, 0.0])),
    ("velocity_limited_move", ([0.4, 1.1, -5.0, 2.0], [1.2, 0.0])),
])
def test_exact_arc_kernels_match_finite_differences(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
    name: str,
    point: tuple[Sequence[float], Sequence[float]],
) -> None:
    """The derivatives on exact arcs match finite differences."""
    k = compiled[name][2]
    z, p = np.array(point[0]), point[1]
    t, n = 0.37, k.N_STATES
    np.testing.assert_allclose(k.boundary_jacobian(0, t, z, p),
                               fd_jacobian(lambda w: k.boundary_rhs(0, t, w, p), z), atol=1e-7)
    for b in (None, 0):
        h_t, h_z = k.hamiltonian_gradient(t, z, p, boundary=b)
        ham = ((lambda s, w: k.hamiltonian(s, w, p)) if b is None
               else (lambda s, w: k.boundary_hamiltonian(0, s, w, p)))
        np.testing.assert_allclose(h_z, fd_jacobian(lambda w, ham=ham: np.atleast_1d(ham(t, w)), z)[0],
                                   atol=1e-6)
        assert h_t == pytest.approx((ham(t + 1e-7, z) - ham(t - 1e-7, z)) / 2e-7, abs=1e-6)
    _n_t, n_x, n_xx, _ = k.tangency_gradient(0, t, z, p)
    def n_vec(w: NDArray[np.float64]) -> NDArray[np.float64]:
        return k.tangency(0, t, np.r_[w, z[n:]], p)
    np.testing.assert_allclose(n_x, fd_jacobian(n_vec, z[:n]), atol=1e-7)
    for i in range(len(n_x)):
        np.testing.assert_allclose(
            n_xx[i], fd_jacobian(lambda w, i=i: k.tangency_gradient(0, t, np.r_[w, z[n:]], p)[1][i],
                                 z[:n]), atol=1e-6)


def test_boundary_arc_holds_the_limit(bd: "Kernels") -> None:
    """Along the boundary dynamics from N = 0, g stays at zero."""
    z = np.array([0.1, 0.0, -22.2, -8.9])
    r = expect_success(bd.propagate_boundary(0, 0.3, z, 0.7, [0.1, 0.0]))
    np.testing.assert_allclose(bd.tangency(0, 0.7, r.z, [0.1, 0.0]), 0.0, atol=1e-12)


# --- closed forms --------------------------------------------------------------------------------

def test_bryson_denham_boundary_arc_is_exact(
    bd_boundary: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """The boundary arc has its closed-form cost and junctions."""
    shoot, _, sol = bd_boundary
    ell = 0.1
    assert sol.success
    np.testing.assert_allclose(sol.lam0, [2 / (9 * ell ** 2), 2 / (3 * ell)], rtol=1e-8)
    (t_in, t_out, pi), = map(arc_values, shoot.unpack_arcs(sol.v))
    assert t_in == pytest.approx(3 * ell, abs=1e-6)
    assert t_out == pytest.approx(1 - 3 * ell, abs=1e-6)
    np.testing.assert_allclose(pi, [4 / (9 * ell ** 2), 8 / (9 * ell)], rtol=1e-6)
    assert shoot.cost(sol.v) == pytest.approx(4 / (9 * ell), rel=1e-10)
    d = shoot.diagnostics(sol.v)
    assert d.free_arc_violation[0] < 1e-12
    mu_lo, _mu_hi = d.boundary_mu[0]
    assert mu_lo > -1e-6                     # mu >= 0 along the arc
    np.testing.assert_allclose(d.boundary_u[0], 0.0, atol=1e-12)


def test_bryson_denham_touch_point_is_exact(
    bd_touch: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """The touch point has its closed-form cost and time."""
    shoot, _, sol = bd_touch
    assert sol.success
    np.testing.assert_allclose(sol.lam0, [4.8, 3.2], rtol=1e-10)
    (tc, nu), = map(arc_values, shoot.unpack_arcs(sol.v))
    assert tc == pytest.approx(0.5, abs=1e-10)
    assert nu == pytest.approx(9.6, rel=1e-10)
    assert shoot.cost(sol.v) == pytest.approx(2.24, rel=1e-12)
    d = shoot.diagnostics(sol.v)
    assert d.touch_nu[0] > 0 and d.free_arc_violation[0] < 1e-12


def test_order_one_boundary_arc_is_exact(
    vel_boundary: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """The velocity limit's arc has its closed form."""
    shoot, _, sol = vel_boundary
    v = 1.2
    t1 = 3 * (v - 1) / (2 * v)
    assert sol.success
    (t_in, t_out, _), = map(arc_values, shoot.unpack_arcs(sol.v))
    # dg/dt = 0 at the entry and mu = 0 at the exit have simple roots, so the
    # junction times are exact (H continuity alone gave them to about 1e-8).
    assert t_in == pytest.approx(t1, abs=1e-12) and t_out == pytest.approx(1 - t1, abs=1e-12)
    assert shoot.cost(sol.v) == pytest.approx(4 * v ** 2 / (3 * t1), rel=1e-10)
    tr = shoot.trajectory(sol.v)
    on = tr.arc == 0
    np.testing.assert_allclose(tr.z[on, 1], v, atol=1e-10)
    assert tr.g[~on].max() < 1e-10


def test_bounded_order_one_arc_is_exact(
    vel_bounded: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """Full force for s, a ramp to u = 0 at t1, the limit, then the mirror image."""
    shoot, _, sol = vel_bounded
    cost, t1, s = velocity_limited_move_bounded_exact(1.2, 8.0)
    assert sol.success
    (t_in, t_out, _), = map(arc_values, shoot.unpack_arcs(sol.v))
    assert t_in == pytest.approx(t1, abs=1e-8) and t_out == pytest.approx(1 - t1, abs=1e-8)
    assert shoot.cost(sol.v) == pytest.approx(cost, rel=1e-11)
    tr = shoot.trajectory(sol.v, n_points=2001)
    early = tr.t < s - 1e-3
    np.testing.assert_allclose(tr.u[early, 0], 8.0, atol=1e-12)    # saturated
    assert np.abs(tr.u[:, 0]).max() <= 8.0 + 1e-12
    d = shoot.diagnostics(sol.v)
    assert d.boundary_bound_violation == [0.0] and sol.max_violation < 1e-10


def test_bang_bang_boundary_arc_is_exact(
    train: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
    train_smoothed: "Sequence[tuple[float, ShootingSolution]]",
) -> None:
    """The run between bounds and speed limit has its closed-form time."""
    shoot, _, sol = train
    assert sol.success and sol.nfev < 30
    assert sol.tf == pytest.approx(4.0, abs=1e-12)
    (t_in, t_out, pi), = map(arc_values, shoot.unpack_arcs(sol.v))
    assert t_in == pytest.approx(1.0, abs=1e-12) and t_out == pytest.approx(3.0, abs=1e-12)
    assert np.atleast_1d(pi)[0] == pytest.approx(2.0, abs=1e-10)
    assert shoot.cost(sol.v) == pytest.approx(4.0, abs=1e-12)        # min time: J = t_f
    tr = shoot.trajectory(sol.v, n_points=801)
    u, t = tr.u[:, 0], tr.t
    np.testing.assert_array_equal(u[t < 1 - 1e-9], 1.0)
    np.testing.assert_array_equal(u[(t > 1 + 1e-9) & (t < 3 - 1e-9)], 0.0)
    np.testing.assert_array_equal(u[t > 3 + 1e-9], -1.0)
    d = shoot.diagnostics(sol.v)
    assert d.boundary_mu[0][0] > -1e-12                            # mu = -lam_v >= 0
    # The smoothed runs approach it: t_f = 4 + O(eps).
    eps, smooth = train_smoothed[-1]
    assert eps == pytest.approx(1e-4) and smooth.tf - 4.0 == pytest.approx(0, abs=1e-8)


def test_bang_bang_solve_finishes_from_nearby_starts(
    train: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """MINPACK can stop short of the root on the |S| kink at a junction;
    Newton polishing finishes it from every start."""
    shoot, _, sol = train
    rng = np.random.default_rng(0)
    for _ in range(40):
        s = shoot.solve(sol.v + rng.normal(0, 1e-4, sol.v.size))
        assert s.success and s.tf == pytest.approx(4.0, abs=1e-11)


def test_bang_bang_jacobian_matches_finite_differences(
    train: "tuple[MultiArcShooting, NDArray[np.float64], ShootingSolution]",
) -> None:
    """Away from the solution (where switches sit on the junctions), with a
    switch inside each free arc."""
    shoot, v, _ = train
    for dw in ([0.05, -0.1, 0.03, 0.02, -0.03, 0.1, -0.1, 0.2],
               [0.0, 0.3, 0.0, 0.1, 0.1, 0, 0.1, -0.3]):
        w = v + np.array(dw)
        _, jac = shoot.residual_jacobian(w)
        fd = fd_jacobian(shoot.residual, w)
        np.testing.assert_allclose(jac, fd, atol=1e-6 * np.abs(fd).max())


@pytest.mark.parametrize("case", ["bd_boundary", "bd_touch", "vel_boundary", "vel_bounded"])
def test_jacobian_matches_finite_differences(request: "TopRequest", case: str) -> None:
    """The shooting Jacobian matches finite differences."""
    shoot, v, sol = request.getfixturevalue(case)
    for w in (v, sol.v):                     # at the penalty guess and at the solution
        res, jac = shoot.residual_jacobian(w)
        np.testing.assert_allclose(res, shoot.residual(w), atol=1e-11)   # STM vs plain steps
        # Restarts at the saturation kinks move with w, which adds noise near
        # the integration tolerance to R: a wider step keeps it out of the
        # difference quotient.
        fd = fd_jacobian(shoot.residual, w, h=1e-5 if case == "vel_bounded" else 1e-7)
        np.testing.assert_allclose(jac, fd, atol=1e-5 * max(1.0, np.abs(fd).max()))


# --- wrong structures and validation ----------------------------------------------------------

def test_wrong_structure_shows_as_a_free_arc_violation(bd: "Kernels") -> None:
    """At l = 0.1 a touch-point extremal exists, but it crosses the limit
    before t = 1/2 (x peaks at about 0.113)."""
    shoot = MultiArcShooting(bd, [0.1, 0.0], [("touch", "x_max")])
    sol = shoot.solve(shoot.pack_arcs([4.0, 3.0, 0.0, 0.0], [(0.5, 5.0)]))
    assert sol.success
    assert sol.max_violation == pytest.approx(0.0134, abs=1e-3)


def test_validation(bd: "Kernels", compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """Impossible arc structures are refused with a reason."""
    with pytest.raises(ValueError, match="touch points"):
        MultiArcShooting(compiled["velocity_limited_move"][2], [1.2, 0.0], [("touch", 0)])
    with pytest.raises(ValueError, match="arc kind"):
        MultiArcShooting(bd, [0.1, 0.0], [("ride", 0)])
    shoot = MultiArcShooting(bd, [0.1, 0.0], [("boundary", "x_max")])
    backward = shoot.pack_arcs([20, 6, 0, 0], [(0.7, 0.3, [0, 0])])
    # Rule R10: an arc whose exit comes before its entry is integrated backward, so the
    # residual is defined there; such unknowns are never an answer.
    assert not shoot.in_order(backward)
    shoot.residual(backward)
    shoot.backward_segments = False
    with pytest.raises(ShootingError, match="out of order"):
        shoot.residual(backward)
    with pytest.raises(ValueError, match="pi must have 2"):
        shoot.pack_arcs([20, 6, 0, 0], [(0.3, 0.7, [0])])


def test_a_segment_of_zero_width_is_the_identity_with_its_end_derivatives(bd: "Kernels") -> None:
    """Two events seeded at one instant leave a free segment of zero width. Its flow is
    the identity and its sensitivities to the end times are -F and +F there: the limit
    of the positive widths, so the residual is continuous through the coincidence."""
    shoot = MultiArcShooting(bd, [0.1, 0.0], [("touch", "x_max")])
    v = shoot.pack_arcs([4.0, 3.0, 0.0, 0.0], [(0.5, 5.0)])
    n = len(v)
    z = np.array([0.05, 0.2, 1.0, -0.5])
    d = np.zeros((4, n))
    dta, dtb = np.eye(n)[0], np.eye(n)[1]
    start, columns = Front(0.3, dta, z, d), Columns(n)
    r, at0 = propagate_segment(shoot, None, None, start, 0.3, dtb, columns)
    np.testing.assert_array_equal(r.z, z)
    np.testing.assert_array_equal(r.stm, np.eye(4))
    delta = 1e-7
    r1, at1 = propagate_segment(shoot, None, None, start, 0.3 + delta, dtb, columns)
    np.testing.assert_allclose((r1.z - z) / delta, r.dz_dt1, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(at1.d, at0.d, atol=1e-5)


@pytest.mark.parametrize("name, params, v", [
    # A bang-bang switch inside the arc (its saltation carries dS/dp), a start that is
    # the parameters (dx0/dp) and a free final time.
    ("min_time", [1.3, 1.0, -0.2], [0.8, 1.1, 0.1, -0.1, 2.4]),
    # A fixed final time that is a parameter (dtf/dp) and a terminal cost in one.
    ("soft_terminal", [1.7, 2.0, 0.6], [0.3]),
    # The parameters in the dynamics and in the target.
    ("zermelo", [1.1, 0.4, 2.0, 1.0], [-0.6, -0.5, 0.3, 0.2, 2.1]),
])
def test_the_parameter_jacobian_is_exact(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
    name: str,
    params: Sequence[float],
    v: ArrayLike,
) -> None:
    """``SingleShooting.parameter_jacobian``: ``dR/dp`` from the generated sensitivities,
    the boundary kernel's ``dR/dp`` and the symbolic start and final time agrees with a
    central difference of the residual over shootings built at moved parameters."""
    k = compiled[name][2]
    shoot = SingleShooting(k, params)
    v = np.asarray(v, dtype=float)
    res, jac, r_p = shoot.parameter_jacobian(v)
    np.testing.assert_allclose(res, shoot.residual(v), atol=1e-12)
    np.testing.assert_allclose(jac, shoot.residual_jacobian(v)[1], atol=1e-9)
    for j in range(len(params)):
        h = 1e-6 * max(1.0, abs(params[j]))
        up, down = list(params), list(params)
        up[j] += h
        down[j] -= h
        fd = (SingleShooting(k, up).residual(v) - SingleShooting(k, down).residual(v)) / (2 * h)
        np.testing.assert_allclose(r_p[:, j], fd, atol=1e-6 * max(1.0, np.abs(fd).max()))


@pytest.mark.parametrize("name, point", [
    ("bryson_denham", ([0.13, -0.4, 3.0, 1.5], [0.1, 0.0])),
    ("velocity_limited_move", ([0.4, 1.1, -5.0, 2.0], [1.2, 0.0])),
])
def test_a_riding_arc_has_exact_parameter_sensitivities(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
    name: str,
    point: tuple[Sequence[float], Sequence[float]],
) -> None:
    """``boundary_dfdp`` is the riding flow's parameter derivative, and
    ``propagate_boundary(param_sensitivity=True)`` integrates ``Psi = dz/dp`` along the
    arc: both agree with central differences over the parameters."""
    k = compiled[name][2]
    z, p = np.array(point[0]), np.array(point[1], dtype=float)
    t = 0.37
    np.testing.assert_allclose(
        k.boundary_dfdp(0, t, z, p),
        fd_jacobian(lambda q: np.asarray(k.boundary_rhs(0, t, z, q)), p), atol=1e-7)
    r = expect_success(k.propagate_boundary(0, 0.2, z, 0.6, p, stm=True, param_sensitivity=True))
    plain = expect_success(k.propagate_boundary(0, 0.2, z, 0.6, p, stm=True))
    np.testing.assert_allclose(r.z, plain.z, atol=1e-12)
    stm, plain_stm, dz_dp = r.stm, plain.stm, r.dz_dp
    assert stm is not None and plain_stm is not None and dz_dp is not None
    np.testing.assert_allclose(stm, plain_stm, atol=1e-10)
    fd = fd_jacobian(lambda q: np.asarray(expect_success(k.propagate_boundary(0, 0.2, z, 0.6, q)).z), p, h=1e-6)
    np.testing.assert_allclose(dz_dp, fd, atol=1e-6 * max(1.0, np.abs(fd).max()))
