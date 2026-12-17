"""Singular arcs: derivation, kernels, and exact shooting against closed forms.

- The singular regulator, ``min int x^2``, ``x' = u``, ``|u| <= 1``, from
  ``x(0) = a`` back to ``x(T) = a``: ``u = -1`` to ``t = a``, the singular
  arc ``x = 0`` to ``T - a``, then ``u = +1``. ``lambda(0) = a^2``,
  ``nu = -a^2``, cost ``2 a^3 / 3``.
- Goddard's rocket: full thrust, singular, coast. ``h(t_f) = 1.01283692``
  at ``t_f = 0.19885626`` (Graichen & Petit 2008, collocation with a
  vanishing penalty).
"""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.arcs.records import arc_values
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import Box, OptimalControlProblem
from auto_optimal_control.shooting import MultiArcShooting, SingleShooting, parameter_continuation
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from auto_optimal_control.build import Kernels
    from auto_optimal_control.numeric import NumericSystem
    from auto_optimal_control.pontryagin import PontryaginSystem
    from auto_optimal_control.shooting import ShootingSolution

GODDARD = list(examples.GODDARD_PARAMS)


def fd_jacobian(
    f: Callable[[NDArray[np.float64]], NDArray[np.float64]], v: NDArray[np.float64], h: float = 1e-7,
) -> NDArray[np.float64]:
    """The Jacobian of ``f`` by central differences."""
    return np.array([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))]).T


@pytest.fixture(scope="module")
def reg(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> "Kernels":
    """Kernels of the singular regulator."""
    return compiled["singular_regulator"][2]


@pytest.fixture(scope="module")
def god(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> "Kernels":
    """Kernels of Goddard's rocket."""
    return compiled["goddard"][2]


# -- derivation ---------------------------------------------------------------

def test_regulator_singular_arc() -> None:
    """The regulator's singular control is derived."""
    s = derive(examples.singular_regulator(), singular=True)
    (arc,) = s.singular_arcs
    x, lam, u = s.states[0], s.costates[0], s.controls[0]
    assert arc is not None
    assert arc.derivatives == (lam, -2 * x, -2 * u)
    assert arc.law == {u: 0}
    assert arc.legendre_clebsch == 2
    assert arc.dynamics == (0, -2 * x)
    assert arc.junction == (lam, -2 * x)


def test_goddard_singular_control_keeps_the_junction_conditions() -> None:
    """Along F(u_s), d/dt (S, S') = (S', S''(u_s)) = (S', 0) at any point."""
    s = derive(examples.goddard(), singular=True)
    (arc,) = s.singular_arcs
    z = s.z
    rng = np.random.default_rng(1)
    params = dict(zip(s.params, GODDARD, strict=True))
    for _ in range(3):
        base = np.array([1.01, 0.1, 0.8, -1.0, -0.3, -0.5])
        point = dict(zip(z, (base + rng.normal(0, 0.05, base.size)).tolist(), strict=True))
        point.update(params)
        assert arc is not None
        s_mat, s1 = arc.junction
        rhs = [substitute(e, point) for e in arc.dynamics]
        d0 = sum(substitute(sp.diff(s_mat, zi), point) * fi for zi, fi in zip(z, rhs, strict=True))
        d1 = sum(substitute(sp.diff(s1, zi), point) * fi for zi, fi in zip(z, rhs, strict=True))
        assert float(d0) == pytest.approx(float(substitute(s1, point)), rel=1e-12)
        assert abs(float(d1)) < 1e-9


def test_singular_arcs_are_opt_in() -> None:
    """Singular arcs are derived only when asked for."""
    s = derive(examples.singular_regulator())
    assert s.singular_arcs == (None,)
    assert "singular=True" in s.singular_unsupported[0]


def test_order_two_is_unsupported() -> None:
    """A singular arc of order 2 is reported as unsupported."""
    # Minimum-time double integrator: S = lam_v, S' = -lam_x, S'' = 0.
    s = derive(examples.double_integrator_min_time(), singular=True)
    assert s.singular_arcs == (None,)
    assert "order 2" in s.singular_unsupported[0]


def test_unit_vector_is_unsupported() -> None:
    """A unit-vector control is reported as unsupported."""
    s = derive(examples.planar_low_thrust_fuel(), singular=True)
    assert s.singular_arcs == (None,)
    assert "unit-vector" in s.singular_unsupported[0]


def test_other_bounded_controls_are_unsupported() -> None:
    """A singular arc beside other bounded controls is reported as unsupported."""
    t, x, y, u, w = sp.symbols("t x y u w", real=True)
    prob = OptimalControlProblem(
        time=t, states=[x, y], controls=[u, w], dynamics=[u, w], running_cost=x ** 2 + w ** 2,
        initial_state=[1, 0], final_time=1, control_sets=[Box(u, -1, 1), Box(w, -1, 1)])
    s = derive(prob, singular=True)
    assert s.singular_arcs == (None,)
    assert "smooth laws" in s.singular_unsupported[0]


# -- kernels ------------------------------------------------------------------

def test_goddard_singular_kernels(god: "Kernels") -> None:
    """The rocket's singular kernels match finite differences."""
    rng = np.random.default_rng(2)
    z = np.array([1.01, 0.1, 0.8, -1.0, -0.3, -0.5]) + rng.normal(0, 0.05, 6)
    f = god.singular_rhs(0, 0.0, z, GODDARD)
    n, n_t, n_z = god.singular_junction(0, 0.0, z, GODDARD)
    assert n_t[0] + n_z[0] @ f == pytest.approx(n[1], rel=1e-10)
    assert abs(n_t[1] + n_z[1] @ f) < 1e-8 * np.abs(n_z[1] * f).max()
    a = god.singular_jacobian(0, 0.0, z, GODDARD)
    fd = fd_jacobian(lambda w: god.singular_rhs(0, 0.0, w, GODDARD), z)
    assert np.allclose(a, fd, rtol=1e-6, atol=1e-6 * np.abs(a).max())
    # The thrust is S'' = 0 solved for u: on the arc H does not depend on it.
    u_s = god.singular_control(0, 0.0, z, GODDARD)
    assert god.singular_hamiltonian(0, 0.0, z, GODDARD) == pytest.approx(
        god.hamiltonian(0, z, GODDARD) + n[0] * (u_s[0] - god.control(0, z, GODDARD)[0]),
        rel=1e-12)
    with pytest.raises(ValueError, match="out of range"):
        god.singular_rhs(1, 0.0, z, GODDARD)


def test_frozen_propagation(reg: "Kernels") -> None:
    """A frozen control keeps its bound though the law would switch."""
    # From x = 1 with lam = 1 (S > 0, the law picks u = -1), held at +1.
    r = expect_success(reg.propagate(0.0, [1.0, 1.0], 1.0, [4.0, 1.0], arc=[1], frozen=[0]))
    assert r.z[0] == pytest.approx(2.0, abs=1e-12)
    assert len(r.switch_times) == 0
    with pytest.raises(ValueError, match="out of range"):
        expect_success(reg.propagate(0.0, [1.0, 1.0], 1.0, [4.0, 1.0], frozen=[1]))


def test_singular_kernels_need_derivation(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """Kernels derived without singular arcs refuse to evaluate one."""
    k = compiled["min_time"][2]
    assert k.SINGULAR_ARCS == (False,)
    with pytest.raises(ValueError, match="no singular-arc kernels"):
        k.singular_rhs(0, 0.0, np.zeros(4), [1.0, 1.0, 0.0])


# -- shooting -----------------------------------------------------------------

@pytest.mark.parametrize("duration, a", [(4.0, 1.0), (3.0, 0.5)])
def test_regulator_exact(reg: "Kernels", duration: float, a: float) -> None:
    """The regulator's singular arc has its closed form."""
    sh = MultiArcShooting(reg, [duration, a], [("singular", "u", "lower", "upper")])
    v = sh.pack_arcs(sh.pack([0.8 * a * a], [-0.5]), [(1.2 * a, duration - 0.7 * a)])
    _res, jac = sh.residual_jacobian(v)
    assert np.allclose(jac, fd_jacobian(sh.residual, v), atol=1e-6)
    sol = sh.solve(v)
    assert sol.success and sol.max_violation == 0.0
    assert sol.v == pytest.approx([a * a, -a * a, a, duration - a], abs=1e-10)
    assert sh.cost(sol.v) == pytest.approx(2 * a ** 3 / 3, abs=1e-12)
    d = sh.diagnostics(sol.v)
    assert d.singular_legendre == [(2.0, 2.0)]
    assert d.singular_bound_violation == [0.0]
    assert np.allclose(d.singular_u[0], 0.0)
    assert d.held_sign_violation[0] < 1e-12
    tr = sh.trajectory(sol.v)
    on = tr.singular == 0
    assert np.abs(tr.z[on, 0]).max() < 1e-12
    assert set(tr.u[~on, 0]) == {-1.0, 1.0}
    assert tr.junctions == pytest.approx([a, duration - a], abs=1e-10)


def test_switch_jacobian(reg: "Kernels") -> None:
    """A switch time is an unknown: the Jacobian chains the jump in F through dz/dt_s."""
    sh = MultiArcShooting(reg, [4.0, 1.0], [("switch", "u"), ("singular", "u", "upper", "lower")])
    assert sh.structure.frozen == {0: 0}
    v = sh.pack_arcs(sh.pack([0.5], [0.2]), [0.4, (0.9, 2.5)])
    res, jac = sh.residual_jacobian(v)
    assert len(res) == len(v) == 5
    assert np.allclose(jac, fd_jacobian(sh.residual, v), atol=1e-6)


def test_structure_errors(
    reg: "Kernels", compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """Impossible singular structures are refused with a reason."""
    with pytest.raises(ValueError, match="before, after"):
        MultiArcShooting(reg, [4.0, 1.0], [("singular", "u")])
    with pytest.raises(ValueError, match="entered from"):
        MultiArcShooting(reg, [4.0, 1.0], [("singular", "u", "lower", "upper"),
                                           ("singular", "u", "lower", "upper")])
    with pytest.raises(ValueError, match="not a bang-bang control"):
        MultiArcShooting(reg, [4.0, 1.0], [("singular", "x", "lower", "upper")])
    with pytest.raises(ValueError, match="no singular arc"):
        MultiArcShooting(compiled["min_time"][2], [1.0, 1.0, 0.0],
                         [("singular", "u", "lower", "upper")])
    with pytest.raises(ValueError, match="arc kind"):
        MultiArcShooting(reg, [4.0, 1.0], [("bang", "u")])


def test_regulator_from_smoothed(
    reg: "Kernels", compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """The smoothed regulator at eps = 0.1 seeds the exact solve.

    Smoothed single shooting does not get much lower: between the ramps
    ``x' = -lambda / eps``, ``lambda' = -2 x`` grows like ``exp(sqrt(2/eps) t)``,
    so it fails below about ``eps = 0.07``. The junctions are then off by
    about ``sqrt(eps)``, close enough for the exact structure.
    """
    ks = compiled["singular_regulator_smoothed"][2]
    path = parameter_continuation(ks, [4.0, 1.0, 1.0], "eps", np.logspace(0, -1, 5),
                                  SingleShooting(ks, [4.0, 1.0, 1.0]).solve([1.0, -1.0]).v)
    eps, smooth = path[-1]
    tr = SingleShooting(ks, [4.0, 1.0, eps]).trajectory(smooth.v, n_points=4001)
    sh, v = MultiArcShooting.from_smoothed(reg, [4.0, 1.0], [("singular", "u", "lower", "upper")],
                                           smooth.v, tr.t, tr.u)
    assert sh.unpack_arcs(v)[0] == pytest.approx((1.0, 3.0), abs=0.3)
    sol = sh.solve(v)
    assert sol.success
    assert sol.v == pytest.approx([1.0, -1.0, 1.0, 3.0], abs=1e-10)
    with pytest.raises(ValueError, match="leaves its bounds"):
        MultiArcShooting.from_smoothed(reg, [4.0, 1.0], [("singular", "u", "lower", "upper")],
                                       smooth.v, tr.t, np.ones_like(tr.u))


# -- Goddard ------------------------------------------------------------------

def test_goddard_exact(god: "Kernels") -> None:
    """Full thrust, singular, coast. With the thrust held at its bounds on the
    free arcs, the exact structure converges from a rough guess."""
    sh = MultiArcShooting(god, GODDARD, [("singular", "u", "upper", "lower")])
    v = sh.pack_arcs(sh.pack([-2.5, -0.18, 0.005], [-0.03], 0.2), [(0.03, 0.1)])
    exact = sh.solve(v)
    assert exact.success and exact.max_violation == 0.0
    _res, jac = sh.residual_jacobian(exact.v)
    assert np.allclose(jac, fd_jacobian(sh.residual, exact.v, h=1e-8), rtol=1e-4,
                       atol=1e-5 * np.abs(jac).max())
    t_in, t_out = arc_values(sh.unpack_arcs(exact.v)[0])
    traj = sh.trajectory(exact.v)
    assert traj.z[-1, 0] == pytest.approx(1.01283692, abs=1e-8)
    assert exact.tf == pytest.approx(0.19885626, abs=1e-8)
    assert traj.z[-1, 2] == pytest.approx(GODDARD[4], abs=1e-10)
    assert 0 < t_in < t_out < exact.tf
    d = sh.diagnostics(exact.v)
    lo, hi = d.singular_u[0]
    assert 0 < lo[0] < hi[0] < GODDARD[3]
    assert d.singular_legendre[0][0] > 0
    assert d.held_sign_violation[0] < 1e-10


# -- Goddard with a dynamic-pressure limit ------------------------------------

@pytest.fixture(scope="module")
def god_q_solution(
    god: "Kernels", compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> "tuple[MultiArcShooting, ShootingSolution]":
    """Full thrust, ride q = 10, singular, coast, seeded from the free solution."""
    kq = compiled["goddard_q"][2]
    free = MultiArcShooting(god, GODDARD, [("singular", "u", "upper", "lower")])
    fsol = free.solve(free.pack_arcs(free.pack([-2.5, -0.18, 0.005], [-0.03], 0.2), [(0.03, 0.1)]))
    params = list(examples.GODDARD_Q_PARAMS)
    sh = MultiArcShooting(kq, params, [("boundary", "q_max"),
                                       ("singular", "u", "upper", "lower", "joined")])
    t_out = arc_values(free.unpack_arcs(fsol.v)[0])[1]
    return sh, sh.solve(sh.pack_arcs(fsol.v, [(0.015, 0.05, [0.0]), t_out]))


def test_goddard_dynamic_pressure(god_q_solution: "tuple[MultiArcShooting, ShootingSolution]") -> None:
    """The rocket is solved with a limit on the dynamic pressure."""
    sh, sol = god_q_solution
    assert sol.success and sol.max_violation < 1e-10
    assert len(sol.v) == 9               # base 5, boundary (t_in, t_out, pi), singular exit
    _res, jac = sh.residual_jacobian(sol.v)
    assert np.allclose(jac, fd_jacobian(sh.residual, sol.v, h=1e-8), rtol=1e-4,
                       atol=1e-5 * np.abs(jac).max())
    boundary, s_out = sh.unpack_arcs(sol.v)
    b_in, b_out, pi = arc_values(boundary)
    assert isinstance(s_out, float)              # the joined singular arc's exit
    assert 0 < b_in < b_out < s_out < sol.tf
    tr = sh.trajectory(sol.v, n_points=4001)
    # Graichen & Petit (2008) report 1.01271727, approaching the limit from
    # inside; the exact extremal is 4e-7 higher and still feasible.
    assert tr.z[-1, 0] == pytest.approx(1.01271727, rel=1e-6)
    assert tr.z[-1, 0] > 1.01271727
    assert tr.z[-1, 0] < 1.01283692      # below the free optimum
    assert sol.tf == pytest.approx(0.20407108, rel=2e-4)
    q = 12400 * tr.z[:, 1] ** 2 * np.exp(-500 * (tr.z[:, 0] - 1)) / 2
    assert q.max() == pytest.approx(10.0, abs=1e-9)
    on = tr.arc == 0
    assert np.abs(q[on] - 10).max() < 1e-9
    d = sh.diagnostics(sol.v)
    assert np.atleast_1d(pi)[0] > 0 and d.boundary_mu[0][0] > -1e-12
    assert d.boundary_bound_violation == [0.0] and d.singular_bound_violation == [0.0]
    assert d.singular_legendre[0][0] > 0
    assert d.held_sign_violation[0] < 1e-10


def test_joined_needs_a_boundary_arc(god: "Kernels") -> None:
    """A joined singular arc must follow a boundary arc."""
    with pytest.raises(ValueError, match="must follow a boundary arc"):
        MultiArcShooting(god, GODDARD, [("singular", "u", "upper", "lower", "joined")])
