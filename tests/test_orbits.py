"""Low-thrust orbit transfers (auto_optimal_control.orbits) and derive() on large dynamics."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from auto_optimal_control.orbits import low_thrust_transfer
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.symbolic.algebra import SIMPLIFY_LIMIT_OPS, simplified
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from pathlib import Path


def test_simplify_is_bounded_by_the_expression_size() -> None:
    """Expressions above a size are not simplified."""
    x = sp.Symbol("x", real=True)
    assert simplified(sp.sin(x) ** 2 + sp.cos(x) ** 2) == 1
    big = sp.Add(*[sp.sin(x) ** 2 * sp.cos(k * x) + sp.cos(x) ** 2 * sp.cos(k * x) for k in range(1, 60)])
    assert sp.count_ops(big) > SIMPLIFY_LIMIT_OPS
    assert simplified(big) is big


def test_a_transfer_in_equinoctial_elements_derives_and_thrusts_along_minus_b() -> None:
    """The two-body minimum-time transfer derives in seconds (simplify() on its rates took
    many minutes), and its thrust direction is the unit vector that minimizes H."""
    p = low_thrust_transfer(objective="time", zonal_degree=1)
    d = derive(p)
    u = list(p.controls)
    rng = np.random.default_rng(1)
    x = dict(zip(p.states, [1.2, 0.05, -0.02, 0.1, 0.03, 0.7, 0.9], strict=True))
    for _ in range(3):
        point = {**x, **dict(zip(d.costates, rng.normal(size=7), strict=True)),
                 **dict(zip(p.params, [0.01, 3.7] + [0.0] * 11, strict=True))}
        star = np.array([float(substitute(d.control_law[c], point)) for c in u])
        assert np.linalg.norm(star) == pytest.approx(1, rel=1e-12)
        b = np.array([float(substitute(sp.diff(d.hamiltonian_full, c), point)) for c in u])
        assert star == pytest.approx(-b / np.linalg.norm(b), rel=1e-10)


def test_the_fuel_transfers_direction_does_not_depend_on_the_throttle() -> None:
    """With a throttle the thrust's direction is still -b/|b| with the throttle, thrust and
    mass cancelled: the throttle's law (with c and lam_m in it) is not substituted into
    it, and the regularized problem (a Max and a Min in the throttle's law) derives."""
    from auto_optimal_control.homotopy import regularize

    p = low_thrust_transfer(objective="fuel", zonal_degree=1)
    for problem in (p, regularize(p)[0]):
        d = derive(problem)
        names = {str(s) for c in list(p.controls)[:3] for s in d.control_law[c].free_symbols}
        assert not names & {"delta", "c", "lam_m", "T_max", "eps_reg"}
        assert "lam_p" in names
        # and the throttle's own law is free of every control
        assert not d.control_law[p.controls[3]].free_symbols & set(p.controls)


def test_a_free_node_target_keeps_the_inclination_not_the_node() -> None:
    """With ``free_node`` the target fixes ``p, f, g`` and ``h^2 + k^2`` (the inclination):
    any node is on it."""
    p_mat = low_thrust_transfer(objective="time", zonal_degree=2, free_node=True)
    _p, _f, _g, h, k = p_mat.states[:5]
    assert len(p_mat.terminal_constraints) == 4
    hf, kf = p_mat.params[-2:]
    values = {h: 0.3, k: 0.4, hf: 0.5, kf: 0.0}
    psi, = [c for c in p_mat.terminal_constraints if h in c.free_symbols]
    assert float(substitute(psi, values)) == pytest.approx(0.0, abs=1e-15)
    assert float(psi.subs({**values, h: 0.0, k: 0.5})) == pytest.approx(0.0, abs=1e-15)
    assert float(psi.subs({**values, h: 0.0, k: 0.6})) != pytest.approx(0.0)
    derive(p_mat)


def test_a_perturbation_from_force_models_compiles_to_the_zonal_problem(kernel_cache: "Path") -> None:
    """analytical-astro-prop's J2 as a force model, through orbit_forces.perturbation (steps
    of its graph, Outlined in the dynamics), gives the kernels of the problem's own J2:
    the same rates and Jacobians, with the perturbation's weight w = 1."""
    from analytical_astro_prop import EARTH, CanonicalUnits
    from analytical_astro_prop.forces import Gravity, SympyForce

    from auto_optimal_control import orbit_forces
    from auto_optimal_control.build import build_kernels
    units = CanonicalUnits.of(EARTH)
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]})
    pert = orbit_forces.perturbation([SympyForce(lambda t, r, v: j2.perturbation(r))], None, 0.0, units,
                                     name="test_j2")
    zonal = low_thrust_transfer(objective="time", zonal_degree=2)
    forced = low_thrust_transfer(objective="time", zonal_degree=1, perturbation=pert)
    assert forced.params[-1].name == "w" and forced.name.endswith("_test_j2")
    ka = build_kernels(derive(zonal), cache_dir=kernel_cache)
    kb = build_kernels(derive(forced), cache_dir=kernel_cache)
    rng = np.random.default_rng(7)
    for _ in range(4):
        x = [rng.uniform(1.05, 1.2), *rng.normal(size=2) * 0.01, *rng.normal(size=2) * 0.3,
             rng.uniform(0, 2 * np.pi), 0.9]
        z = np.array([*x, *rng.normal(size=7)])
        ends = list(rng.normal(size=11))
        pa = np.array([0.01, 3.7, EARTH.J[2], *ends])
        pb = np.array([0.01, 3.7, *ends, 1.0])
        t = rng.uniform(0, 50)
        assert kb.rhs(t, z, pb) == pytest.approx(ka.rhs(t, z, pa), rel=1e-12, abs=1e-15)
        a, b = ka.jacobian(t, z, pa, None), kb.jacobian(t, z, pb, None)
        assert pytest.approx(a, rel=1e-10, abs=1e-12 * np.abs(a).max()) == b


def test_forces_on_the_surface_scale_with_the_mass(monkeypatch: pytest.MonkeyPatch, kernel_cache: "Path") -> None:
    """A force with a spacecraft of given mass (drag, radiation pressure) divides by the
    transfer's mass: J2 once as a body force and once on the surface gives the state
    rates of the zonal problem with J_2 (1 + 1/m), and its exact Jacobian, 1/m's
    derivatives included, is the difference quotient of its rates."""
    import types

    from analytical_astro_prop import EARTH, CanonicalUnits
    from analytical_astro_prop.forces import Gravity, SympyForce

    from auto_optimal_control import orbit_forces
    from auto_optimal_control.build import build_kernels
    units = CanonicalUnits.of(EARTH)
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]})
    body = SympyForce(lambda t, r, v: j2.perturbation(r))
    surface = SympyForce(lambda t, r, v: j2.perturbation(r))
    monkeypatch.setattr(surface, "spacecraft", types.SimpleNamespace(mass=150.0), raising=False)
    assert orbit_forces.per_mass(surface) and not orbit_forces.per_mass(body)
    pert = orbit_forces.perturbation([body, surface], None, 0.0, units, name="test_j2_surface")
    assert pert.mass_dependent
    zonal = low_thrust_transfer(objective="time", zonal_degree=2)
    forced = low_thrust_transfer(objective="time", zonal_degree=1, perturbation=pert)
    ka = build_kernels(derive(zonal), cache_dir=kernel_cache)
    kb = build_kernels(derive(forced), cache_dir=kernel_cache)
    rng = np.random.default_rng(11)
    for m in (1.0, 0.8, 0.55):
        x = [rng.uniform(1.05, 1.2), *rng.normal(size=2) * 0.01, *rng.normal(size=2) * 0.3,
             rng.uniform(0, 2 * np.pi), m]
        z = np.array([*x, *rng.normal(size=7)])
        ends = list(rng.normal(size=11))
        pa = np.array([0.01, 3.7, EARTH.J[2] * (1 + 1 / m), *ends])
        pb = np.array([0.01, 3.7, *ends, 1.0])
        t = rng.uniform(0, 50)
        assert kb.rhs(t, z, pb)[:7] == pytest.approx(ka.rhs(t, z, pa)[:7], rel=1e-12, abs=1e-15)
        jac = kb.jacobian(t, z, pb, None)
        h = 1e-6
        fd = np.array([(kb.rhs(t, z + h * e, pb) - kb.rhs(t, z - h * e, pb)) / (2 * h)
                       for e in np.eye(len(z))]).T
        assert pytest.approx(fd, rel=1e-6, abs=1e-7 * np.abs(jac).max()) == jac
