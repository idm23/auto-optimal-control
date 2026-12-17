"""Arc-by-arc propagation of extremals: switches, cost, STM and parameter sensitivities.

``propagate`` is the forward map from an initial state and costate to the
extremal. Its state transition matrix must equal finite differences of that
map, including across bang-bang switches (where it jumps).
"""

import threading
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fast_numerical_integration.integrators import solve_ivp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.shooting import Tolerances

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import poly1d

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.numeric import NumericSystem
    from auto_optimal_control.pontryagin import PontryaginSystem


def fd_columns(
    f: Callable[[NDArray[np.float64]], NDArray[np.float64]], x0: ArrayLike, h: float,
) -> NDArray[np.float64]:
    """The derivative of ``f`` at ``x0`` by central differences."""
    x = np.asarray(x0, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((f(x + e) - f(x - e)) / (2 * h))
    return np.array(cols).T


KW = Tolerances(rtol=1e-12, atol=1e-13)

CASES = {
    # name: (params, z0, t1)
    "zermelo": ([1.3, 0.8, 0.0, 0.0], [0.0, 0.0, -0.35, -0.68], 1.5),
    "min_time": ([2.0, 1.0, 0.0], [1.0, 0.0, 0.5 / np.sqrt(0.5), 0.5], 2 * np.sqrt(0.5)),
    "min_energy_bounded": ([2.0, 1.0, 0.5, 0.8], [1.0, 0.5, 1.5, 1.6], 2.0),
    "low_thrust": ([1.0, 0.05, 1.0, 1.0, 1.0, 1.5, 6.0],
                   [1.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.95, 0.0], 6.0),
}


def test_min_time_switch_cost_and_endpoint(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """The minimum-time move switches, ends and costs as its closed form does."""
    _, _, k = compiled["min_time"]
    for a, umax in [(1.0, 1.0), (2.5, 0.5)]:
        ts = np.sqrt(a / umax)
        r = expect_success(k.propagate(0.0, [a, 0.0, 1.0 / (umax * ts), 1.0 / umax], 2 * ts, [umax, a, 0.0],
                        cost=True, rtol=KW.rtol, atol=KW.atol))
        np.testing.assert_allclose(r.switch_times, [ts], rtol=1e-13)
        np.testing.assert_array_equal(r.arc0, [0])     # u = -u_max first
        np.testing.assert_array_equal(r.arc, [1])
        np.testing.assert_allclose(r.z[:2], 0.0, atol=1e-12)
        assert r.cost == pytest.approx(2 * ts, rel=1e-13)  # minimum time: J = t_f


def test_min_energy_cost(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """The integrated cost matches the closed form."""
    _, _, k = compiled["min_energy"]
    a, b, duration = 1.0, 0.5, 2.0
    c1, c2 = np.linalg.solve([[duration ** 3 / 6, -duration ** 2 / 2], [duration ** 2 / 2, -duration]],
                             [-(a + b * duration), -b])
    r = expect_success(k.propagate(0.0, [a, b, c1, c2], duration, [duration, a, b], cost=True,
                                   rtol=KW.rtol, atol=KW.atol))
    assert r.cost == pytest.approx((c2 ** 2 * duration - c1 * c2 * duration ** 2 + c1 ** 2 * duration ** 3 / 3) / 2,
                                      rel=1e-12)
    np.testing.assert_allclose(r.z[:2], 0.0, atol=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_stm_matches_finite_differences_across_switches(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", name: str,
) -> None:
    """The sensitivities match finite differences across switches."""
    _, _, k = compiled[name]
    p, z0, t1 = CASES[name]
    r = expect_success(k.propagate(0.0, z0, t1, p, stm=True, param_sensitivity=True, rtol=KW.rtol, atol=KW.atol))
    # Perturbations must not change the switching structure.
    n_sw = len(r.switch_times)

    def end(z: NDArray[np.float64]) -> NDArray[np.float64]:
        out = expect_success(k.propagate(0.0, z, t1, p, rtol=KW.rtol, atol=KW.atol))
        assert len(out.switch_times) == n_sw
        return out.z

    def end_p(pp: NDArray[np.float64]) -> NDArray[np.float64]:
        return expect_success(k.propagate(0.0, z0, t1, pp, rtol=KW.rtol, atol=KW.atol)).z

    # Saturation corners are not located (only bang-bang switches are), so
    # steps across them carry ~1e-9 errors: difference over a larger step.
    h, tol = (1e-4, 1e-4) if name == "min_energy_bounded" else (1e-6, 1e-6)
    stm, dz_dp = r.stm, r.dz_dp
    assert stm is not None and dz_dp is not None
    np.testing.assert_allclose(stm, fd_columns(end, z0, h), rtol=tol, atol=tol)
    np.testing.assert_allclose(dz_dp, fd_columns(end_p, p, h), rtol=tol, atol=tol)
    # Carrying Psi changes the step sizes (it enters the error norm), not the STM.
    stm2 = expect_success(k.propagate(0.0, z0, t1, p, stm=True, rtol=KW.rtol, atol=KW.atol)).stm
    assert stm2 is not None
    np.testing.assert_allclose(stm2, stm, rtol=1e-9, atol=1e-10)
    # Sensitivity to the final time is the dynamics at the end.
    later = expect_success(k.propagate(0.0, z0, t1 + 1e-6, p, rtol=KW.rtol, atol=KW.atol)).z
    earlier = expect_success(k.propagate(0.0, z0, t1 - 1e-6, p, rtol=KW.rtol, atol=KW.atol)).z
    np.testing.assert_allclose(r.dz_dt1, (later - earlier) / 2e-6, rtol=1e-6, atol=1e-6)


def test_jump_is_needed(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """Integrating Phi' = A Phi across a switch without the jump gives the wrong STM."""
    _, _, k = compiled["min_time"]
    p, z0, t1 = CASES["min_time"]
    r = expect_success(k.propagate(0.0, z0, t1, p, stm=True, rtol=KW.rtol, atol=KW.atol))
    (ts,) = r.switch_times
    stm = r.stm
    assert stm is not None
    eye = np.eye(4).reshape(-1)
    # Fixed arcs, no events: plain variational equations on each side.
    before = solve_ivp(k.ArcDynamics(p, [0], stm=True), (0.0, ts), np.concatenate([z0, eye]),
                       method="DOP853", rtol=KW.rtol, atol=KW.atol).y[:, -1]
    after = solve_ivp(k.ArcDynamics(p, [1], stm=True), (ts, t1), np.concatenate([before[:4], eye]),
                      method="DOP853", rtol=KW.rtol, atol=KW.atol).y[4:, -1].reshape(4, 4)
    without_jump = after @ before[4:].reshape(4, 4)
    assert not np.allclose(without_jump, stm, atol=1e-3)
    jumped = k.stm_jump(0, ts, before, p, [0])[4:].reshape(4, 4)
    np.testing.assert_allclose(after @ jumped, stm, rtol=1e-10, atol=1e-12)


def test_low_thrust_switches_match_dense_trajectory(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """Low thrust's switch times have their reference values, in the dense trajectory too."""
    _, _num, k = compiled["low_thrust"]
    p, z0, t1 = CASES["low_thrust"]
    r = expect_success(k.propagate(0.0, z0, t1, p, cost=True, rtol=KW.rtol, atol=KW.atol))
    np.testing.assert_allclose(r.switch_times, [1.50833477, 4.66741994, 5.55846603], rtol=1e-7)
    tr = k.trajectory(0.0, z0, t1, p, n_points=301, rtol=KW.rtol, atol=KW.atol)
    np.testing.assert_allclose(tr.switch_times, r.switch_times, rtol=1e-10)
    np.testing.assert_allclose(tr.z[-1], r.z, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(tr.H, tr.H[0], atol=1e-10)
    # Coast, burn, coast, burn. Propellant used = T_max/c * burn time = mass lost.
    np.testing.assert_array_equal(r.arc0, [0])
    t_s = r.switch_times
    burn = (t_s[1] - t_s[0]) + (t1 - t_s[2])
    assert r.cost == pytest.approx(0.05 * burn, rel=1e-9)
    assert z0[4] - r.z[4] == pytest.approx(r.cost, rel=1e-9)
    on = tr.u[:, 2] == 1.0
    np.testing.assert_array_equal(on, ((tr.t > t_s[0]) & (tr.t < t_s[1])) | (tr.t > t_s[2]))


def test_batch_equals_single_and_threads_agree(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """A batch gives each start's own result, on any number of threads."""
    _, _, k = compiled["low_thrust"]
    p, z0, t1 = CASES["low_thrust"]
    rng = np.random.default_rng(5)
    z_mat0 = np.tile(z0, (16, 1))
    z_mat0[:, 5:9] += 0.05 * rng.normal(size=(16, 4))
    serial = k.propagate_batch(0.0, z_mat0, t1, p, stm=True, cost=True, rtol=KW.rtol, atol=KW.atol)
    threaded = k.propagate_batch(0.0, z_mat0, t1, p, stm=True, cost=True, n_threads=4, rtol=KW.rtol, atol=KW.atol)
    for a, b in ((serial.z, threaded.z), (serial.stm, threaded.stm), (serial.cost, threaded.cost),
                 (serial.n_switches, threaded.n_switches), (serial.nfev, threaded.nfev),
                 (serial.status, threaded.status), (serial.arc, threaded.arc)):
        np.testing.assert_array_equal(a, b)
    stms, costs = serial.stm, serial.cost
    assert stms is not None and costs is not None
    for i in (0, 7, 15):
        one = expect_success(k.propagate(0.0, z_mat0[i], t1, p, stm=True, cost=True, rtol=KW.rtol, atol=KW.atol))
        np.testing.assert_array_equal(serial.z[i], one.z)
        np.testing.assert_array_equal(stms[i], one.stm)
        assert costs[i] == one.cost
        n = serial.n_switches[i]
        np.testing.assert_array_equal(serial.switch_times[i, :n], one.switch_times)
        assert np.isnan(serial.switch_times[i, n:]).all()
    # Per-row time spans.
    t1s = np.linspace(1.0, 6.0, 16)
    var = k.propagate_batch(0.0, z_mat0, t1s, p, rtol=KW.rtol, atol=KW.atol)
    np.testing.assert_array_equal(var.t, t1s)


def test_sampling_costates_from_the_fixed_initial_state(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """The forward map lam0 -> extremal, as a sampler would use it."""
    _, _, k = compiled["min_time"]
    p = [1.0, 1.0, 0.0]
    np.testing.assert_array_equal(k.initial_state(p), [1.0, 0.0])
    lam = np.random.default_rng(6).normal(size=(200, 2))
    z0 = np.array([k.z0(lam_k, p) for lam_k in lam])
    out = k.propagate_batch(0.0, z0, 2.0, p, cost=True, n_threads=2, rtol=KW.rtol, atol=KW.atol)
    assert (out.status == 0).all()
    assert out.n_switches.max() <= 1                    # the double integrator switches at most once
    cost = out.cost
    assert cost is not None
    np.testing.assert_allclose(cost, 2.0, rtol=1e-12)
    best = np.argmin(np.linalg.norm(out.z[:, :2], axis=1))
    assert np.linalg.norm(out.z[best, :2]) < 1.0


def test_gil_is_released(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """Other threads run while a propagation does."""
    _, _, k = compiled["low_thrust"]
    p, z0, t1 = CASES["low_thrust"]
    z_mat0 = np.tile(z0, (64, 1))
    results = []

    def work() -> None:
        results.append(k.propagate_batch(0.0, z_mat0, t1, p, stm=True, rtol=KW.rtol, atol=KW.atol).z)

    threads = [threading.Thread(target=work) for _ in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for z in results[1:]:
        np.testing.assert_array_equal(z, results[0])


def test_saturation_kinks_restart_the_step(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """u = clip(-lam_v, -1, 1) with lam_v = 1.5 - 2t: saturated at -1, a ramp from
    t = 0.25 to 1.25, saturated at 1. The integration restarts at both kinks
    (they do not count as switches) and matches the exact piecewise
    polynomial to the integration tolerance."""
    k = compiled["min_energy_bounded"][2]
    p = [2.0, 0.0, 0.0, 1.0]                       # T, a, b, u_max
    z0 = [0.0, 0.0, 2.0, 1.5]
    assert k.N_KINKS == 2
    r = expect_success(k.propagate(0.0, z0, 2.0, p, cost=True, max_switches=0, rtol=KW.rtol, atol=KW.atol))
    assert len(r.switch_times) == 0

    # Exact: integrate u piece by piece.
    def pieces() -> "Iterator[tuple[float, float, poly1d]]":
        yield 0.0, 0.25, np.poly1d([-1.0])
        yield 0.25, 1.25, np.poly1d([2.0, -1.5])
        yield 1.25, 2.0, np.poly1d([1.0])

    x = v = cost = 0.0
    for a, b, u in pieces():
        v_mat = u.integ()
        x_mat = (v_mat - v_mat(a) + v).integ()
        x, v = x + x_mat(b) - x_mat(a), v + v_mat(b) - v_mat(a)
        cost += (u * u / 2).integ()(b) - (u * u / 2).integ()(a)
    np.testing.assert_allclose(r.z[:2], [x, v], rtol=0, atol=1e-11)
    assert r.cost == pytest.approx(cost, abs=1e-11)
    tr = k.trajectory(0.0, z0, 2.0, p, t_eval=[2.0], rtol=KW.rtol, atol=KW.atol)
    np.testing.assert_allclose(tr.z[0, :2], [x, v], atol=1e-11)
    assert len(tr.switch_times) == 0


def test_a_short_burn_inside_one_long_coast_step_is_found(kernel_cache: "Path") -> None:
    """A minimum-fuel triple integrator coasts on polynomials, so the integrator's steps
    grow long; its switching function ``S = 1 + lambda_a`` is a quadratic in time that
    dips below zero on [3.7, 6.3] inside one such step. The guards are tested inside
    every step (``n_interior``), with or without the STM, so both find the burn: tested
    only at the ends, the plain propagation stepped over a minimum-fuel transfer's burn
    that the STM's shorter steps found (Observation O14)."""
    import sympy as sp

    from auto_optimal_control.build import build_kernels
    from auto_optimal_control.pontryagin import derive
    from auto_optimal_control.problem import Box, OptimalControlProblem

    t, x, v, a, u = sp.symbols("t x v a u", real=True)
    problem = OptimalControlProblem(
        name="triple_integrator_fuel", time=t, states=[x, v, a], controls=[u],
        dynamics=[v, a, u], running_cost=u, initial_state=[0, 0, 0],
        final_state={x: 1, v: 0, a: 0}, final_time=10, control_sets=[Box(u, 0, 1)])
    k = build_kernels(derive(problem), cache_dir=kernel_cache)
    # lambda_a(t) = lambda_a0 - lambda_v0 t + lambda_x0 t^2 / 2, so S = 0.01 (t - 5)^2 - 0.0169.
    z0 = np.array([0.0, 0.0, 0.0, 0.02, 0.1, 0.25 - 0.0169 - 1.0])
    runs = [expect_success(k.propagate(0.0, z0, 10.0, None, stm=stm, rtol=1e-12, atol=1e-12))
            for stm in (False, True)]
    for r in runs:
        np.testing.assert_allclose(r.switch_times, [3.7, 6.3], atol=1e-9)
    np.testing.assert_allclose(runs[0].z, runs[1].z, rtol=0, atol=1e-10)
    # The burn's thrust is felt: a = the burn's length after it, 2.6.
    assert runs[0].z[2] == pytest.approx(2.6, abs=1e-9)
