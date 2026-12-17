"""Generated C kernels against the NumPy reference and against finite differences."""

import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from fast_numerical_integration.integrators import integrate, solve_ivp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.build import build_kernels
from auto_optimal_control.examples import all_examples, double_integrator_min_energy
from auto_optimal_control.homotopy import HomotopySuccess
from auto_optimal_control.kernels.arc_graph import ArcGraph
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.pontryagin import derive

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.random import Generator

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.numeric import NumericSystem
    from auto_optimal_control.pontryagin import PontryaginSystem

NAMES = list(all_examples())


def random_point(pmp: "PontryaginSystem", rng: "Generator") -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """t, z, p with positive symbols kept positive."""
    z = np.array([rng.uniform(0.3, 2.0) if s.is_positive else rng.uniform(-2.0, 2.0)
                  for s in pmp.z])
    p = np.array([rng.uniform(0.3, 2.0) if s.is_positive else rng.uniform(-2.0, 2.0)
                  for s in pmp.params])
    return rng.uniform(0.1, 2.0), z, p


def fd(
    f: Callable[[NDArray[np.float64]], ArrayLike], x0: ArrayLike, h: float = 1e-6,
) -> NDArray[np.float64]:
    """Central differences of f at x0: columns are df/dx_j."""
    x = np.asarray(x0, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h * max(1.0, abs(x[j]))
        cols.append((np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * e[j]))
    return np.array(cols).T


@pytest.mark.parametrize("name", NAMES)
def test_pointwise_functions_match_numpy_reference(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", name: str,
) -> None:
    """The compiled functions match the NumPy reference at random points."""
    pmp, num, k = compiled[name]
    rng = np.random.default_rng(3)
    bc = pmp.boundary
    for _ in range(25):
        t, z, p = random_point(pmp, rng)
        np.testing.assert_allclose(k.rhs(t, z, p), num.rhs(t, z, p), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(k.control(t, z, p), num.control(t, z, p), rtol=1e-12, atol=1e-13)
        assert k.hamiltonian(t, z, p) == pytest.approx(num.hamiltonian(t, z, p), rel=1e-12, abs=1e-13)
        assert k.cost_rate(t, z, p) == pytest.approx(num.cost_rate(t, z, p), rel=1e-12, abs=1e-13)
        np.testing.assert_allclose(k.switching(t, z, p), num.switching(t, z, p), rtol=1e-12, atol=1e-13)
        # On the arc the point lies on, the arc dynamics are the dynamics.
        arc = k.initial_arc(t, z, p) if k.N_MODES else None
        np.testing.assert_allclose(k.rhs_arc(t, z, p, arc), k.rhs(t, z, p), rtol=1e-12, atol=1e-13)

        z0, zf = rng.normal(size=len(z)), rng.normal(size=len(z))
        nu = rng.normal(size=len(bc.nu))
        tf = rng.uniform(0.5, 2.0)
        np.testing.assert_allclose(k.residual(z0, zf, nu, tf, p), num.residual(z0, zf, nu, tf, p),
                                   rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", NAMES)
def test_derivative_kernels_match_finite_differences(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", name: str,
) -> None:
    """The compiled derivatives match finite differences."""
    pmp, _, k = compiled[name]
    rng = np.random.default_rng(4)
    nsw, nm = k.N_SWITCHING, k.N_MODES
    for _ in range(5):
        t, z, p = random_point(pmp, rng)
        for arc in ([None] if nm == 0 else [np.zeros(nm, int), np.ones(nm, int)]):
            a_mat = k.jacobian(t, z, p, arc)
            np.testing.assert_allclose(a_mat, fd(lambda zz, arc=arc, p=p, t=t: k.rhs_arc(t, zz, p, arc), z),
                                       rtol=1e-6, atol=1e-7)
            b = k.dfdp(t, z, p, arc)
            np.testing.assert_allclose(b, fd(lambda pp, arc=arc, t=t, z=z: k.rhs_arc(t, z, pp, arc), p),
                                       rtol=1e-6, atol=1e-7)
        if nsw:
            st, sz, sp = k.switching_gradient(t, z, p)
            np.testing.assert_allclose(sz, fd(lambda zz, p=p, t=t: k.switching(t, zz, p), z), rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(sp, fd(lambda pp, t=t, z=z: k.switching(t, z, pp), p), rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(st, fd(lambda tt, p=p, z=z: k.switching(tt[0], z, p), [t])[:, 0],
                                       rtol=1e-6, atol=1e-7)

        bc = pmp.boundary
        z0, zf = rng.normal(size=len(z)), rng.normal(size=len(z))
        # Keep the low-thrust ||lam_v(t_f)|| away from 0 and the bang-bang
        # Hamiltonian away from its kink.
        nu, tf = rng.normal(size=len(bc.nu)), rng.uniform(0.5, 2.0)
        jac = k.residual_jacobian(z0, zf, nu, tf, p)
        np.testing.assert_allclose(jac.z0, fd(lambda a, nu=nu, p=p, tf=tf, zf=zf: k.residual(a, zf, nu, tf, p), z0),
                                   rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(jac.zf, fd(lambda a, nu=nu, p=p, tf=tf, z0=z0: k.residual(z0, a, nu, tf, p), zf),
                                   rtol=1e-6, atol=1e-7)
        if len(nu):
            np.testing.assert_allclose(jac.nu, fd(lambda a, p=p, tf=tf, z0=z0, zf=zf: k.residual(z0, zf, a, tf, p),
                                                     nu), rtol=1e-6, atol=1e-7)
        if pmp.problem.free_final_time:
            def at_tf(
                a: NDArray[np.float64], nu: NDArray[np.float64] = nu, p: NDArray[np.float64] = p,
                z0: NDArray[np.float64] = z0, zf: NDArray[np.float64] = zf,
            ) -> NDArray[np.float64]:
                return k.residual(z0, zf, nu, a[0], p)
            np.testing.assert_allclose(jac.tf, fd(at_tf, [tf])[:, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(jac.p, fd(lambda a, nu=nu, tf=tf, z0=z0, zf=zf: k.residual(z0, zf, nu, tf, a), p),
                                   rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", NAMES)
def test_arc_derivatives_are_taken_on_a_graph(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", name: str,
) -> None:
    """Every example's arc dynamics record on a graph: none falls back to SymPy's diff."""
    pmp = compiled[name][0]
    flags = sp.symbols(f"on0:{len(pmp.switching_functions) + len(pmp.path_constraints)}")
    arc = ArcGraph(pmp, list(flags))
    jac = arc.jacobian({}, "z")
    assert len(jac) == len(jac[0]) == len(pmp.z)


@pytest.mark.parametrize("name", NAMES)
def test_standalone_c_compiles_cleanly(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", name: str, tmp_path: "Path",
) -> None:
    """The generated C compiles on its own without warnings."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    _, _, k = compiled[name]
    h, c = k.write_c(tmp_path)
    assert h.read_text().count("#define") >= 7
    subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-c", str(c),
                    "-o", str(tmp_path / "k.o")], check=True)


def test_cache_reuses_the_compiled_module(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]", kernel_cache: "Path",
) -> None:
    """A second build loads the module from the cache."""
    pmp, _, k = compiled["min_time"]
    mtime = k.path.stat().st_mtime_ns
    start = time.perf_counter()
    again = build_kernels(pmp, "min_time", cache_dir=kernel_cache)
    assert time.perf_counter() - start < 2.0
    assert again.path == k.path and again.path.stat().st_mtime_ns == mtime
    assert again.module is k.module
    # A different problem gets a different module.
    other = build_kernels(derive(double_integrator_min_energy()), "min_time", cache_dir=kernel_cache)
    assert other.path != k.path


def test_native_dynamics_integrate_like_the_reference_and_without_the_gil(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """The compiled dynamics integrate like the reference, with the GIL released."""
    _pmp, num, k = compiled["zermelo"]
    p = [1.3, 0.8, 0.0, 0.0]
    z0 = [0.0, 0.0, -0.35, -0.68]
    kw = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-12}
    native = solve_ivp(k.Dynamics(p), (0.0, 1.5), z0, **kw)
    ref = solve_ivp(num.ode(p), (0.0, 1.5), z0, **kw)
    np.testing.assert_allclose(native.y[:, -1], ref.y[:, -1], rtol=1e-11, atol=1e-12)
    res = integrate(k.Dynamics(p), (0.0, 1.5), z0, **kw)
    assert res.gil_released
    np.testing.assert_allclose(res.y, native.y[:, -1], rtol=1e-14)
    # Runtime parameters: changing them equals constructing with them.
    sys = k.Dynamics(p)
    sys.params = [1.0, 0.5, 0.0, 0.0]
    a = solve_ivp(sys, (0.0, 1.0), z0, **kw)
    b = solve_ivp(k.Dynamics([1.0, 0.5, 0.0, 0.0]), (0.0, 1.0), z0, **kw)
    np.testing.assert_array_equal(a.y, b.y)
    assert sys.param_names == ("V", "k", "x_T", "y_T")


def test_argument_validation(compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]") -> None:
    """Arguments of the wrong number or size are refused with a reason."""
    _, _, k = compiled["min_time"]
    with pytest.raises(TypeError, match="params"):
        k.rhs(0.0, np.zeros(4))
    with pytest.raises(ValueError, match="4 values"):
        k.rhs(0.0, np.zeros(3), [1, 1, 0])
    with pytest.raises(ValueError, match="arc"):
        k.rhs_arc(0.0, np.zeros(4), [1, 1, 0], [2])
    with pytest.raises(ValueError, match="param_sensitivity"):
        expect_success(k.propagate(0.0, np.zeros(4), 1.0, [1, 1, 0], param_sensitivity=True))
    with pytest.raises(ValueError, match="out of range"):
        k.Switching(1, [1, 1, 0])


def test_a_problems_kinks_join_the_kernels_kink_guards(kernel_cache: "Path") -> None:
    """A problem's own kinks (a jump at t = 0.5, a kink where x = 1/4) follow the clipped
    law's corners among the kernels' guards, and the flow through them is unchanged."""
    from auto_optimal_control.problem import OptimalControlProblem
    p_mat = double_integrator_min_energy(bounded=True)
    x = p_mat.states[0]
    q = OptimalControlProblem(
        name="double_integrator_min_energy_kinks", time=p_mat.time, states=p_mat.states, controls=p_mat.controls,
        params=p_mat.params, dynamics=p_mat.dynamics, running_cost=p_mat.running_cost,
        initial_state=dict(p_mat.initial_state), terminal_constraints=p_mat.terminal_constraints,
        final_time=p_mat.final_time, control_sets=p_mat.control_sets, kinks=[p_mat.time - 0.5, x - 0.25])
    base = build_kernels(derive(p_mat), cache_dir=kernel_cache)
    k = build_kernels(derive(q), cache_dir=kernel_cache)
    assert k.N_KINKS == base.N_KINKS + 2
    rng = np.random.default_rng(11)
    t, z, p = random_point(derive(q), rng)
    k_mat = k.kinks(t, z, p)
    assert k_mat[:-2] == pytest.approx(base.kinks(t, z, p), rel=1e-14)
    assert k_mat[-2:] == pytest.approx([t - 0.5, z[0] - 0.25], rel=1e-14)
    z0 = np.array([1.0, -0.5, 0.3, 0.2])
    a = expect_success(base.propagate(0.0, z0, 1.0, p, stm=True, rtol=1e-12, atol=1e-12))
    b = expect_success(k.propagate(0.0, z0, 1.0, p, stm=True, rtol=1e-12, atol=1e-12))
    assert b.z == pytest.approx(a.z, rel=1e-10, abs=1e-12)
    assert b.stm == pytest.approx(a.stm, rel=1e-9, abs=1e-11)


def test_a_start_on_a_graph(kernel_cache: "Path") -> None:
    """An initial state that is a graph step of the parameters (as a mean start is), large
    enough to be split into helper functions: the boundary functions carry its steps though
    no step reads ``tf`` or ``zf`` (fixed final time), and the start and its parameter
    gradients are evaluated on the graph."""
    import hybrid_variational_compiler as hvc

    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.problem import OptimalControlProblem
    p_mat = double_integrator_min_energy()
    duration, a, b = p_mat.params
    graph = hvc.Graph()
    terms = range(1, 401)
    start = graph.outlined(graph.from_sympy(sum(sp.sin(j * a) / j ** 2 for j in terms)), {"a": a})
    x0 = sum(np.sin(j * 0.7) / j ** 2 for j in terms)
    dx0 = sum(np.cos(j * 0.7) / j for j in terms)
    q = OptimalControlProblem(
        name="double_integrator_min_energy_graph_start", time=p_mat.time, states=p_mat.states, controls=p_mat.controls,
        params=p_mat.params, dynamics=p_mat.dynamics, running_cost=p_mat.running_cost,
        initial_state=[start, b], final_state=dict.fromkeys(p_mat.states, 0), final_time=duration)
    q.graph = graph
    k = build_kernels(derive(q), cache_dir=kernel_cache)
    p = np.array([1.5, 0.7, -0.4])
    assert k.initial_state(p) == pytest.approx([x0, -0.4], rel=1e-13)
    x, _, _ = k.start_gradients(p)
    assert pytest.approx(np.array([[0, dx0, 0], [0, 0, 1]]), rel=1e-12) == x
    r = Homotopy(q, cache_dir=kernel_cache).solve(p, ([-10, -10], [10, 10]))
    assert isinstance(r, HomotopySuccess)
    z = np.asarray(r.shooting.trajectory(r.solution.v, n_points=5).z)
    assert z[0, :2] == pytest.approx([x0, -0.4], rel=1e-12)
    assert z[-1, :2] == pytest.approx([0, 0], abs=1e-10)


def test_rewritten_kernels_compute_what_the_plain_ones_do(kernel_cache: "Path") -> None:
    """The kernels' graph steps rewritten into cheaper programs (where egglog is installed)
    give the same values, and are cached apart from the plain ones."""
    import hybrid_variational_compiler as hvc
    from hybrid_variational_compiler.rewrite import available

    from auto_optimal_control.problem import OptimalControlProblem
    p_mat = double_integrator_min_energy()
    duration, a, b = p_mat.params
    graph = hvc.Graph()
    start = graph.outlined(graph.from_sympy(a * b + a * duration - sp.sin(a) * b + sp.sin(a) * duration),
                           {str(s): s for s in (a, b, duration)})
    q = OptimalControlProblem(
        name="double_integrator_min_energy_factored_start", time=p_mat.time, states=p_mat.states,
        controls=p_mat.controls, params=p_mat.params, dynamics=p_mat.dynamics, running_cost=p_mat.running_cost,
        initial_state=[start, b], final_state=dict.fromkeys(p_mat.states, 0), final_time=duration)
    q.graph = graph
    pmp = derive(q)
    plain = build_kernels(pmp, cache_dir=kernel_cache, rewrite=None)
    rewritten = build_kernels(pmp, cache_dir=kernel_cache)
    if available():
        assert rewritten.path != plain.path and rewritten.source != plain.source
    rng = np.random.default_rng(5)
    for _ in range(10):
        p = rng.uniform(-2.0, 2.0, 3)
        assert rewritten.initial_state(p) == pytest.approx(plain.initial_state(p), rel=1e-12, abs=1e-13)
        for x, y in zip(rewritten.start_gradients(p), plain.start_gradients(p), strict=True):
            assert np.asarray(x) == pytest.approx(np.asarray(y), rel=1e-12, abs=1e-13)
