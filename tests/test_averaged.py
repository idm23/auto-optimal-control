"""The averaged transfer (lemma AV of docs/notes/lemma_register.md): the time weight and
the true longitude (A1, A2), the mean longitude's partials (A3), the coasting rates
against Kozai's J2 secular rates, a constant thrust against the time average of Gauss's
equations, the control law node by node (A4), a force model's average against the
problem's own J2, and the warm start's draws."""

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from analytical_astro_prop import EARTH, CanonicalUnits
from numpy.typing import NDArray

from auto_optimal_control.averaged import averaged_transfer, mean_from_true, mean_longitude_partials, true_longitude
from auto_optimal_control.averaged import warm_start as averaged_warm_start
from auto_optimal_control.pontryagin import derive

if TYPE_CHECKING:
    from pathlib import Path

    from hybrid_variational_compiler.graph import Graph, Numeric

    from auto_optimal_control.problem import OptimalControlProblem

logger = logging.getLogger(__name__)

J2 = EARTH.J[2]
STATE = {"p": 1.08, "f": 0.03, "g": -0.02, "h": 0.4, "k": 0.15, "lam": 0.7, "m": 0.9}


def test_true_longitude_and_its_derivative() -> None:
    """A1, A2: L(K) inverts the mean longitude at the true one, and dL/dK = beta / D."""
    k, f, g = sp.symbols("K f g", real=True)
    ell = true_longitude(k, f, g)
    d_l = sp.lambdify((k, f, g), sp.diff(ell, k))
    lf = sp.lambdify((k, f, g), ell)
    for kv, fv, gv in [(0.3, 0.1, -0.2), (2.9, -0.4, 0.3), (-2.0, 0.02, 0.01)]:
        lam_at_k = kv - fv * math.sin(kv) + gv * math.cos(kv)
        assert np.angle(np.exp(1j * (mean_from_true(fv, gv, lf(kv, fv, gv)) - lam_at_k))) == pytest.approx(0, abs=1e-14)
        d = 1 - fv * math.cos(kv) - gv * math.sin(kv)
        assert d_l(kv, fv, gv) == pytest.approx(math.sqrt(1 - fv ** 2 - gv ** 2) / d, rel=1e-13)


def test_mean_longitude_partials() -> None:
    """A3: the partials at fixed true longitude against the closed form lam(f, g, L)
    differentiated."""
    k, f, g, ls = sp.symbols("K f g L", real=True)
    es, ec = f * sp.sin(ls) - g * sp.cos(ls), f * sp.cos(ls) + g * sp.sin(ls)
    kl = ls - 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) + ec))
    lam = kl - f * sp.sin(kl) + g * sp.cos(kl)
    want = sp.lambdify((ls, f, g), [sp.diff(lam, x) for x in (ls, f, g)])
    got = sp.lambdify((k, f, g), list(mean_longitude_partials(k, f, g)))
    lk = sp.lambdify((k, f, g), true_longitude(k, f, g))
    for kv, fv, gv in [(0.3, 0.1, -0.2), (2.9, -0.4, 0.3), (-2.0, 0.02, 0.01)]:
        assert got(kv, fv, gv) == pytest.approx(want(lk(kv, fv, gv), fv, gv), rel=1e-12)


def _rates(problem: "OptimalControlProblem", values: Mapping[str, float]) -> NDArray[np.float64]:
    """The problem's dynamics at ``values`` (states, controls and params by name),
    recorded back on its graph."""
    graph = problem.graph
    assert graph is not None
    return np.array(graph.evaluate([graph.from_sympy(e) for e in problem.dynamics], values), dtype=float)


def _on_graph(g: "Graph", exprs: Sequence[sp.Expr], values: Mapping[str, float]) -> NDArray[np.float64]:
    return np.array(g.evaluate([g.from_sympy(sp.sympify(e)) for e in exprs], values), dtype=float)


def _params(duration: float) -> dict[str, float]:
    return {"T_max": duration, "c": 1.0, "J_2": J2}


def test_coasting_rates_are_kozais() -> None:
    """No thrust: the mean elements' rates are the first-order secular rates of J2."""
    prob = averaged_transfer(objective="time", nodes=24)
    vals = {**STATE, **_params(0.0), "t": 0.0}
    for j in range(24):
        vals.update({f"u_r_{j}": 1.0, f"u_t_{j}": 0.0, f"u_n_{j}": 0.0})
    r = _rates(prob, vals)
    p, f, g, h, k = (STATE[x] for x in "pfghk")
    e2, s2 = f * f + g * g, h * h + k * k
    a = p / (1 - e2)
    n = math.sqrt(1 / a ** 3)
    i = 2 * math.atan(math.sqrt(s2))
    kk = n * J2 / p ** 2
    draan, dargp = -1.5 * kk * math.cos(i), 0.75 * kk * (5 * math.cos(i) ** 2 - 1)
    d_m = 0.75 * kk * math.sqrt(1 - e2) * (3 * math.cos(i) ** 2 - 1)
    w = draan + dargp
    assert r[:6] == pytest.approx([0.0, -g * w, f * w, -k * draan, h * draan, n + d_m + w], rel=1e-9, abs=1e-14)


def test_a_constant_thrust_is_the_time_average_of_gauss() -> None:
    """A fixed RTN thrust at every node: the averaged slow rates are the time average of
    Gauss's equations over the orbit, by a fine quadrature in the true longitude."""
    from analytical_astro_prop import equinoctial
    from analytical_astro_prop.forces import Gravity
    duration, u = 1e-3, np.array([0.3, 0.9, -0.3]) / np.linalg.norm([0.3, 0.9, -0.3])
    prob = averaged_transfer(objective="time", zonal_degree=1, nodes=24)
    vals = {**STATE, "T_max": duration, "c": 1.0, "t": 0.0}
    for j in range(24):
        vals.update({f"u_r_{j}": u[0], f"u_t_{j}": u[1], f"u_n_{j}": u[2]})
    got = _rates(prob, vals)
    els = sp.symbols("p f g h k L", real=True)
    osc = sp.lambdify(els, equinoctial(Gravity(1), els, [duration / STATE["m"] * ui for ui in u]))
    p, f, g, h, k = (STATE[x] for x in "pfghk")
    ls = np.linspace(0, 2 * np.pi, 4001)[:-1]
    q = 1 + f * np.cos(ls) + g * np.sin(ls)
    dt = 1 / q ** 2                                         # dt/dL up to a constant
    rates = np.array([np.broadcast_to(np.asarray(r, float), ls.shape) for r in osc(p, f, g, h, k, ls)])
    want = (rates[:5] * dt).sum(axis=1) / dt.sum()
    assert got[:5] == pytest.approx(want, rel=1e-10, abs=1e-15)


def test_the_control_law_is_the_osculating_one_at_each_node() -> None:
    """A4: each node's direction minimizes its own term, -b_j / |b_j|."""
    prob = averaged_transfer(objective="time", zonal_degree=1, nodes=3)
    sysm = derive(prob)
    graph = prob.graph
    assert graph is not None
    vals = {**{s.name: v for s, v in zip(sysm.states, STATE.values(), strict=True)},
            **{lam_k.name: 0.1 * (i + 1) * (-1) ** i for i, lam_k in enumerate(sysm.costates)},
            **{s.name: 1.0 for s in sysm.params}, sysm.time.name: 0.0}
    for j in range(3):
        u = [sp.Symbol(f"u_{c}_{j}", real=True) for c in "rtn"]
        b = _on_graph(graph, [sp.diff(sysm.hamiltonian_full, ui) for ui in u], vals)
        law = _on_graph(graph, [sysm.control_law[ui] for ui in u], vals)
        assert law == pytest.approx(-b / np.linalg.norm(b), rel=1e-12)


def test_parameters_match_the_osculating_transfer() -> None:
    """The same parameter vector serves both problems."""
    from auto_optimal_control.orbits import low_thrust_transfer
    for objective in ("time", "fuel"):
        a = averaged_transfer(objective=objective, nodes=2, free_node=True)
        b = low_thrust_transfer(objective=objective, free_node=True)
        assert [str(s) for s in a.params] == [str(s) for s in b.params]
    with pytest.raises(ValueError):
        averaged_transfer(objective="energy")
    assert CanonicalUnits.of(EARTH).length == EARTH.radius


def test_a_perturbation_averages_as_the_problems_own_j2() -> None:
    """analytical-astro-prop's J2 as a force model (orbit_forces.perturbation), averaged
    with each node at its own time, gives the averaged problem's own J2 rates at w = 1;
    each node's wrapped time is a kink."""
    from analytical_astro_prop.forces import Gravity, SympyForce

    from auto_optimal_control import orbit_forces
    units = CanonicalUnits.of(EARTH)
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: J2})
    pert = orbit_forces.perturbation([SympyForce(lambda t, r, v: j2.perturbation(r))], None, 0.0, units,
                                     name="test_avg_j2")
    own = averaged_transfer(objective="time", nodes=6)
    forced = averaged_transfer(objective="time", zonal_degree=1, perturbation=pert, nodes=6)
    assert len(forced.kinks) == 6 and not own.kinks
    u = np.array([0.2, 0.9, -0.4]) / np.linalg.norm([0.2, 0.9, -0.4])
    vals = {**STATE, "T_max": 1e-3, "c": 1.0, "J_2": J2, "w": 1.0, "t": 3.0}
    for j in range(6):
        vals.update({f"u_r_{j}": u[0], f"u_t_{j}": u[1], f"u_n_{j}": u[2]})
    assert _rates(forced, vals) == pytest.approx(_rates(own, vals), rel=1e-11, abs=1e-15)


def test_the_warm_start_draws_the_averaged_answer_first() -> None:
    from auto_optimal_control.homotopy import HomotopyResult
    from auto_optimal_control.shooting import ShootingSolution
    lam0 = np.arange(1.0, 8.0)
    solution = ShootingSolution(v=lam0, x0=np.zeros(7), lam0=lam0, nu=np.zeros(0), t0=0.0, tf=42.0,
                                residual_norm=0.0, success=True, nfev=0)
    result = HomotopyResult(solution=solution, shooting=None, arcs=(), exact=False,
                            objective=float("nan"), params=None)
    costates, final_time = averaged_warm_start(result, spread=0.1)
    rng = np.random.default_rng(0)
    assert costates(rng) == pytest.approx(np.arange(1.0, 8.0)) and final_time(rng) == 42.0
    later = costates(rng)
    assert later != pytest.approx(np.arange(1.0, 8.0)) and later == pytest.approx(np.arange(1.0, 8.0), rel=0.6)


@pytest.mark.parametrize("ecc", [0.001, 0.05])
def test_mean_elements_are_the_osculating_flights_window_mean(ecc: float) -> None:
    """A5: x - eta(x) against the mean of the osculating elements over the revolution
    centred on now, flown under J2 (first order: what is left is J2 squared, against a
    short-period swing of J2 itself)."""
    from analytical_astro_prop import equinoctial
    from analytical_astro_prop.forces import Gravity
    from scipy.integrate import solve_ivp

    from auto_optimal_control.averaged import mean_elements
    els = sp.symbols("p f g h k L", real=True)
    t = sp.Symbol("t", real=True)
    mean = mean_elements(els, t, nodes=24)
    from hybrid_variational_compiler import Outlined
    graph = next(iter(mean[0].atoms(Outlined))).graph
    rates = sp.lambdify(els, equinoctial(Gravity(1, 1, {2: J2}), els))
    a = 1.08
    x = np.array([a * (1 - ecc ** 2), ecc * math.cos(0.7), ecc * math.sin(0.7), 0.42, 0.13, 1.1])
    period = 2 * math.pi * a ** 1.5
    ts = np.linspace(-period / 2, period / 2, 801)
    def rhs(_: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array(rates(*y), dtype=float)
    fwd = solve_ivp(rhs, (0, period / 2), x, t_eval=ts[ts >= 0], rtol=1e-12, atol=1e-13).y
    back = solve_ivp(rhs, (0, -period / 2), x, t_eval=ts[ts <= 0][::-1], rtol=1e-12, atol=1e-13).y[:, ::-1]
    flight = np.hstack([back[:, :-1], fwd])
    # the mean over the window by the trapezoid rule on evenly spaced times
    window = (flight[:5, :-1].sum(axis=1) + flight[:5, 1:].sum(axis=1)) / 2 / (len(ts) - 1)
    inputs = {**dict(zip("pfghk", x[:5], strict=True)), "L": x[5], "t": 0.0, "J_2": J2}
    got = np.array(graph.evaluate([graph.from_sympy(e) for e in mean], inputs), dtype=float)
    swing = np.ptp(flight[:5], axis=1)
    assert np.all(swing > 1e-5)
    logger.info('%s %s %s %s', 'error / swing', np.abs(got - window) / swing, 'moved / swing',
                np.abs(x[:5] - window) / swing)
    assert np.all(np.abs(got - window) < 2e-3 * swing + 1e-9)
    assert np.abs(x[:5] - window).max() > 1e-4               # the map moved the elements


def test_a_mean_target_constrains_the_mean_elements() -> None:
    """target="mean": the terminal constraints are the mean elements (A5) less the target's,
    the node's as the mean inclination's; the problem derives."""
    from auto_optimal_control.averaged import mean_elements
    from auto_optimal_control.orbits import low_thrust_transfer
    prob = low_thrust_transfer(objective="time", free_node=True, target="mean")
    assert prob.name.endswith("_mean_target_free_node")
    assert len(prob.terminal_constraints) == 4
    p, f, g, h, k, ell, m = prob.states
    want = mean_elements((p, f, g, h, k, ell), prob.time, m)
    from hybrid_variational_compiler import Outlined

    def evaluate(exprs: Sequence[sp.Expr], vals: Mapping[str, float]) -> "list[Numeric]":
        graph = next(iter(sp.Add(*exprs).atoms(Outlined))).graph
        return graph.evaluate([graph.from_sympy(e) for e in exprs], vals)
    vals = {"p": 1.08, "f": 0.01, "g": -0.02, "h": 0.4, "k": 0.1, "L": 2.0, "t": 0.0, "m": 1.0, "J_2": J2,
            "p_f": 1.07, "f_f": 0.0, "g_f": 0.0, "h_f": 0.45, "k_f": 0.0}
    got = evaluate(prob.terminal_constraints, vals)
    mean = evaluate(want, vals)
    assert got == pytest.approx([mean[0] - 1.07, mean[1], mean[2], mean[3] ** 2 + mean[4] ** 2 - 0.45 ** 2],
                                rel=1e-13, abs=1e-15)
    derive(prob)
    with pytest.raises(ValueError):
        low_thrust_transfer(target="apoapsis")


def test_a_zonal_mean_target_holds_still_under_a_continuation(kernel_cache: "Path") -> None:
    """target="zonal_mean": J2's mean (A5) with its own Jbar_2, last among the params; with
    J_2 handed to a perturbation (J_2 = 0, w = 1) it is the mean target of J_2 alone. It
    goes on the perturbation's graph: the kernels build."""
    from analytical_astro_prop.forces import Gravity, SympyForce
    from hybrid_variational_compiler import Outlined

    from auto_optimal_control import orbit_forces
    from auto_optimal_control.build import build_kernels
    from auto_optimal_control.orbits import low_thrust_transfer
    rough = low_thrust_transfer(objective="time", free_node=True, target="mean")
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: J2})
    pert = orbit_forces.perturbation([SympyForce(lambda t, r, v: j2.perturbation(r))], None, 0.0,
                                     CanonicalUnits.of(EARTH), name="test_zmean_j2")
    prob = low_thrust_transfer(objective="time", free_node=True, target="zonal_mean", perturbation=pert)
    assert "_zonal_mean_target" in prob.name
    assert [str(s) for s in prob.params[-2:]] == ["w", "Jbar_2"]

    def evaluate(exprs: Sequence[sp.Expr], vals: Mapping[str, float]) -> "list[Numeric]":
        graph = next(iter(sp.Add(*exprs).atoms(Outlined))).graph
        return graph.evaluate([graph.from_sympy(e) for e in exprs], vals)
    vals = {"p": 1.08, "f": 0.01, "g": -0.02, "h": 0.4, "k": 0.1, "L": 2.0, "t": 0.3, "m": 0.9,
            "p_f": 1.07, "f_f": 0.0, "g_f": 0.0, "h_f": 0.45, "k_f": 0.0}
    got = evaluate(prob.terminal_constraints, {**vals, "J_2": 0.0, "w": 1.0, "Jbar_2": J2})
    assert got == pytest.approx(evaluate(rough.terminal_constraints, {**vals, "J_2": J2}), rel=1e-13, abs=1e-15)
    build_kernels(derive(prob), cache_dir=kernel_cache)


def test_a_mean_start_is_the_starts_mean_elements() -> None:
    """start="mean": the averaged transfer starts from x0 - eta(x0) (A5), on its own graph."""
    from hybrid_variational_compiler import Outlined

    from auto_optimal_control.averaged import averaged_transfer, mean_elements
    prob = averaged_transfer(objective="time", free_node=True, nodes=8, start="mean")
    assert "_mean_start" in prob.name
    x0 = sp.symbols("p_0 f_0 g_0 h_0 k_0 L_0", real=True)
    want = mean_elements(x0, 0, nodes=24)
    vals = {"p_0": 1.06, "f_0": 0.003, "g_0": -0.001, "h_0": 0.44, "k_0": 0.02, "L_0": 0.8, "J_2": J2}

    def evaluate(exprs: Sequence[sp.Expr]) -> "list[Numeric]":
        graph = next(iter(sp.Add(*exprs).atoms(Outlined))).graph
        return graph.evaluate([graph.from_sympy(e) for e in exprs], vals)
    got = evaluate([prob.initial_state[s] for s in prob.states[:5]])
    assert got == pytest.approx(evaluate(want), rel=1e-13, abs=1e-15)
    assert np.abs(np.array(got) - [vals[s] for s in ("p_0", "f_0", "g_0", "h_0", "k_0")]).max() > 1e-5
    derive(prob)
