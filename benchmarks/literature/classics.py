"""Textbook problems: the brachistochrone, the cart-pole and Goddard's rocket."""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from literature.results import Result, objective, solve_details
from numpy.typing import NDArray
from scipy.optimize import root_scalar

from auto_optimal_control import examples
from auto_optimal_control.build import Kernels
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector
from auto_optimal_control.shooting import MultiArcShooting

if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# Brachistochrone
# =============================================================================

def brachistochrone_problem() -> OptimalControlProblem:
    """Minimum time to slide from rest at the origin to (x_f, y_f); y points down.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    x, y, v, ax, ay = sp.symbols("x y v a_x a_y", real=True)
    g, xf, yf = sp.symbols("g x_f y_f", positive=True)
    return OptimalControlProblem(
        name="brachistochrone", time=t, states=[x, y, v], controls=[ax, ay], params=[g, xf, yf],
        dynamics=[v * ax, v * ay, g * ay], running_cost=1, initial_state=[0, 0, 0],
        final_state={x: xf, y: yf}, control_sets=[UnitVector([ax, ay])])


def brachistochrone_exact(g: float, xf: float, yf: float) -> float:
    """Cycloid x = R (phi - sin phi), y = R (1 - cos phi); t_f = phi_f sqrt(R / g).

    Parameters
    ----------
    g : float
        Acceleration of gravity.
    xf : float
        Horizontal distance.
    yf : float
        Depth.

    Returns
    -------
    float
        The minimum time.
    """
    phi = root_scalar(lambda f: (f - np.sin(f)) / (1 - np.cos(f)) - xf / yf,
                      bracket=(1e-6, 2 * np.pi - 1e-6), method="brentq").root
    radius = yf / (1 - np.cos(phi))
    return float(phi * np.sqrt(radius / g))


def run_brachistochrone(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """The brachistochrone, against its closed form.

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    seed : int, default 0
        Seed of the random draws.

    Returns
    -------
    list[Result]
        The results.
    """
    rows = []
    rng = np.random.default_rng(seed)
    h = Homotopy(brachistochrone_problem(), cache_dir=cache_dir)
    for g, xf, yf in [(9.81, 1.0, 1.0), (9.81, 2.0, 0.5), (1.0, 1.0, 2.0)]:
        start = time.perf_counter()
        r = h.solve(
            [g, xf, yf], ([-1] * 3, [1] * 3), (0.2, 3.0), n_tries=100, seed=rng)
        assert isinstance(r, HomotopySuccess), r.message
        rows.append(Result("brachistochrone", f"t_f (g={g}, x_f={xf}, y_f={yf})", r.solution.tf,
                           brachistochrone_exact(g, xf, yf), "closed form (cycloid)", 1e-10,
                           time.perf_counter() - start, solve_details(r)))
    return rows


# =============================================================================
# Cart-pole swing-up (Kelly 2017)
# =============================================================================

CART_POLE_PARAMS = [1.0, 0.3, 0.5, 9.81, 20.0, 1.0, 2.0]   # m1, m2, l, g, u_max, d, T


def cart_pole_problem() -> OptimalControlProblem:
    """Kelly (2017) eqs. (6.1)-(6.3): min int u^2, |u| <= 20 N, T = 2 s, d = 1 m.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    q1, q2, w1, w2, u = sp.symbols("q_1 q_2 qd_1 qd_2 u", real=True)
    m1, m2, ell, g, umax, d, thrust = sp.symbols("m_1 m_2 l g u_max d T", positive=True)
    den = m1 + m2 * (1 - sp.cos(q2) ** 2)
    q1dd = (ell * m2 * sp.sin(q2) * w2 ** 2 + u + m2 * g * sp.cos(q2) * sp.sin(q2)) / den
    q2dd = -(ell * m2 * sp.cos(q2) * sp.sin(q2) * w2 ** 2 + u * sp.cos(q2)
             + (m1 + m2) * g * sp.sin(q2)) / (ell * den)
    return OptimalControlProblem(
        name="cart_pole", time=t, states=[q1, q2, w1, w2], controls=[u],
        params=[m1, m2, ell, g, umax, d, thrust], dynamics=[w1, w2, q1dd, q2dd], running_cost=u ** 2,
        initial_state=[0, 0, 0, 0], final_state={q1: d, q2: sp.pi, w1: 0, w2: 0}, final_time=thrust,
        control_sets=[Box(u, -umax, umax)])


def cart_pole_plant(x: NDArray[np.float64], u: float, p: Sequence[float]) -> NDArray[np.float64]:
    """The cart-pole's right-hand side, written apart from the problem's.

    Parameters
    ----------
    x : NDArray[np.float64]
        The state.
    u : float
        The force.
    p : Sequence[float]
        Parameter values.

    Returns
    -------
    NDArray[np.float64]
        The state's rate.
    """
    m1, m2, ell, g = p[:4]
    q2, d2 = x[1], x[3]
    den = m1 + m2 * (1 - np.cos(q2) ** 2)
    return np.array([x[2], d2,
                     (ell * m2 * np.sin(q2) * d2 ** 2 + u + m2 * g * np.cos(q2) * np.sin(q2)) / den,
                     -(ell * m2 * np.cos(q2) * np.sin(q2) * d2 ** 2 + u * np.cos(q2)
                       + (m1 + m2) * g * np.sin(q2)) / (ell * den)])


def cart_pole_direct(
    p: Sequence[float] = CART_POLE_PARAMS, n: int = 40,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Kelly's direct method: Hermite-Simpson collocation from a straight-line guess (SLSQP).

    This is the method behind the published value.

    Parameters
    ----------
    p : Sequence[float], default CART_POLE_PARAMS
        Parameter values.
    n : int, default 40
        Number of intervals.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]
        The times, the states, the controls and the cost.
    """
    from scipy.optimize import minimize

    duration, umax, d = p[6], p[4], p[5]
    h = duration / n

    def split(w: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return w[:4 * (n + 1)].reshape(n + 1, 4), w[4 * (n + 1):]

    def defects(w: NDArray[np.float64]) -> NDArray[np.float64]:
        xs, us = split(w)
        out = []
        for i in range(n):
            fk, fk1 = cart_pole_plant(xs[i], us[i], p), cart_pole_plant(xs[i + 1], us[i + 1], p)
            um = 0.5 * (us[i] + us[i + 1])
            xm = 0.5 * (xs[i] + xs[i + 1]) + h / 8 * (fk - fk1)
            out.append(xs[i + 1] - xs[i] - h / 6 * (fk + 4 * cart_pole_plant(xm, um, p) + fk1))
        out += [xs[0], xs[-1] - [d, np.pi, 0, 0]]
        return np.concatenate(out)

    def cost(w: NDArray[np.float64]) -> float:
        _, us = split(w)
        um = 0.5 * (us[:-1] + us[1:])
        return h / 6 * float(np.sum(us[:-1] ** 2 + 4 * um ** 2 + us[1:] ** 2))

    t = np.linspace(0, duration, n + 1)
    w0 = np.concatenate([np.stack([d * t / duration, np.pi * t / duration, 0 * t, 0 * t], 1).ravel(),
                         np.zeros(n + 1)])
    bounds = [(-2, 2), (None, None), (None, None), (None, None)] * (n + 1) + [(-umax, umax)] * (n + 1)
    res = minimize(cost, w0, method="SLSQP", constraints={"type": "eq", "fun": defects},
                   bounds=bounds, options={"maxiter": 500, "ftol": 1e-12})
    xs, us = split(res.x)
    return t, xs, us, cost(res.x)


def run_cart_pole(cache_dir: "Path | None" = None, seed: int = 0, n_random: int = 400) -> list[Result]:
    """Random costate draws, each solved to its extremal; the cheapest is checked by an
    independent simulation. Kelly's direct method is run only for comparison: from his
    straight-line guess it converges to the published, more expensive local minimum.

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    seed : int, default 0
        Seed of the random draws.
    n_random : int, default 400
        Number of random draws.

    Returns
    -------
    list[Result]
        The results.
    """
    start = time.perf_counter()
    p = CART_POLE_PARAMS
    h = Homotopy(cart_pole_problem(), cache_dir=cache_dir)
    rng = np.random.default_rng(seed)
    found = {}
    for _ in range(n_random):
        r = h.solve(p, ([-60] * 4, [60] * 4), n_tries=1, seed=rng)
        if isinstance(r, HomotopySuccess):
            key = round(r.objective, 6)
            hits = found[key][1] + 1 if key in found else 1
            found[key] = (r, hits)
    best = min(found)
    r = found[best][0]
    j_sim, x_end = simulate_cart_pole(r.shooting.kernels, r.solution.lam0, p)
    tr = r.shooting.trajectory(r.solution.v, n_points=2001)
    seconds = time.perf_counter() - start
    _, _, _, j_direct = cart_pole_direct(p)
    return [Result("cart_pole", "J (cheapest extremal found)", objective(r), float(j_sim),
                   "independent SciPy simulation of Kelly's equations under this u(t)", 1e-8,
                   seconds,
                   {"residual": r.solution.residual_norm, "random draws": n_random,
                    "extremals found (J: hits)": {j: found[j][1] for j in sorted(found)},
                    "max |x|": float(np.abs(tr.z[:, 0]).max()),
                    "simulated end-state error": float(np.abs(x_end - [p[5], np.pi, 0, 0]).max()),
                    "published J (Kelly 2017, direct)": 58.80819,
                    "Kelly's direct method here (HS, N = 40), comparison only": float(j_direct)})]


def simulate_cart_pole(
    k: "Kernels", lam0: NDArray[np.float64], p: Sequence[float], n: int = 4001,
) -> tuple[np.float64, NDArray[np.float64]]:
    """Cost and end state of the plant driven by the extremal's control, via SciPy.

    Parameters
    ----------
    k : Kernels
        The compiled kernels.
    lam0 : NDArray[np.float64]
        The initial costates.
    p : Sequence[float]
        Parameter values.
    n : int, default 4001
        Number of samples of the control.

    Returns
    -------
    tuple[np.float64, NDArray[np.float64]]
        The cost and the final state.
    """
    from scipy.integrate import solve_ivp as scipy_ivp
    from scipy.interpolate import CubicSpline

    duration = p[6]
    tr = k.trajectory(0.0, np.concatenate([np.zeros(4), lam0]), duration, p, n_points=n)
    u = CubicSpline(tr.t, tr.u[:, 0])

    def f(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        ut = float(u(t))
        return np.append(cart_pole_plant(y[:4], ut, p), ut ** 2)

    sol = scipy_ivp(f, (0.0, duration), np.zeros(5), method="DOP853", rtol=1e-12, atol=1e-12)
    return sol.y[4, -1], sol.y[:4, -1]


GODDARD_REFERENCE = {"free": (1.01283692, 0.19885626), "q": (1.01271727, 0.20407108)}
GODDARD_SOURCE = "Graichen & Petit (2008), collocation with saturation functions"
GODDARD_COSTATES = ([-6, -0.5, -0.1], [-1, 0, 0.1])
GODDARD_FINAL_TIME = (0.15, 0.3)


def run_goddard(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Full thrust, singular, coast; then with q <= 10: full thrust, the limit ridden, a
    joined singular arc and a coast. Both structures are found, from one costate box.

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    seed : int, default 0
        Seed of the random draws.

    Returns
    -------
    list[Result]
        The results.
    """
    rows = []
    (h_ref, tf_ref), (hq_ref, tfq_ref) = GODDARD_REFERENCE["free"], GODDARD_REFERENCE["q"]
    for q, params, tols in ((False, examples.GODDARD_PARAMS, (1e-8, 1e-7)),
                            (True, examples.GODDARD_Q_PARAMS, (1e-6, 2e-4))):
        start = time.perf_counter()
        r = Homotopy(examples.goddard(q), cache_dir=cache_dir).solve(
            list(params), GODDARD_COSTATES, GODDARD_FINAL_TIME, seed=seed)
        assert isinstance(r, HomotopySuccess), r.message
        assert isinstance(r.shooting, MultiArcShooting)
        d = r.shooting.diagnostics(r.solution.v)
        details = {**solve_details(r), "junctions": [np.round(np.atleast_1d(a[:2] if isinstance(
                       a, tuple) else a), 6).tolist() for a in r.shooting.unpack_arcs(r.solution.v)],
                   "Legendre-Clebsch min": d.singular_legendre[0][0]}
        if q:
            assert isinstance(r, HomotopySuccess), r.message
            details["max q - q_max"] = r.solution.max_violation
            details["mu min"] = d.boundary_mu[0][0]
        seconds = time.perf_counter() - start
        label = ", q <= 10" if q else ""
        refs = (hq_ref, tfq_ref) if q else (h_ref, tf_ref)
        # The reference keeps q strictly inside the limit (saturation functions
        # with a vanishing penalty); the exact extremal climbs 4e-7 higher.
        rows += [Result("goddard", f"h(t_f){label}", -r.objective, refs[0], GODDARD_SOURCE,
                        tols[0], seconds, details),
                 Result("goddard", f"t_f{label}", r.solution.tf, refs[1], GODDARD_SOURCE,
                        tols[1], seconds, details)]
    return rows
