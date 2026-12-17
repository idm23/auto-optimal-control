"""Robot arms: two links with torque limits, and six joints."""

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from literature.results import Result, objective, solve_details
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.problem import Box, OptimalControlProblem
from auto_optimal_control.robot import GRAVITY, SIX_JOINT_LINKS, joint_torques

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.homotopy import HomotopyResult

# =============================================================================
# COPS robot arm, minimum time
# =============================================================================

def robot_arm_problem() -> OptimalControlProblem:
    """COPS #8: L rho'' = u_rho, I_theta theta'' = u_theta, I_phi phi'' = u_phi, |u| <= 1.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    rho, th, ph, wr, wt, wp = sp.symbols("rho theta phi rho_d theta_d phi_d", real=True)
    ur, ut, up = sp.symbols("u_rho u_theta u_phi", real=True)
    ell = sp.Symbol("L", positive=True)
    i_phi = ((ell - rho) ** 3 + rho ** 3) / 3
    i_theta = i_phi * sp.sin(ph) ** 2
    return OptimalControlProblem(
        name="robot_arm", time=t, states=[rho, th, ph, wr, wt, wp], controls=[ur, ut, up],
        params=[ell], dynamics=[wr, wt, wp, ur / ell, ut / i_theta, up / i_phi], running_cost=1,
        initial_state=[sp.Rational(9, 2), 0, sp.pi / 4, 0, 0, 0],
        final_state={rho: sp.Rational(9, 2), th: 2 * sp.pi / 3, ph: sp.pi / 4,
                     wr: 0, wt: 0, wp: 0},
        control_sets=[Box(ur, -1, 1), Box(ut, -1, 1), Box(up, -1, 1)])


def run_robot_arm(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """The minimum-time robot arm of COPS, against its published time.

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
    start = time.perf_counter()
    r = Homotopy(robot_arm_problem(), cache_dir=cache_dir).solve(
        [5.0], lambda rng: rng.uniform(-1, 1, 6) * 10 ** rng.uniform(-1, 1, 6), (5.0, 15.0),
        n_tries=300, seed=seed)
    assert isinstance(r, HomotopySuccess), r.message
    k, sol = r.shooting.kernels, r.solution
    assert sol is not None
    rf = k.propagate(sol.t0, sol.z0, sol.tf, r.params)
    return [Result("robot_arm", "t_f", sol.tf, 9.1409,
                   "COPS robot arm; GAMS NOA / PROPT (nh = 800 discretization)", 2e-5,
                   time.perf_counter() - start,
                   {**solve_details(r), "switches": np.round(rf.switch_times, 6).tolist(),
                    "switching control": [("u_rho", "u_theta", "u_phi")[i]
                                          for i in rf.switch_index]})]


ARM_CASES = ((20.0, 7.0, "one after another"), (17.0, 6.5, "overlapping"),
             (15.0, 7.0, "nested"))


def simulate_two_link_arm(
    r: "HomotopyResult", params: Sequence[float],
) -> tuple[float, NDArray[np.float64], float, float]:
    """The cost and the final state of the arm under the extremal's jerk, simulated
    with SciPy apart from the package; and the peak torques along it.

    Parameters
    ----------
    r : HomotopyResult
        The solve's result.
    params : Sequence[float]
        Parameter values.

    Returns
    -------
    tuple[float, NDArray[np.float64], float, float]
        The cost, the final state and the two peak torques.
    """
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d

    assert isinstance(r, HomotopySuccess), r.message
    tr = r.shooting.trajectory(r.solution.v, n_points=20001)
    t, u = tr.t, tr.u
    keep = np.concatenate([[True], np.diff(t) > 0])
    jerk = interp1d(t[keep], u[keep], axis=0)
    duration = params[4]
    sol = solve_ivp(lambda s, x: np.concatenate([x[2:6], jerk(min(s, t[-1]))]), (0, duration),
                    np.zeros(6), rtol=1e-10, atol=1e-12, max_step=1e-3)
    m1, m2, l1, l2 = params[:4]
    q2, w1, w2, a1, a2 = tr.z[:, 1:6].T
    tau1, tau2 = examples.two_link_arm_torques(m1, m2, l1, l2, q2, w1, w2, a1, a2)
    cost = float(np.trapezoid(0.5 * (u[keep] ** 2).sum(axis=1), t[keep]))
    return cost, sol.y[:, -1], float(np.abs(tau1).max()), float(np.abs(tau2).max())


def run_two_link_arm(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Minimum jerk on a two-link arm with torque limits: arcs in sequence, overlapping and nested.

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
    h = Homotopy(examples.two_link_arm(), cache_dir=cache_dir)
    base = list(examples.TWO_LINK_ARM_PARAMS)
    for t1, t2, how in ARM_CASES:
        start = time.perf_counter()
        p = [*base, t1, t2]
        r = h.solve(p, ([-200] * 6, [200] * 6), seed=seed)
        seconds = time.perf_counter() - start
        cost, xf, tau1, tau2 = simulate_two_link_arm(r, p)
        details = {**solve_details(r), "max |tau1|": tau1, "max |tau2|": tau2,
                   "final state error": float(np.abs(xf - [p[5], p[6], 0, 0, 0, 0]).max())}
        rows.append(Result("two_link_arm", f"J (tau <= {t1}/{t2}, {how})", objective(r), cost,
                           "independent SciPy simulation of the arm under this jerk", 1e-5,
                           seconds, details))
    return rows


ARM_MIN_TIME_CASES = ((2.2, 2.0, "joint 1 limited"), (2.5, 0.6, "joint 2 limited"),
                      (1.5, 0.4, "both, overlapping"))
ARM_MIN_TIME_BASE = [1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0]   # m1, m2, l1, l2, q1f, q2f, j_max
ARM_MIN_TIME_WEIGHT = 1e-2                               # the default SecondaryCost weight


def simulate_two_link_arm_min_time(
    r: "HomotopyResult", params: Sequence[float], weight: float = ARM_MIN_TIME_WEIGHT,
) -> tuple[np.float64, NDArray[np.float64], float, float, float]:
    """``t_f + w int (j / j_max)^2 / 2`` and the final state under the extremal's jerk,
    simulated with SciPy apart from the package; the peak torques and jerk along it.

    Parameters
    ----------
    r : HomotopyResult
        The solve's result.
    params : Sequence[float]
        Parameter values.
    weight : float, default ARM_MIN_TIME_WEIGHT
        The jerk cost's weight ``w``.

    Returns
    -------
    tuple[np.float64, NDArray[np.float64], float, float, float]
        The cost, the final state, the two peak torques and the peak jerk.
    """
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d

    assert isinstance(r, HomotopySuccess), r.message
    tr = r.shooting.trajectory(r.solution.v, n_points=20001)
    t, u = tr.t, tr.u
    keep = np.concatenate([[True], np.diff(t) > 0])
    jerk = interp1d(t[keep], u[keep], axis=0)
    tf, jmax = t[-1], params[6]
    sol = solve_ivp(lambda s, x: np.concatenate([x[2:6], jerk(min(s, tf))]), (0, tf),
                    np.zeros(6), rtol=1e-10, atol=1e-12, max_step=1e-3)
    m1, m2, l1, l2 = params[:4]
    q2, w1, w2, a1, a2 = tr.z[:, 1:6].T
    tau1, tau2 = examples.two_link_arm_torques(m1, m2, l1, l2, q2, w1, w2, a1, a2)
    cost = tf + weight * float(np.trapezoid(0.5 * ((u[keep] / jmax) ** 2).sum(axis=1), t[keep]))
    return (cost, sol.y[:, -1], float(np.abs(tau1).max()), float(np.abs(tau2).max()),
            float(np.abs(u).max()))


def run_two_link_arm_min_time(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """The arm in minimum time with bounded jerks and torque limits: degenerate as
    stated, so the default policy adds the secondary cost ``w int (j / j_max)^2 / 2``.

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
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=cache_dir)
    for t1, t2, how in ARM_MIN_TIME_CASES:
        start = time.perf_counter()
        p = [*ARM_MIN_TIME_BASE, t1, t2]
        r = h.solve(p, ([-3] * 6, [3] * 6), (1.0, 20.0), seed=seed)
        seconds = time.perf_counter() - start
        cost, xf, tau1, tau2, jerk = simulate_two_link_arm_min_time(r, p)
        assert isinstance(r, HomotopySuccess), r.message
        details = {**solve_details(r), "t_f": r.solution.tf, "max |tau1|": tau1,
                   "max |tau2|": tau2, "max |j|": jerk,
                   "final state error": float(np.abs(xf - [p[4], p[5], 0, 0, 0, 0]).max())}
        rows.append(Result("two_link_arm_min_time", f"t_f + w int j^2 (tau <= {t1}/{t2}, {how})",
                           r.objective, cost,
                           "independent SciPy simulation of the arm under this jerk", 1e-6,
                           seconds, details))
    return rows


SIX_JOINT_MOVE = (1.0, [1.0, -1.0, 0.8, 1.0, -0.8, 1.0])          # T, qf (from q = 0)
SIX_JOINT_CASES = ((0.8, 0.8, 0.8, 1.5, 1.5, 1.5, "three joints limited"),
                   (0.9, 0.9, 0.9, 0.9, 0.9, 0.9, "all six limited"))


def _six_joint_torques() -> Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
]:
    q, w, a = (sp.symbols(f"{s}1:7", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, GRAVITY), "numpy")

    def torques(
        q_mat: NDArray[np.float64], w_mat: NDArray[np.float64], a_mat: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return np.array([np.broadcast_to(np.asarray(v, dtype=float), q_mat.shape[:1])
                         for v in f(q_mat.T, w_mat.T, a_mat.T)]).T
    return torques


def run_six_joint_arm(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Six joints under gravity, minimum jerk. With loose limits the joints follow
    independent quintics, in closed form. With tight ones, each limit a fraction of the way
    from the larger end-point torque to the peak of that motion, the reference is an
    independent replay of the jerk: integrated with SciPy, torques from the recursion.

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
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d

    duration, qf = SIX_JOINT_MOVE
    qf = np.array(qf)
    torques = _six_joint_torques()
    s = np.linspace(0, 1, 801)[:, None]
    tau = torques(qf * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5),
                  qf * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / duration,
                  qf * (60 * s - 180 * s ** 2 + 120 * s ** 3) / duration ** 2)
    peak = np.abs(tau).max(axis=0)
    ends = np.maximum(np.abs(tau[0]), np.abs(tau[-1]))
    h = Homotopy(examples.six_joint_arm(), cache_dir=cache_dir)
    box = ([-50] * 18, [50] * 18)
    rows = []

    start = time.perf_counter()
    r = h.solve([duration, *np.zeros(6), *qf, *(1.5 * peak)], box, seed=seed)
    rows.append(Result("six_joint_arm", "J (limits loose: six quintics)", objective(r),
                       360.0 * float(qf @ qf) / duration ** 5, "closed form (minimum-jerk quintics)",
                       1e-10, time.perf_counter() - start, solve_details(r)))

    for *fractions, how in SIX_JOINT_CASES:
        start = time.perf_counter()
        limits = ends + (peak - ends) * np.array(fractions)
        r = h.solve([duration, *np.zeros(6), *qf, *limits], box, seed=seed)
        seconds = time.perf_counter() - start
        assert isinstance(r, HomotopySuccess), r.message
        tr = r.shooting.trajectory(r.solution.v, n_points=40001)
        t, u = tr.t, tr.u
        keep = np.concatenate([[True], np.diff(t) > 0])
        jerk = interp1d(t[keep], u[keep], axis=0)
        sol = solve_ivp(lambda ti, x, jerk=jerk, t=t: np.concatenate([x[6:], jerk(min(ti, t[-1]))]), (0, t[-1]),
                        np.zeros(18), rtol=1e-10, atol=1e-12, max_step=1e-3,
                        t_eval=np.linspace(0, t[-1], 4001))
        over = np.abs(torques(sol.y[:6].T, sol.y[6:12].T, sol.y[12:].T)) - limits
        cost = float(np.trapezoid(0.5 * (u[keep] ** 2).sum(axis=1), t[keep]))
        details = {**solve_details(r), "final state error":
                   float(np.abs(sol.y[:, -1] - np.concatenate([qf, np.zeros(12)])).max()),
                   "largest torque over its limit": float(over.max())}
        rows.append(Result("six_joint_arm", f"J ({how})", objective(r), cost,
                           "independent SciPy replay of the arm under this jerk", 1e-6, seconds,
                           details))
    return rows


SIX_JOINT_MIN_TIME_GOAL = [1.0, -0.9, 0.8, 1.1, -0.7, 0.6]
SIX_JOINT_JERK = 30.0
SIX_JOINT_WEIGHT = 1e-2
SIX_JOINT_MIN_TIME_FRACTIONS = (0.95, 0.9)


def run_six_joint_arm_min_time(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Six joints in minimum time with bounded jerks: degenerate as stated, so the default
    policy adds a small jerk cost. Without active limits the slowest joint's time is close to
    the closed form. With tight ones the reference is an independent replay of the jerk.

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
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d

    qf = np.array(SIX_JOINT_MIN_TIME_GOAL)
    jerk_ = SIX_JOINT_JERK
    torques = _six_joint_torques()
    h = Homotopy(examples.six_joint_arm_min_time(), cache_dir=cache_dir)
    base = [*np.zeros(6), *qf, *([jerk_] * 6)]
    box, times = ([-0.5] * 18, [0.5] * 18), (0.3, 5.0)
    rows = []

    start = time.perf_counter()
    r = h.solve([*base, *([1e4] * 6)], box, times, seed=seed)
    assert isinstance(r, HomotopySuccess), r.message
    rows.append(Result("six_joint_arm_min_time", "t_f (limits loose: the slowest joint alone)",
                       r.solution.tf, (32 * float(np.abs(qf).max()) / jerk_) ** (1 / 3),
                       "closed form, without the small jerk cost", 1e-4,
                       time.perf_counter() - start, solve_details(r)))
    assert isinstance(r, HomotopySuccess), r.message
    tr = r.shooting.trajectory(r.solution.v, n_points=4001)
    tau = torques(tr.z[:, :6], tr.z[:, 6:12], tr.z[:, 12:18])
    peak = np.abs(tau).max(axis=0)
    ends = 1.001 * np.maximum(np.abs(tau[0]), np.abs(tau[-1]))

    for fraction in SIX_JOINT_MIN_TIME_FRACTIONS:
        start = time.perf_counter()
        limits = ends + fraction * (peak - ends).clip(0)
        r = h.solve([*base, *limits], box, times, seed=seed)
        seconds = time.perf_counter() - start
        assert isinstance(r, HomotopySuccess), r.message
        tr = r.shooting.trajectory(r.solution.v, n_points=40001)
        t, u = tr.t, tr.u
        keep = np.concatenate([[True], np.diff(t) > 0])
        jerk = interp1d(t[keep], u[keep], axis=0)
        sol = solve_ivp(lambda ti, x, jerk=jerk, t=t: np.concatenate([x[6:], jerk(min(ti, t[-1]))]), (0, t[-1]),
                        np.zeros(18), rtol=1e-10, atol=1e-12, max_step=1e-3,
                        t_eval=np.linspace(0, t[-1], 4001))
        over = np.abs(torques(sol.y[:6].T, sol.y[6:12].T, sol.y[12:].T)) - limits
        cost = t[-1] + SIX_JOINT_WEIGHT * float(np.trapezoid(
            0.5 * ((u[keep] / jerk_) ** 2).sum(axis=1), t[keep]))
        details = {**solve_details(r), "t_f": r.solution.tf, "max |j|": float(np.abs(u).max()),
                   "final state error":
                   float(np.abs(sol.y[:, -1] - np.concatenate([qf, np.zeros(12)])).max()),
                   "largest torque over its limit": float(over.max())}
        rows.append(Result("six_joint_arm_min_time",
                           f"t_f + w int j^2 (all six limits at {fraction:.0%})", r.objective, cost,
                           "independent SciPy replay of the arm under this jerk", 1e-6, seconds,
                           details))
    return rows
