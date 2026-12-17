"""Orbit raising and the Earth-Mars rendezvous."""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from literature.results import Result, solve_details
from numpy.typing import NDArray

from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector

if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# Maximum-radius orbit transfer (Bryson & Ho)
# =============================================================================

ORBIT_PARAMS = [1.0, 0.1405, 1.0, 0.0749, 3.32]      # mu, T, m0, mdot, t_f


def orbit_raising_problem() -> OptimalControlProblem:
    """Polar coordinates; thrust direction (u_1, u_2) is a unit vector; mass m0 - mdot t.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    r = sp.Symbol("r", positive=True)
    th, vr, vt, u1, u2 = sp.symbols("theta v_r v_theta u_1 u_2", real=True)
    mu, thrust, m0, mdot, tf = sp.symbols("mu T m_0 mdot t_f", positive=True)
    a = thrust / (m0 - mdot * t)
    return OptimalControlProblem(
        name="orbit_raising", time=t, states=[r, th, vr, vt], controls=[u1, u2],
        params=[mu, thrust, m0, mdot, tf],
        dynamics=[vr, vt / r, vt ** 2 / r - mu / r ** 2 + a * u1, -vr * vt / r + a * u2],
        terminal_cost=-r, terminal_constraints=[vr, vt - sp.sqrt(mu / r)], final_time=tf,
        initial_state=[1, 0, 0, sp.sqrt(mu)], control_sets=[UnitVector([u1, u2])])


def run_orbit_raising(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """The maximum-radius orbit transfer, against its published radius.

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
    r = Homotopy(orbit_raising_problem(), cache_dir=cache_dir).solve(
        ORBIT_PARAMS, ([-2] * 4, [2] * 4), seed=seed)
    assert isinstance(r, HomotopySuccess), r.message
    k, sol = r.shooting.kernels, r.solution
    assert sol is not None
    rf = k.propagate(sol.t0, sol.z0, sol.tf, r.params)
    return [Result("orbit_raising", "r(t_f)", rf.z[0], 1.5252775945,
                   "YAPSS orbit-raising example (IPOPT); Bryson & Ho 1975 pp. 66-69 give 1.525",
                   1e-6, time.perf_counter() - start, solve_details(r))]


# =============================================================================
# Earth-to-Mars fuel-optimal rendezvous
# =============================================================================

AU, TU = 1.496e8, 3.1536e7                 # km, s (as in arXiv:2409.01490)


@dataclass(frozen=True)
class Rendezvous:
    """An Earth-to-Mars rendezvous in AU and TU, the mass normalized by ``m0`` [kg]."""

    mu: float
    m0: float
    thrust: float                 # T, in AU/TU^2 per unit mass
    exhaust: float                # c, the exhaust speed
    r_earth: NDArray[np.float64]
    v_earth: NDArray[np.float64]
    r_mars: NDArray[np.float64]
    v_mars: NDArray[np.float64]
    tf: float

    def start(self) -> NDArray[np.float64]:
        """The initial state: Earth's position and velocity, unit mass.

        Returns
        -------
        NDArray[np.float64]
            The state.
        """
        return np.concatenate([self.r_earth, self.v_earth, [1.0]])

    def params(self) -> list[float]:
        """The runtime parameters of :func:`earth_mars_problem` (without its ``eps``).

        Returns
        -------
        list[float]
            The values.
        """
        return [self.mu, self.thrust, self.exhaust, self.tf, *self.start(), *self.r_mars, *self.v_mars]


MARS = Rendezvous(
    mu=132712440018.0 * TU ** 2 / AU ** 3,
    m0=1000.0,
    thrust=0.5 / 1000.0 / 1000.0 * TU ** 2 / AU,              # 0.5 N on 1000 kg, in AU/TU^2
    exhaust=2000.0 * 9.80665 / 1000.0 * TU / AU,              # Isp 2000 s
    r_earth=np.array([-140699693.0, -51614428.0, 980.0]) / AU,
    v_earth=np.array([9.774596, -28.07828, 4.337725e-4]) * TU / AU,
    r_mars=np.array([-172682023.0, 176959469.0, 7948912.0]) / AU,
    v_mars=np.array([-16.427384, -14.860506, 9.21486e-2]) * TU / AU,
    tf=348.795 * 86400.0 / TU,
)


def earth_mars_problem(homotopy: bool) -> OptimalControlProblem:
    """The minimum-fuel rendezvous in Cartesian coordinates, the mass normalized by ``m0``.

    The energy-to-fuel term is ``L = (T/c) (delta - eps delta (1 - delta))`` (Bertrand &
    Epenoy): ``eps = 1`` is energy-optimal with a smooth saturated throttle, and
    ``eps -> 0`` fuel-optimal.

    Parameters
    ----------
    homotopy : bool
        Add that term.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    r = sp.symbols("r_x r_y r_z", real=True)
    v = sp.symbols("v_x v_y v_z", real=True)
    m = sp.Symbol("m", positive=True)
    a = sp.symbols("a_x a_y a_z", real=True)
    d = sp.Symbol("delta", real=True)
    mu, thrust, c, tf = sp.symbols("mu T_max c t_f", positive=True)
    x0 = sp.symbols("x0_1:8", real=True)
    xf = sp.symbols("xf_1:7", real=True)
    eps = sp.Symbol("epsilon", positive=True)
    rn3 = (r[0] ** 2 + r[1] ** 2 + r[2] ** 2) ** sp.Rational(3, 2)
    dynamics = list(v) + [-mu * r[i] / rn3 + thrust * d * a[i] / m for i in range(3)] + [-thrust * d / c]
    ell = thrust / c * (d - eps * d * (1 - d)) if homotopy else thrust / c * d
    return OptimalControlProblem(
        name="earth_mars_" + ("homotopy" if homotopy else "fuel"), time=t,
        states=[*r, *v, m], controls=[*a, d],
        params=[mu, thrust, c, tf, *x0, *xf] + ([eps] if homotopy else []),
        dynamics=dynamics, running_cost=ell, initial_state=list(x0),
        final_state=dict(zip([*r, *v], xf, strict=True)), final_time=tf,
        control_sets=[UnitVector(a), Box(d, 0, 1)])


def run_earth_mars(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Fuel-optimal: bang-bang throttle, reached from the costate box of the paper.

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
    base = MARS.params()
    r = Homotopy(earth_mars_problem(False), cache_dir=cache_dir).solve(
        base, ([0] * 7, [1] * 7), seed=seed)
    assert isinstance(r, HomotopySuccess), r.message
    k, sol = r.shooting.kernels, r.solution
    assert sol is not None
    rf = k.propagate(sol.t0, sol.z0, sol.tf, r.params)
    days = rf.switch_times * TU / 86400.0
    return [Result("earth_mars", "m(t_f) [kg]", rf.z[6] * MARS.m0, 603.935,
                   "arXiv:2409.01490 Table 2 (HTS/L2 smoothing, rho = 1e-5)", 2e-5,
                   time.perf_counter() - start,
                   {**solve_details(r), "switches (days)": np.round(days, 3).tolist()})]
