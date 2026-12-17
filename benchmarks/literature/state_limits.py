"""Motions with limits on position, speed and jerk."""

import time
from typing import TYPE_CHECKING

from literature.results import Result, objective, solve_details

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess

if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# Bryson-Denham: an order-2 state limit
# =============================================================================

def bryson_denham_exact(ell: float) -> float:
    """Closed-form cost: touch at t = 1/2 for 1/6 <= l < 1/4, boundary arc below.

    Parameters
    ----------
    ell : float
        The limit ``l``.

    Returns
    -------
    float
        The cost.
    """
    if ell < 1 / 6:
        return 4 / (9 * ell)
    a, b = -4 + 12 * ell, 4 - 16 * ell        # x = t + a t^2 + b t^3 on [0, 1/2]
    c0, c1, duration = 2 * a, 6 * b, 0.5              # u = c0 + c1 t
    return c0 ** 2 * duration + c0 * c1 * duration ** 2 + c1 ** 2 * duration ** 3 / 3


def run_bryson_denham(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """A touch point (l = 0.2) and a boundary arc (l = 0.1), each found from a costate box.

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
    h = Homotopy(examples.bryson_denham(), cache_dir=cache_dir)
    for ell in (0.2, 0.1):
        start = time.perf_counter()
        r = h.solve(
            [ell, 0.0], ([-10, -10], [10, 10]), seed=seed)
        regime = "touch" if ell >= 1 / 6 else "boundary arc"
        assert isinstance(r, HomotopySuccess), r.message
        rows.append(Result("bryson_denham", f"J (l={ell}, {regime})", objective(r),
                           bryson_denham_exact(ell), "closed form (Bryson, Denham & Dreyfus 1963)",
                           1e-10, time.perf_counter() - start,
                           {**solve_details(r), "max_violation": r.solution.max_violation}))
    return rows


def run_velocity_limit(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Order-1 limit v <= V on a rest-to-rest move, and with the force clipped as well.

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
    h = Homotopy(examples.velocity_limited_move(), cache_dir=cache_dir)
    for vmax in (1.1, 1.2, 1.4):
        start = time.perf_counter()
        r = h.solve(
            [vmax, 0.0], ([-20, -20], [20, 20]), seed=seed)
        t1 = 3 * (vmax - 1) / (2 * vmax)
        rows.append(Result("velocity_limit", f"J (V={vmax})", objective(r), 4 * vmax ** 2 / (3 * t1),
                           "closed form (order-1 boundary arc)", 1e-10,
                           time.perf_counter() - start, solve_details(r)))
    h = Homotopy(examples.velocity_limited_move(bounded=True), cache_dir=cache_dir)
    for vmax, umax in ((1.2, 8.0), (1.25, 7.0)):
        start = time.perf_counter()
        r = h.solve([vmax, 0.0, umax], ([-20, -20], [20, 20]), seed=seed)
        cost, _, s_full = examples.velocity_limited_move_bounded_exact(vmax, umax)
        # The cost carries the integration error at the saturation corner (the
        # restart state comes from the dense output of the step that found it):
        # about 1e-9, though the unknowns match the closed form to 1e-13.
        rows.append(Result("velocity_limit", f"J (V={vmax}, |u|<={umax})", objective(r), cost,
                           "closed form (saturated, then a boundary arc)", 2e-9,
                           time.perf_counter() - start, {**solve_details(r), "full_force": s_full}))
    return rows


def run_speed_limit(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """Minimum time with |u| <= u_max and v <= V: t_f = D/V + V/u_max.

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
    h = Homotopy(examples.speed_limited_min_time(), cache_dir=cache_dir)
    for vmax, dist, umax in ((1.0, 3.0, 1.0), (2.0, 10.0, 0.5)):
        start = time.perf_counter()
        r = h.solve(
            [vmax, dist, umax], ([-3, -3], [0, 3]), (1.0, 20.0), seed=seed)
        assert isinstance(r, HomotopySuccess), r.message
        rows.append(Result("speed_limit", f"t_f (V={vmax}, D={dist}, u_max={umax})", r.solution.tf,
                           dist / vmax + vmax / umax, "closed form (full power, cruise, brake)", 1e-10,
                           time.perf_counter() - start, solve_details(r)))
    return rows


JERK_CASES = ((1.0, 1.0, 2.0, 10.0), (1.0, 1.0, 2.0, 4.0), (1.0, 1.0, 0.5, 10.0),
              (1.0, 1.0, 2.0, 1.0))


def run_jerk_limited(cache_dir: "Path | None" = None, seed: int = 0) -> list[Result]:
    """The S-curve: minimum time with |j| <= J, |a| <= A and v <= V, in each regime.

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
    h = Homotopy(examples.jerk_limited_move(), cache_dir=cache_dir)
    for jerk, accel, vmax, dist in JERK_CASES:
        start = time.perf_counter()
        r = h.solve([jerk, accel, vmax, dist], ([-3, -3, -3], [3, 3, 3]), (0.5, 30.0), seed=seed)
        assert isinstance(r, HomotopySuccess), r.message
        arcs = ", ".join(name for _, name in r.arcs) or "no arcs"
        rows.append(Result("jerk_limited", f"t_f (J={jerk}, A={accel}, V={vmax}, D={dist}; {arcs})",
                           r.solution.tf, examples.jerk_limited_min_time(jerk, accel, vmax, dist)[0],
                           "closed form (S-curve)", 1e-9, time.perf_counter() - start,
                           solve_details(r)))
    return rows
