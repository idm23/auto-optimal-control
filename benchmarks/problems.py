"""Canonical indirect-method benchmarks with literature reference values.

Each ``run_*`` function gives :class:`~auto_optimal_control.homotopy.Homotopy`
the problem, its parameter values and a box (or a function) to draw initial
costates and ``t_f`` from, and nothing else: smoothing, penalties,
continuation and the arc structure are found automatically. It returns
:class:`Result` rows comparing the indirect solution with a published value.

Spacecraft:
- **orbit_raising**: maximum-radius low-thrust orbit transfer (Bryson & Ho 1975).
- **earth_mars**: fuel-optimal Earth-to-Mars rendezvous, bang-bang throttle
  (benchmark of Taheri et al.; arXiv:2409.01490, Table 1).

Robotics:
- **robot_arm**: minimum-time COPS robot arm, bang-bang in three torques
  (Dolan, Moré & Munson, COPS 3.0).
- **two_link_arm** / **two_link_arm_min_time**: a planar two-link arm with
  joint torque limits, minimum jerk; then minimum time with bounded jerks
  (degenerate as stated: the default policy adds a small jerk cost).
- **six_joint_arm** / **six_joint_arm_min_time**: six joints under gravity with torque
  limits, minimum jerk; then minimum time with bounded jerks.
- **cart_pole**: minimum-effort cart-pole swing-up (Kelly 2017, SIAM Review).
  Kelly's direct method is run for comparison only.

Classical:
- **brachistochrone**: minimum-time descent; closed-form cycloid.
- **bryson_denham**: minimum energy with the order-2 state limit ``x <= l``
  (Bryson, Denham & Dreyfus 1963): a touch point and a boundary arc.
- **velocity_limit**: a rest-to-rest move with the order-1 limit ``v <= V``,
  also with the force clipped to ``|u| <= u_max``.
- **speed_limit**: minimum time over a distance with ``|u| <= u_max`` and
  ``v <= V``: bang-bang with a boundary arc.

Rockets:
- **goddard**: Goddard's maximum-altitude climb through drag, full thrust, a
  singular arc and a coast (Graichen & Petit 2008); then with the
  dynamic-pressure limit ``q <= 10``: full thrust, the limit ridden, a joined
  singular arc and a coast.
"""

from typing import TYPE_CHECKING

from literature.arms import (
    run_robot_arm,
    run_six_joint_arm,
    run_six_joint_arm_min_time,
    run_two_link_arm,
    run_two_link_arm_min_time,
)
from literature.classics import run_brachistochrone, run_cart_pole, run_goddard
from literature.results import Result
from literature.state_limits import run_bryson_denham, run_jerk_limited, run_speed_limit, run_velocity_limit
from literature.transfers import run_earth_mars, run_orbit_raising

if TYPE_CHECKING:
    pass

__all__ = [
    "ALL",
    "Result",
]


ALL = {
    "brachistochrone": run_brachistochrone,
    "bryson_denham": run_bryson_denham,
    "velocity_limit": run_velocity_limit,
    "speed_limit": run_speed_limit,
    "jerk_limited": run_jerk_limited,
    "two_link_arm": run_two_link_arm,
    "two_link_arm_min_time": run_two_link_arm_min_time,
    "six_joint_arm": run_six_joint_arm,
    "six_joint_arm_min_time": run_six_joint_arm_min_time,
    "orbit_raising": run_orbit_raising,
    "earth_mars": run_earth_mars,
    "robot_arm": run_robot_arm,
    "cart_pole": run_cart_pole,
    "goddard": run_goddard,
}
