"""Arms as example problems: two links with torque limits, and six joints as integrator chains."""

from typing import overload

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.robot import SIX_JOINT_LINKS, jerk_controlled_arm, jerk_limited_arm, joint_limits


@overload
def two_link_arm_torques(
    m1: float,
    m2: float,
    l1: float,
    l2: float,
    q2: NDArray[np.float64],
    w1: NDArray[np.float64],
    w2: NDArray[np.float64],
    a1: NDArray[np.float64],
    a2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def two_link_arm_torques(
    m1: float | sp.Symbol,
    m2: float | sp.Symbol,
    l1: float | sp.Symbol,
    l2: float | sp.Symbol,
    q2: sp.Symbol,
    w1: sp.Symbol,
    w2: sp.Symbol,
    a1: sp.Symbol,
    a2: sp.Symbol,
) -> tuple[sp.Expr, sp.Expr]: ...
def two_link_arm_torques(
    m1: float | sp.Symbol,
    m2: float | sp.Symbol,
    l1: float | sp.Symbol,
    l2: float | sp.Symbol,
    q2: NDArray[np.float64] | sp.Symbol,
    w1: NDArray[np.float64] | sp.Symbol,
    w2: NDArray[np.float64] | sp.Symbol,
    a1: NDArray[np.float64] | sp.Symbol,
    a2: NDArray[np.float64] | sp.Symbol,
) -> tuple[NDArray[np.float64] | sp.Expr, NDArray[np.float64] | sp.Expr]:
    """The joint torques of a planar two-link arm of uniform rods (no gravity).

    ``tau = M(q) a + c(q, w)``: link ``i`` has mass ``m_i`` and length ``l_i``,
    pivoted at one end; ``q2`` is the elbow angle, ``w`` the joint rates and
    ``a`` the joint accelerations. Works on SymPy symbols and NumPy arrays.

    Parameters
    ----------
    m1 : float | sp.Symbol
        Mass of the first link.
    m2 : float | sp.Symbol
        Mass of the second link.
    l1 : float | sp.Symbol
        Length of the first link.
    l2 : float | sp.Symbol
        Length of the second link.
    q2 : NDArray[np.float64] | sp.Symbol
        Elbow angle.
    w1 : NDArray[np.float64] | sp.Symbol
        Rate of the first joint.
    w2 : NDArray[np.float64] | sp.Symbol
        Rate of the second joint.
    a1 : NDArray[np.float64] | sp.Symbol
        Acceleration of the first joint.
    a2 : NDArray[np.float64] | sp.Symbol
        Acceleration of the second joint.

    Returns
    -------
    tuple[NDArray[np.float64] | sp.Expr, NDArray[np.float64] | sp.Expr]
        The two joint torques.
    """
    cos, sin = (sp.cos, sp.sin) if isinstance(q2, sp.Basic) else (np.cos, np.sin)
    i1, i2 = m1 * l1 ** 2 / 3, m2 * l2 ** 2 / 3          # about each pivot
    h = m2 * l1 * l2 / 2
    m11 = i1 + i2 + m2 * l1 ** 2 + 2 * h * cos(q2)
    m12 = i2 + h * cos(q2)
    tau1 = m11 * a1 + m12 * a2 - h * sin(q2) * (2 * w1 * w2 + w2 ** 2)
    tau2 = m12 * a1 + i2 * a2 + h * sin(q2) * w1 ** 2
    return tau1, tau2


def two_link_arm() -> OptimalControlProblem:
    """A planar two-link arm, jerk-controlled, minimum jerk, with torque limits.

    States: the joint angles ``q``, rates ``w`` and accelerations ``a``; the
    controls are the joint jerks ``j``. Rest to rest from ``q = 0`` to
    ``(q1f, q2f)`` in time ``T``, minimizing ``int (j1^2 + j2^2) / 2`` (the
    minimum-jerk motion of Flash and Hogan, 1985), with each joint's torque
    ``|tau_i| <= tau_i_max`` (:func:`two_link_arm_torques`, uniform rods, no
    gravity). The torque limits are order 1, and each involves *both*
    jerks: riding one fixes a combination of the controls, and riding one
    limit on each joint fixes them both. Unconstrained, the joints follow
    independent quintics; with tight limits the arcs come one after another,
    overlap, or nest.

    params: ``m1, m2, l1, l2, T, q1f, q2f, tau1_max, tau2_max``.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    q1, q2, w1, w2, a1, a2, j1, j2 = sp.symbols("q1 q2 w1 w2 a1 a2 j1 j2", real=True)
    m1, m2, l1, l2, thrust, tau1_max, tau2_max = sp.symbols("m1 m2 l1 l2 T tau1_max tau2_max",
                                                            positive=True)
    q1f, q2f = sp.symbols("q1f q2f", real=True)
    tau1, tau2 = two_link_arm_torques(m1, m2, l1, l2, q2, w1, w2, a1, a2)
    return OptimalControlProblem(
        name="two_link_arm", time=t, states=[q1, q2, w1, w2, a1, a2], controls=[j1, j2],
        params=[m1, m2, l1, l2, thrust, q1f, q2f, tau1_max, tau2_max],
        dynamics=[w1, w2, a1, a2, j1, j2], running_cost=(j1 ** 2 + j2 ** 2) / 2,
        initial_state=[0] * 6, final_state={q1: q1f, q2: q2f, w1: 0, w2: 0, a1: 0, a2: 0},
        final_time=thrust,
        path_constraints=[PathConstraint(tau1 - tau1_max, "tau1_max"),
                          PathConstraint(-tau1 - tau1_max, "tau1_min"),
                          PathConstraint(tau2 - tau2_max, "tau2_max"),
                          PathConstraint(-tau2 - tau2_max, "tau2_min")])


TWO_LINK_ARM_PARAMS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0)   # m1, m2, l1, l2, T, q1f, q2f


def two_link_arm_min_time(rate_limits: bool = False, position_limits: bool = False) -> OptimalControlProblem:
    """The arm of :func:`two_link_arm` in minimum time, with bounded jerks.

    ``min t_f`` subject to ``|j_i| <= j_max`` and the torque limits
    ``|tau_i| <= tau_i_max``, rest to rest from ``q = 0`` to ``(q1f, q2f)``.
    As stated it is degenerate (:mod:`~auto_optimal_control.policy`): the
    joints are coupled only through the torque limits, so whichever joint
    does not set the time has a whole family of optimal motions.
    :class:`~auto_optimal_control.homotopy.Homotopy` adds a secondary cost
    by default, ``w int ((j1 / j_max)^2 + (j2 / j_max)^2) / 2``.
    ``rate_limits`` and ``position_limits`` add joint limits
    (:func:`~auto_optimal_control.robot.joint_limits`).

    params: ``m1, m2, l1, l2, q1f, q2f, j_max, tau1_max, tau2_max``, then
    ``w_max1, w_max2`` and ``q_min1, q_min2, q_max1, q_max2`` when asked for.

    Parameters
    ----------
    rate_limits : bool, default False
        Limit the joint rates too.
    position_limits : bool, default False
        Limit the joint angles too.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    q1, q2, w1, w2, a1, a2, j1, j2 = sp.symbols("q1 q2 w1 w2 a1 a2 j1 j2", real=True)
    m1, m2, l1, l2, j_max, tau1_max, tau2_max = sp.symbols(
        "m1 m2 l1 l2 j_max tau1_max tau2_max", positive=True)
    q1f, q2f = sp.symbols("q1f q2f", real=True)
    tau1, tau2 = two_link_arm_torques(m1, m2, l1, l2, q2, w1, w2, a1, a2)
    more, more_params = joint_limits([q1, q2], [w1, w2], rates=rate_limits,
                                     positions=position_limits)
    name = "two_link_arm_min_time" + "".join(
        tag for on, tag in ((rate_limits, "_rates"), (position_limits, "_positions")) if on)
    return OptimalControlProblem(
        name=name, time=t, states=[q1, q2, w1, w2, a1, a2], controls=[j1, j2],
        params=[m1, m2, l1, l2, q1f, q2f, j_max, tau1_max, tau2_max, *more_params],
        dynamics=[w1, w2, a1, a2, j1, j2], running_cost=1, initial_state=[0] * 6,
        final_state={q1: q1f, q2: q2f, w1: 0, w2: 0, a1: 0, a2: 0},
        control_sets=[Box(j1, -j_max, j_max), Box(j2, -j_max, j_max)],
        path_constraints=[PathConstraint(tau1 - tau1_max, "tau1_max"),
                          PathConstraint(-tau1 - tau1_max, "tau1_min"),
                          PathConstraint(tau2 - tau2_max, "tau2_max"),
                          PathConstraint(-tau2 - tau2_max, "tau2_min"), *more])


def two_axes_min_time() -> OptimalControlProblem:
    """Two jerk-limited axes in minimum time, rest to rest over ``D1`` and ``D2`` (Lecture 18).

    Uncoupled, so degenerate: only the slower axis sets ``t_f``. Alone, axis
    ``i`` takes ``(32 D_i / J)^(1/3)``.

    params: ``J, D1, D2``.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    t = sp.Symbol("t", real=True)
    x1, v1, a1, x2, v2, a2, j1, j2 = sp.symbols("x1 v1 a1 x2 v2 a2 j1 j2", real=True)
    jerk, d1, d2 = sp.symbols("J D1 D2", positive=True)
    return OptimalControlProblem(
        name="two_axes_min_time", time=t, states=[x1, v1, a1, x2, v2, a2], controls=[j1, j2],
        params=[jerk, d1, d2], dynamics=[v1, a1, j1, v2, a2, j2], running_cost=1,
        initial_state=[0] * 6, final_state={x1: d1, v1: 0, a1: 0, x2: d2, v2: 0, a2: 0},
        control_sets=[Box(j1, -jerk, jerk), Box(j2, -jerk, jerk)])


def six_joint_arm() -> OptimalControlProblem:
    """A six-joint arm under gravity, jerk-controlled, minimum jerk, with torque limits.

    See :func:`~auto_optimal_control.robot.jerk_controlled_arm`. Not in
    :func:`all_examples`: its kernels take a minute to compile, against
    seconds for the others.

    params: ``T``, ``q0_1..6``, ``qf_1..6``, ``tau_max1..6``.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    return jerk_controlled_arm(SIX_JOINT_LINKS, name="six_joint_arm")


def six_joint_arm_min_time(
    moving_ends: bool = False, rate_limits: bool = False, position_limits: bool = False, obstacle: str | None = None,
) -> OptimalControlProblem:
    """:func:`six_joint_arm` in minimum time with bounded jerks, torque limits as before.

    See :func:`~auto_optimal_control.robot.jerk_limited_arm`; ``moving_ends``
    puts the rates and accelerations at both ends among the params too, and
    ``rate_limits`` and ``position_limits`` add joint limits
    (:func:`~auto_optimal_control.robot.joint_limits`).

    ``obstacle`` (``"sphere"`` or ``"box"``) keeps the elbow, forearm, wrist and tool
    out of one obstacle (:func:`~auto_optimal_control.robot.obstacle_limits`).

    params: ``q0_1..6``, ``qf_1..6``, ``j_max1..6``, ``tau_max1..6``, then
    ``w_max1..6`` and ``q_min1..6, q_max1..6`` when asked for, then the obstacle's.

    Parameters
    ----------
    moving_ends : bool, default False
        Make the rates and accelerations at both ends parameters.
    rate_limits : bool, default False
        Limit the joint rates too.
    position_limits : bool, default False
        Limit the joint angles too.
    obstacle : str | None, default None
        ``"sphere"`` or ``"box"``: an obstacle the arm keeps clear of.

    Returns
    -------
    OptimalControlProblem
        The problem.
    """
    name = "six_joint_arm_min_time" + "".join(
        tag for on, tag in ((moving_ends, "_moving"), (rate_limits, "_rates"),
                            (position_limits, "_positions")) if on)
    if obstacle is not None:
        name += f"_{obstacle}"
    return jerk_limited_arm(SIX_JOINT_LINKS, name=name, moving_ends=moving_ends,
                            rate_limits=rate_limits, position_limits=position_limits,
                            obstacle=obstacle)
