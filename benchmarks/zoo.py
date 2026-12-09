"""The problem zoo: other people's optimal control problems, plugged in as stated.

    python benchmarks/zoo.py OUT.jsonl [--cases robbins glider ...] [--cap 60]
        [--build-cap 900] [--workers 4] [--cache DIR] [--census-rules]
        [--costates box|sphere] [--half-width 10] [--seed 0]

The arm and orbit censuses are one family of problems each. The zoo asks the other
question: does a problem someone else wrote down solve with no help? Its problems are
the 22 of `OptimalControlProblems.jl
<https://github.com/control-toolbox/OptimalControlProblems.jl>`_ (control-toolbox, MIT),
with the catalogue's default parameters, written here in SymPy as close to the
catalogue's statement as :class:`~auto_optimal_control.problem.OptimalControlProblem`
allows. Each :class:`Case` says what had to change (``changes``) and why.

Each problem gets the same inputs: a box of initial costates, the same for every
problem (``[-10, 10]`` in every component; ``--half-width``), and for a free final time
the range ``[tf / 3, 3 tf]`` around the catalogue's own initial guess of ``t_f`` (what a
direct solver is given). ``--costates sphere`` draws the costates as
``lambda = d / p0`` instead, with ``(p0, d)`` uniform on the unit sphere of
``n + 1`` dimensions and ``p0 > 0``: every direction, at every scale (the normalized
costates of Caillau, Cots & Gergaud's geometric preconditioning).

The reference objective is the catalogue's (``ext/MetaData/references``: JuMP with the
trapezoidal rule and Ipopt, on the catalogue's default grid, 200 to 600 steps). It is a
discretization, so it agrees with the exact optimum to about the square of the step.

Each case runs in a process of its own: the build (derivation and compilation) has its
own budget, ``--build-cap``, and the solve ``--cap`` (``Homotopy.solve_seconds``). A row
records the outcome as one of:

- ``unsupported``: the statement has a feature the problem class lacks (``reason``);
- ``derive``: the derivation raised (for instance a control law with no closed form);
- ``build``: generating or compiling the kernels raised or ran out of time;
- ``unsolved``: the solve ended with no exact extremal;
- ``solved``: an exact extremal, with its objective against the reference.
"""

import argparse
import json
import logging
import math
import multiprocessing as mp
import sys
import time
import traceback
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import sympy as sp
from numpy.random import Generator
from numpy.typing import NDArray

from auto_optimal_control.diagnostics import Json, as_json
from auto_optimal_control.homotopy import HomotopySuccess
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.shooting import Sampler

logger = logging.getLogger(__name__)

t = sp.Symbol("t", real=True)
PI = sp.pi


@dataclass
class Case:
    """One problem of the zoo: the problem, the reference and what the port changed."""

    name: str
    reference: float
    #: The catalogue's initial guess of ``t_f`` when it is free, else None.
    tf_guess: float | None = None
    #: What the port changed from the catalogue's statement, and why.
    changes: list[str] = field(default_factory=list)
    #: Why the problem cannot be stated in the problem class (no problem then).
    unsupported: str = ""
    problem: OptimalControlProblem | None = None


def _states(names: str) -> tuple[sp.Symbol, ...]:
    return sp.symbols(names, real=True)


def _limits(*items: tuple[sp.Expr, str]) -> list[PathConstraint]:
    """``(expr, name)`` pairs as path constraints ``expr <= 0``."""
    return [PathConstraint(e, n) for e, n in items]


# =============================================================================
# The problems, in the catalogue's alphabetical order
# =============================================================================

def balanced_field() -> Case:
    """Aircraft take-off: the least ground distance to clear 35 ft (Mayer, free t_f)."""
    r, v, h, g_ = _states("r v h gamma")
    a = sp.Symbol("alpha", real=True)
    m, g, rho, area, cd0, ar, e = 79015.8, 9.80665, 1.225, 124.7, 0.03, 9.45, 0.801
    cl0, cl_max, h_w, span, a_max, thrust = 0.5, 2.0, 1.0, 35.7, 0.1745, 120102.0
    b, k_nom = span / 2, 1 / (math.pi * ar * e)
    q = rho * v ** 2 / 2
    cl = cl0 + a / a_max * (cl_max - cl0)
    term = 33 * sp.Abs((h + h_w) / b) ** sp.Rational(3, 2)
    k = k_nom * term / (1 + term)
    drag = q * area * (cd0 + k * cl ** 2)
    lift = q * area * cl
    dyn = [v * sp.cos(g_), (thrust * sp.cos(a) - drag) / m - g * sp.sin(g_), v * sp.sin(g_),
           (thrust * sp.sin(a) + lift) / (m * v) - g * sp.cos(g_) / v]
    p = OptimalControlProblem(
        name="zoo_balanced_field", time=t, states=[r, v, h, g_], controls=[a], dynamics=dyn,
        terminal_cost=r, initial_state=[600.0, 70.0, 0.0, 0.0],
        final_state={h: 10.668, g_: 0.0873}, control_sets=[Box(a, 0, 0.2618)],
        path_constraints=_limits((-h, "h_min"), (1 - v, "v_min")))
    return Case("balanced_field", 771.0114004839028, 10.0, problem=p,
                changes=["t_f >= 0.1 dropped (a bound the answer is far from)"])


def beam() -> Case:
    """A beam's deflection: least energy, the position between 0 and 0.1 (order 2)."""
    x1, x2 = _states("x1 x2")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_beam", time=t, states=[x1, x2], controls=[u], dynamics=[x2, u],
        running_cost=u ** 2, initial_state=[0, 1], final_state={x1: 0, x2: -1},
        final_time=1, path_constraints=_limits((x1 - sp.Rational(1, 10), "x1_max"),
                                               (-x1, "x1_min")))
    return Case("beam", 8.889282231873592, problem=p)


def bioreactor() -> Case:
    """Algae and bacteria under day light, 200 days (not statable: see ``unsupported``)."""
    return Case("bioreactor", -12.929690242620516, unsupported=(
        "the initial state is not fixed but bounded, y(t0) in [0.05, 0.25] and so on: the "
        "problem class has fixed or free initial states, not bounded ones"))


def brachistochrone() -> Case:
    """The fastest slide between two points, the heading as the control (free t_f)."""
    px, py, v = _states("px py v")
    u = sp.Symbol("u", real=True)
    g = 9.80665
    p = OptimalControlProblem(
        name="zoo_brachistochrone", time=t, states=[px, py, v], controls=[u],
        dynamics=[v * sp.sin(u), -v * sp.cos(u), g * sp.cos(u)], running_cost=1,
        initial_state=[0, 10, 0], final_state={px: 10, py: 5},
        control_sets=[Box(u, -1.57, 1.57)])
    return Case("brachistochrone", 1.802932061276909, 2.0, problem=p,
                changes=["t_f in [0.1, 20] dropped (bounds the answer is far from)"])


def bryson_denham() -> Case:
    """Least energy with the order-2 limit ``x1 <= 1/9``: a boundary arc."""
    x1, x2 = _states("x1 x2")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_bryson_denham", time=t, states=[x1, x2], controls=[u], dynamics=[x2, u],
        running_cost=u ** 2 / 2, initial_state=[0, 1], final_state={x1: 0, x2: -1},
        final_time=1, path_constraints=_limits((x1 - sp.Rational(1, 9), "x1_max")))
    return Case("bryson_denham", 4.000143422061432, problem=p)


def cart_pendulum() -> Case:
    """A pendulum swung up on a cart, in least time, the cart's travel and speed limited."""
    x, v, th, w, ddx = _states("x v theta omega ddx")
    f = sp.Symbol("F", real=True)
    g, ell, m, mcart = 9.81, 1, 1, 0.5
    i = sp.Rational(m * ell ** 2, 12)

    def alpha(a: sp.Expr) -> sp.Expr:
        return (ell * m * (-a * sp.cos(th) - g * sp.sin(th)) / 2) / (i + sp.Rational(m * ell ** 2, 4))

    # The catalogue's model, line by line (its ddCOG has omega where omega^2 is usual).
    ddcog_x = ell * w * (-sp.sin(th)) + sp.Rational(ell, 2) * sp.cos(th) * alpha(ddx) + ddx
    eq = -m * ddcog_x + f - mcart * ddx
    c = eq - mcart * ddx
    vdot = -c / mcart
    p = OptimalControlProblem(
        name="zoo_cart_pendulum", time=t, states=[x, v, th, w, ddx], controls=[f],
        dynamics=[v, vdot, w, alpha(vdot), 0], running_cost=1,
        initial_state={x: 0, th: 0, w: 0}, final_state={th: sp.pi, w: 0},
        control_sets=[Box(f, -5, 5)],
        path_constraints=_limits((x - 1, "x_max"), (-1 - x, "x_min"),
                                 (v - 2, "v_max"), (-2 - v, "v_min")))
    return Case("cart_pendulum", 1.7439667940820989, 1.0, problem=p, changes=[
        "the static variable ddx is a state with zero rate, free at both ends",
        "t_f >= 0.1 dropped (a bound the answer is far from)"])


def chain() -> Case:
    """The hanging chain of length 4 between two heights (Mayer, fixed t_f)."""
    x1, x2, x3 = _states("x1 x2 x3")
    u = sp.Symbol("u", real=True)
    s = sp.sqrt(1 + u ** 2)
    p = OptimalControlProblem(
        name="zoo_chain", time=t, states=[x1, x2, x3], controls=[u],
        dynamics=[u, x1 * s, s], terminal_cost=x2, initial_state=[1, 0, 0],
        final_state={x1: 3, x3: 4}, final_time=1)
    return Case("chain", 5.068577790026834, problem=p)


def dielectrophoretic_particle() -> Case:
    """A particle steered by a field quadratic in the control, in least time."""
    x, y = _states("x y")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_dielectrophoretic_particle", time=t, states=[x, y], controls=[u],
        dynamics=[y * u - sp.Rational(3, 4) * u ** 2, -y + u], running_cost=1,
        initial_state=[1, 0], final_state={x: 2}, control_sets=[Box(u, -1, 1)])
    return Case("dielectrophoretic_particle", 7.811324025977033, 8.0, problem=p,
                changes=["t_f >= 0.1 dropped (a bound the answer is far from)"])


def double_oscillator() -> Case:
    """Two coupled masses driven by sin t, damped by the control (LQ-like, fixed t_f)."""
    x1, x2, x3, x4 = _states("x1 x2 x3 x4")
    u = sp.Symbol("u", real=True)
    m1, m2, c, k1, k2 = 100, 2, sp.Rational(1, 2), 100, 3
    f = sp.sin(t)              # sin((t - t0) 2 pi / (tf - t0)) with t0 = 0, tf = 2 pi
    dyn = [x3, x4, -sp.Rational(k1 + k2, m1) * x1 + sp.Rational(k2, m1) * x2 + f / m1,
           sp.Rational(k2, m2) * x1 - sp.Rational(k2, m2) * x2 - c * (1 - u) / m2 * x4]
    p = OptimalControlProblem(
        name="zoo_double_oscillator", time=t, states=[x1, x2, x3, x4], controls=[u],
        dynamics=dyn, running_cost=(x1 ** 2 + x2 ** 2 + u ** 2) / 2,
        initial_state={x1: 0, x2: 0}, final_time=2 * sp.pi, control_sets=[Box(u, -1, 1)])
    return Case("double_oscillator", 0.0009109230332461976, problem=p)


def ducted_fan() -> Case:
    """A planar ducted fan moved 1 m: mean effort plus 1000 t_f (free t_f)."""
    x1, v1, x2, v2, a, va, thrust = _states("x1 v1 x2 v2 alpha valpha T")
    u1, u2 = sp.symbols("u1 u2", real=True)
    r, inertia, m, mg, mu = sp.Rational(1, 5), sp.Rational(1, 20), sp.Rational(11, 5), 4, 1000
    f = [v1, (u1 * sp.cos(a) - u2 * sp.sin(a)) / m, v2,
         (-mg + u1 * sp.sin(a) + u2 * sp.cos(a)) / m, va, r * u1 / inertia]
    lim = sp.pi / 6
    p = OptimalControlProblem(
        name="zoo_ducted_fan", time=t, states=[x1, v1, x2, v2, a, va, thrust],
        controls=[u1, u2], dynamics=[thrust * e for e in f] + [0],
        running_cost=2 * u1 ** 2 + u2 ** 2, terminal_cost=mu * thrust,
        initial_state={x1: 0, v1: 0, x2: 0, v2: 0, a: 0, va: 0},
        final_state={x1: 1, v1: 0, x2: 0, v2: 0, a: 0, va: 0}, final_time=1,
        control_sets=[Box(u1, -5, 5), Box(u2, 0, 17)],
        path_constraints=_limits((a - lim, "alpha_max"), (-lim - a, "alpha_min")))
    return Case("ducted_fan", 1831.8278581693805, problem=p, changes=[
        "the cost (1/t_f) int L + mu t_f has t_f in its integrand: time is scaled to "
        "[0, 1], t_f is a state T with zero rate, free at both ends, and the cost is "
        "int_0^1 L ds + mu T",
        "t_f >= 0.1 dropped (a bound the answer is far from)"])


def electric_vehicle() -> Case:
    """An electric car over a hilly road in fixed time, least energy."""
    x, v = _states("x v")
    u = sp.Symbol("u", real=True)
    road = 3 + sp.Rational(2, 5) * x - x ** 2 + sp.Rational(1, 10) * x ** 3
    p = OptimalControlProblem(
        name="zoo_electric_vehicle", time=t, states=[x, v], controls=[u],
        dynamics=[v, u - v ** 2 / 1000 - sp.Rational(1, 10) - road],
        running_cost=u * v + u ** 2, initial_state=[0, 0], final_state={x: 10, v: 0},
        final_time=1)
    return Case("electric_vehicle", 1228.5992844813138, problem=p)


def glider() -> Case:
    """A hang glider's longest flight through a thermal (Mayer, free t_f)."""
    x, y, vx, vy = _states("x y vx vy")
    c_l = sp.Symbol("c_L", real=True)
    uc, r0, m, g, c0, c1, area, rho = 2.5, 100, 100, 9.81, 0.034, 0.069662, 14, 1.13
    rr = (x / r0 - sp.Rational(5, 2)) ** 2
    w = vy - uc * (1 - rr) * sp.exp(-rr)
    v = sp.sqrt(vx ** 2 + w ** 2)
    drag = (c0 + c1 * c_l ** 2) * rho * area * v ** 2 / 2
    ell = c_l * rho * area * v ** 2 / 2
    p = OptimalControlProblem(
        name="zoo_glider", time=t, states=[x, y, vx, vy], controls=[c_l],
        dynamics=[vx, vy, -(ell * w + drag * vx) / (m * v), (ell * vx - drag * w) / (m * v) - g],
        terminal_cost=-x, initial_state=[0, 1000, 13.23, -1.288],
        final_state={y: 900, vx: 13.23, vy: -1.288}, control_sets=[Box(c_l, 0, 1.4)],
        path_constraints=_limits((-x, "x_min"), (-vx, "vx_min")))
    return Case("glider", -1247.978429896315, 100.0, problem=p,
                changes=["t_f >= 0 dropped"])


def insurance() -> Case:
    """An insurance contract over ten years (the algebraic controls substituted)."""
    i, m, x3, p_mat = _states("I m x3 P")
    h = sp.Symbol("h", real=True)
    tf, gam, lam, h0, w, s, sig, al = 10, sp.Rational(1, 5), sp.Rational(1, 4), \
        sp.Rational(3, 2), 1, 10, 0, 4
    fx = lam * sp.exp(-lam * t) + sp.exp(-lam * tf) / tf
    v = m ** (al / 2) / (1 + m ** (al / 2))
    vprime = sp.Rational(al, 2) * m ** (sp.Rational(al, 2) - 1) / (1 + m ** (al / 2)) ** 2
    r = w - p_mat + i - m                       # eps = k (t - t0) / (tf - t + 1) with k = 0
    ham = h0 - gam * t * (1 - v)
    u = 1 - sp.exp(-s * r) + ham
    d_ud_r = s * sp.exp(-s * r)
    p = OptimalControlProblem(
        name="zoo_insurance", time=t, states=[i, m, x3, p_mat], controls=[h],
        dynamics=[(1 - gam * t * vprime / d_ud_r) * h, h, (1 + sig) * i * fx, 0],
        running_cost=-u * fx, initial_state={i: 0, m: sp.Rational(1, 1000), x3: 0},
        terminal_constraints=[p_mat - x3], final_time=tf, control_sets=[Box(h, 0, 25)],
        path_constraints=_limits(
            (i - sp.Rational(3, 2), "I_max"), (-i, "I_min"), (m - sp.Rational(3, 2), "m_max"),
            (-m, "m_min"), (-r, "R_min"), (-ham, "H_min"), (-u, "U_min"),
            (sp.Rational(1, 1000) - d_ud_r, "dUdR_min")))
    return Case("insurance", -2.059213403165573, problem=p, changes=[
        "the controls R, H, U, dUdR are defined by equalities: substituted, so their "
        "bounds are state limits",
        "the static variable P is a state with zero rate, free at both ends",
        "P >= 0 dropped (a limit on a constant has no order: no control ever appears)"])


def jackson() -> Case:
    """A catalyst mixing problem (Mayer, fixed t_f): bang, singular, bang."""
    a, b, x3 = _states("a b x3")
    u = sp.Symbol("u", real=True)
    k1, k2, k3 = 1, 10, 1
    rate = k1 * a - k2 * b
    lims = []
    for s_, n in ((a, "a"), (b, "b"), (x3, "x3")):
        lims += [(s_ - sp.Rational(11, 10), f"{n}_max"), (-s_, f"{n}_min")]
    p = OptimalControlProblem(
        name="zoo_jackson", time=t, states=[a, b, x3], controls=[u],
        dynamics=[-u * rate, u * rate - (1 - u) * k3 * b, (1 - u) * k3 * b],
        terminal_cost=-x3, initial_state=[1, 0, 0], final_time=4,
        control_sets=[Box(u, 0, 1)], path_constraints=_limits(*lims))
    return Case("jackson", -0.19182176704691628, problem=p)


def moonlander() -> Case:
    """A lander with two thrusters to a point at rest, in least time."""
    p1, p2, dp1, dp2, th, dth = _states("p1 p2 dp1 dp2 theta dtheta")
    f1, f2 = sp.symbols("F1 F2", real=True)
    m, g, i, d, fmax = 1, sp.Rational(981, 100), sp.Rational(1, 10), 1, sp.Rational(981, 50)
    p = OptimalControlProblem(
        name="zoo_moonlander", time=t, states=[p1, p2, dp1, dp2, th, dth], controls=[f1, f2],
        dynamics=[dp1, dp2, -(f1 + f2) * sp.sin(th) / m, (f1 + f2) * sp.cos(th) / m - g, dth,
                  d / (2 * i) * (f2 - f1)],
        running_cost=1, initial_state=[0, 0, 0, 0, 0, 0],
        final_state={p1: 5, p2: 5, dp1: 0, dp2: 0},
        control_sets=[Box(f1, 0, fmax), Box(f2, 0, fmax)])
    return Case("moonlander", 0.9618109334441546, 0.5, problem=p,
                changes=["t_f in [0.1, 1] dropped (the answer, 0.96, is inside)"])


def mountain_car() -> Case:
    """The underpowered car out of the valley, in least time."""
    pos, vel = _states("pos vel")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_mountain_car", time=t, states=[pos, vel], controls=[u],
        dynamics=[vel, u / 1000 - sp.Rational(1, 400) * sp.cos(3 * pos)], running_cost=1,
        initial_state=[-sp.Rational(1, 2), 0], final_state={pos: sp.Rational(1, 2)},
        control_sets=[Box(u, -1, 1)],
        path_constraints=_limits((pos - sp.Rational(1, 2), "pos_max"),
                                 (-sp.Rational(6, 5) - pos, "pos_min"),
                                 (vel - sp.Rational(7, 100), "vel_max"),
                                 (-sp.Rational(7, 100) - vel, "vel_min")))
    return Case("mountain_car", 102.3809951930234, 110.0, problem=p, changes=[
        "vel(t_f) >= 0 dropped: the problem class has no terminal inequalities, and it "
        "holds anyway, since pos reaches its maximum 0.5 at t_f from below",
        "t_f >= 0.1 dropped"])


def robbins() -> Case:
    """Robbins's problem: an order-3 limit ``x1 >= 0``, touched infinitely often."""
    x1, x2, x3 = _states("x1 x2 x3")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_robbins", time=t, states=[x1, x2, x3], controls=[u],
        dynamics=[x2, x3, u], running_cost=3 * x1 + u ** 2 / 2, initial_state=[1, -2, 0],
        final_state={x1: 0, x2: 0, x3: 0}, final_time=10,
        path_constraints=_limits((-x1, "x1_min")))
    return Case("robbins", 19.466633328418318, problem=p)


def robot() -> Case:
    """The COPS robot arm (Monaco): three bang-bang torques, least time."""
    rho, drho, th, dth, ph, dph = _states("rho drho theta dtheta phi dphi")
    ur, ut, up = sp.symbols("u_rho u_theta u_phi", real=True)
    ell = 5
    i_ph = (ell - rho) ** 3 + rho ** 3
    i_th = i_ph * (sp.sin(ph) ** 2 + sp.Float(1e-9))
    p = OptimalControlProblem(
        name="zoo_robot", time=t, states=[rho, drho, th, dth, ph, dph], controls=[ur, ut, up],
        dynamics=[drho, ur / ell, dth, 3 * ut / i_th, dph, 3 * up / i_ph], running_cost=1,
        initial_state=[sp.Rational(9, 2), 0, 0, 0, sp.pi / 4, 0],
        final_state={rho: sp.Rational(9, 2), drho: 0, th: 2 * sp.pi / 3, dth: 0,
                     ph: sp.pi / 4, dph: 0},
        control_sets=[Box(ur, -1, 1), Box(ut, -1, 1), Box(up, -1, 1)],
        path_constraints=_limits((rho - ell, "rho_max"), (-rho, "rho_min"),
                                 (th - sp.pi, "theta_max"), (-sp.pi - th, "theta_min"),
                                 (ph - sp.pi, "phi_max"), (-ph, "phi_min")))
    return Case("robot", 9.141126989371823, 9.1, problem=p,
                changes=["t_f >= 0.1 dropped"])


def rocket() -> Case:
    """Goddard's rocket, the catalogue's units: full thrust, singular, coast."""
    h, v, m = _states("h v m")
    thrust = sp.Symbol("T", real=True)
    c, dc, hc, tmax = sp.Rational(1, 2), 310, 500, sp.Rational(7, 2)
    drag = dc * v ** 2 * sp.exp(-hc * (h - 1))
    p = OptimalControlProblem(
        name="zoo_rocket", time=t, states=[h, v, m], controls=[thrust],
        dynamics=[v, (thrust - drag - m / h ** 2) / m, -thrust / c], terminal_cost=-h,
        initial_state=[1, 0, 1], final_state={m: sp.Rational(3, 5)},
        control_sets=[Box(thrust, 0, tmax)],
        path_constraints=_limits((1 - h, "h_min"), (-v, "v_min"),
                                 (sp.Rational(3, 5) - m, "m_min"), (m - 1, "m_max")))
    return Case("rocket", -1.012834984035827, 1.0, problem=p,
                changes=["t_f >= 0 dropped"])


def space_shuttle() -> Case:
    """The shuttle's reentry, the greatest crossrange (Betts; Mayer, free t_f)."""
    sh, ph, th, sv, ga, ps = _states("h phi theta v gamma psi")
    al, be = sp.symbols("alpha beta", real=True)
    w, g0, rho0, hr, re, mu, s = 203000.0, 32.174, 0.002378, 23800, 20902900, 0.14076539e17, 2690
    a0, a1, b0, b1, b2 = -0.20704, 0.029244, 0.07854, -0.61592e-2, 0.621408e-3
    m = w / g0
    hh, vv = sh * 1e5, sv * 1e4
    deg = 180 / sp.pi
    c_d = b0 + b1 * al * deg + b2 * (al * deg) ** 2
    c_l = a0 + a1 * al * deg
    rho = rho0 * sp.exp(-hh / hr)
    d_mat = c_d * s * rho * vv ** 2 / 2
    ell = c_l * s * rho * vv ** 2 / 2
    r = re + hh
    g = mu / r ** 2
    dyn = [vv * sp.sin(ga) / 1e5, vv / r * sp.cos(ga) * sp.sin(ps) / sp.cos(th),
           vv / r * sp.cos(ga) * sp.cos(ps), (-d_mat / m - g * sp.sin(ga)) / 1e4,
           ell / (m * vv) * sp.cos(be) + sp.cos(ga) * (vv / r - g / vv),
           ell * sp.sin(be) / (m * vv * sp.cos(ga)) + vv / (r * sp.cos(th)) * sp.cos(ga)
           * sp.sin(ps) * sp.sin(th)]
    d = sp.pi / 180
    p = OptimalControlProblem(
        name="zoo_space_shuttle", time=t, states=[sh, ph, th, sv, ga, ps], controls=[al, be],
        dynamics=dyn, terminal_cost=-th,
        initial_state=[2.6, 0, 0, 2.56, -d, 90 * d], final_state={sh: 0.8, sv: 0.25, ga: -5 * d},
        control_sets=[Box(al, -90 * d, 90 * d), Box(be, -89 * d, d)],
        path_constraints=_limits((-sh, "h_min"), (th - 89 * d, "theta_max"),
                                 (-89 * d - th, "theta_min"), (1e-4 - sv, "v_min"),
                                 (ga - 89 * d, "gamma_max"), (-89 * d - ga, "gamma_min")))
    return Case("space_shuttle", -0.595875013350878, 2000.0, problem=p, changes=[
        "the limits on phi and psi the catalogue adds 'to help convergence' dropped",
        "t_f in [1500, 2500] dropped"])


def steering() -> Case:
    """Linear tangent steering: least time to an altitude and speed (free t_f)."""
    x1, x2, x3, x4 = _states("x1 x2 x3 x4")
    u = sp.Symbol("u", real=True)
    a = 100
    p = OptimalControlProblem(
        name="zoo_steering", time=t, states=[x1, x2, x3, x4], controls=[u],
        dynamics=[x3, x4, a * sp.cos(u), a * sp.sin(u)], running_cost=1,
        initial_state=[0, 0, 0, 0], final_state={x2: 5, x3: 45, x4: 0},
        control_sets=[Box(u, -sp.pi / 2, sp.pi / 2)])
    return Case("steering", 0.5545718610889452, 0.6, problem=p,
                changes=["t_f >= 0 dropped"])


def vanderpol() -> Case:
    """The Van der Pol oscillator brought down, quadratic cost, free end (fixed t_f)."""
    x1, x2 = _states("x1 x2")
    u = sp.Symbol("u", real=True)
    p = OptimalControlProblem(
        name="zoo_vanderpol", time=t, states=[x1, x2], controls=[u],
        dynamics=[x2, (1 - x1 ** 2) * x2 - x1 + u], running_cost=(x1 ** 2 + x2 ** 2 + u ** 2) / 2,
        initial_state=[1, 0], final_time=2)
    return Case("vanderpol", 1.0478115516287514, problem=p)


ZOO = {f.__name__: f for f in (
    balanced_field, beam, bioreactor, brachistochrone, bryson_denham, cart_pendulum, chain,
    dielectrophoretic_particle, double_oscillator, ducted_fan, electric_vehicle, glider,
    insurance, jackson, moonlander, mountain_car, robbins, robot, rocket, space_shuttle,
    steering, vanderpol)}


# =============================================================================
# The run
# =============================================================================

def costate_sampler(kind: str, n: int, half_width: float) -> tuple[list[float], list[float]] | Sampler:
    """The costate distribution every problem gets: a box, or the sphere (module doc)."""
    if kind == "box":
        return ([-half_width] * n, [half_width] * n)

    def sphere(rng: Generator) -> NDArray[np.float64]:
        z = rng.standard_normal(n + 1)
        z /= np.linalg.norm(z)
        return z[1:] / max(abs(z[0]), 1e-12)
    return sphere


def run_case(name: str, args: argparse.Namespace) -> dict[str, Json]:
    """One case, in its own process: build, then solve; the row of the census."""
    warnings.simplefilter("ignore")
    row: dict[str, Json] = {"name": name}
    t0 = time.perf_counter()
    try:
        case = ZOO[name]()
    except Exception as exc:
        return {**row, "outcome": "unsupported", "reason": f"the port raised {exc!r}"}
    row.update(reference=case.reference, changes=case.changes)
    if case.unsupported:
        return {**row, "outcome": "unsupported", "reason": case.unsupported}
    problem = case.problem
    if problem is None:
        return {**row, "outcome": "unsupported", "reason": "the port states no problem"}
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.pontryagin import derive
    try:
        derive(problem)
    except Exception as exc:
        return {**row, "outcome": "derive", "reason": f"{type(exc).__name__}: {exc}"[:300],
                "build_sec": round(time.perf_counter() - t0, 3)}
    try:
        h = Homotopy(problem, cache_dir=args.cache)
        _ = h.exact_kernels            # build the exact kernels now, outside the solve's clock
    except Exception as exc:
        return {**row, "outcome": "build", "reason": f"{type(exc).__name__}: {exc}"[:300],
                "trace": traceback.format_exc()[-1500:],
                "build_sec": round(time.perf_counter() - t0, 3)}
    row["build_sec"] = round(time.perf_counter() - t0, 3)
    row["policy"] = h.policy_text
    h.solve_seconds = args.cap
    h.active_set_seconds = args.cap
    if args.census_rules:
        from auto_optimal_control import rules
        rules.apply(h)
    n = len(problem.states)
    costates = costate_sampler(args.costates, n, args.half_width)
    final = None
    if problem.free_final_time:
        if case.tf_guess is None:
            return {**row, "outcome": "unsupported", "reason": "free t_f without a guess of it"}
        final = (case.tf_guess / 3, case.tf_guess * 3)
    t1 = time.perf_counter()
    try:
        r = h.solve([], costates, final, seed=args.seed)
    except Exception as exc:
        return {**row, "outcome": "unsolved", "reason": f"raised {type(exc).__name__}: {exc}"[:300],
                "trace": traceback.format_exc()[-1500:],
                "sec": round(time.perf_counter() - t1, 3)}
    row["sec"] = round(time.perf_counter() - t1, 3)
    row["msg"] = r.message[:200]
    row["diagnostics"] = as_json(r.diagnostics)
    if not isinstance(r, HomotopySuccess):
        return {**row, "outcome": "unsolved"}
    assert isinstance(r, HomotopySuccess), r.message
    row.update(outcome="solved", objective=float(r.objective), tf=float(r.solution.tf),
               rel=float((r.objective - case.reference) / max(abs(case.reference), 1e-12)),
               arcs=[str(a)[:80] for a in r.arcs])
    from auto_optimal_control.conjugate import ConjugateTimes, conjugate_times
    try:
        if r.shooting is None:
            raise ValueError("the result has no shooting problem")
        rep = conjugate_times(r.shooting, r.solution.v)
        row["conjugate"] = ({"times": list(rep.times), "fixed_final_state": rep.fixed_final_state,
                             "refuted": rep.local_minimum_refuted}
                            if isinstance(rep, ConjugateTimes) else {"skipped": rep.reason})
    except Exception as exc:
        row["conjugate"] = {"error": repr(exc)[:200]}
    return row


def _child(name: str, args: argparse.Namespace, path: Path) -> None:
    try:
        row = run_case(name, args)
    except BaseException as exc:          # a row even for a crash
        row = {"name": name, "outcome": "crash", "reason": repr(exc)[:300],
               "trace": traceback.format_exc()[-1500:]}
    Path(path).write_text(json.dumps(row))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--cap", type=float, default=60.0, help="solve seconds per case")
    ap.add_argument("--build-cap", type=float, default=900.0,
                    help="seconds for the derivation and compilation of a case")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--census-rules", action="store_true",
                    help="turn on rules.CENSUS_RULES (the arm census's configuration)")
    ap.add_argument("--costates", choices=("box", "sphere"), default="box")
    ap.add_argument("--half-width", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    names = args.cases or list(ZOO)
    tmp = Path(args.out).with_suffix(".parts")
    tmp.mkdir(exist_ok=True)
    ctx = mp.get_context("fork")
    pending: list[str] = list(names)
    running: dict[str, tuple[BaseProcess, float, Path]] = {}
    rows: list[dict[str, Json]] = []
    with Path(args.out).open("w") as fo:
        while pending or running:
            while pending and len(running) < args.workers:
                name = pending.pop(0)
                part = tmp / f"{name}.json"
                part.unlink(missing_ok=True)
                pr = ctx.Process(target=_child, args=(name, args, part))
                pr.start()
                running[name] = (pr, time.time(), part)
            time.sleep(0.5)
            for name, (pr, started, part) in list(running.items()):
                limit = args.build_cap + args.cap + 120
                if pr.is_alive() and time.time() - started < limit:
                    continue
                if pr.is_alive():
                    pr.kill()
                    pr.join()
                    row: dict[str, Json] = {"name": name, "outcome": "build",
                           "reason": f"over {limit:.0f} s in all (killed)"}
                else:
                    pr.join()
                    row = json.loads(part.read_text()) if part.exists() else {
                        "name": name, "outcome": "crash", "reason": f"exit {pr.exitcode}"}
                del running[name]
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                logger.info(f"{name:28s} {row['outcome']:11s} "
                            + (f"{row['sec']:8.2f} s  J {row['objective']:.8g}  ref "
                               f"{row['reference']:.8g}  rel {row['rel']:+.1e}"
                               if row["outcome"] == "solved" else
                               str(row.get("reason") or row.get("msg", ""))[:110]))
    counts: dict[str, int] = {}
    for r in rows:
        outcome = str(r["outcome"])
        counts[outcome] = counts.get(outcome, 0) + 1
    logger.info('%s %s', "outcomes:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
