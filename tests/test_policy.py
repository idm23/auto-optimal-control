"""Degenerate problems found from the statement, and the policies that make them unique."""

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.policy import IllPosedProblemError, Lexicographic, SecondaryCost, analyze, resolve
from auto_optimal_control.pontryagin import BoundaryArc
from auto_optimal_control.problem import Box, OptimalControlProblem

if TYPE_CHECKING:
    from pathlib import Path

DEGENERATE = {"two_link_arm_min_time", "two_axes_min_time"}


@pytest.mark.parametrize("name", list(examples.all_examples()))
def test_only_the_degenerate_examples_are_flagged(name: str) -> None:
    """The analysis flags the degenerate examples and no others."""
    a = analyze(examples.all_examples()[name])
    assert a.degenerate == (name in DEGENERATE), str(a)


def test_two_axes_are_separable_and_both_slack() -> None:
    """Two axes separate, and either may be the one with time to spare."""
    a = analyze(examples.two_axes_min_time())
    assert a.degenerate and a.separable and a.pure_minimum_time
    assert [c.controls for c in a.controlled] == [(sp.Symbol("j1", real=True),),
                                                  (sp.Symbol("j2", real=True),)]
    assert len(a.slack) == 2 and not a.linked_by


def test_torque_limits_link_the_arm_joints_but_do_not_remove_the_freedom() -> None:
    """The arm's torque limits link its joints, and the motion is still not unique."""
    a = analyze(examples.two_link_arm_min_time())
    assert a.degenerate and not a.separable
    assert set(a.linked_by) == {"tau1_max", "tau1_min", "tau2_max", "tau2_min"}
    assert "only while they are active" in str(a)


def test_one_axis_in_minimum_time_is_fine() -> None:
    """One axis in minimum time is not degenerate."""
    a = analyze(examples.jerk_limited_move())
    assert not a.degenerate and len(a.controlled) == 1 and a.time_priced


def _axes(
    cost: Callable[[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol], int | sp.Expr],
    final_time: int | None = None,
    coupled: bool = False,
) -> OptimalControlProblem:
    t = sp.Symbol("t", real=True)
    x1, v1, x2, v2, u1, u2 = sp.symbols("x1 v1 x2 v2 u1 u2", real=True)
    return OptimalControlProblem(
        time=t, states=[x1, v1, x2, v2], controls=[u1, u2],
        dynamics=[v1, u1, v2, u2 + (x1 if coupled else 0)], running_cost=cost(u1, u2, x1, x2),
        initial_state=[0] * 4, final_state={x1: 1, v1: 0, x2: 1, v2: 0},
        final_time=final_time, control_sets=[Box(u1, -1, 1), Box(u2, -1, 1)])


def test_rules() -> None:
    """The analysis tells degenerate problems from those that only look it."""
    # Coupled through the dynamics: one component, so minimum time is fine.
    assert not analyze(_axes(lambda u1, u2, x1, x2: 1, coupled=True)).degenerate
    # Each axis priced: unique.
    assert not analyze(_axes(lambda u1, u2, x1, x2: 1 + u1 ** 2 + u2 ** 2)).degenerate
    # Fixed time, axis 2 in no cost term: any feasible motion of it is optimal.
    a = analyze(_axes(lambda u1, u2, x1, x2: u1 ** 2, final_time=3))
    assert a.degenerate and [c.controls for c in a.slack] == [(sp.Symbol("u2", real=True),)]
    assert "no cost term involves the controls u2" in str(a)
    # A cost term on both axes couples and prices them.
    assert not analyze(_axes(lambda u1, u2, x1, x2: (x1 - x2) ** 2, final_time=3)).degenerate


def test_unbounded_linear_control_is_flagged() -> None:
    """An unbounded control that enters linearly is flagged."""
    t, x, v, u = sp.symbols("t x v u", real=True)
    p = OptimalControlProblem(time=t, states=[x, v], controls=[u], dynamics=[v, u],
                              running_cost=1, initial_state=[0, 0], final_state={x: 1, v: 0})
    a = analyze(p)
    assert a.unbounded == (u,) and a.degenerate
    # The secondary cost makes the Hamiltonian convex in it.
    q = SecondaryCost(0.1).apply(p, a)
    assert sp.simplify(q.running_cost - (1 + 0.1 * u ** 2 / 2)) == 0
    with pytest.raises(ValueError, match="unbounded"):
        Lexicographic().check(a)


def test_secondary_cost_scales_each_control_by_its_bound() -> None:
    """The secondary cost measures each control against its bound."""
    p = examples.two_link_arm_min_time()
    q = SecondaryCost(0.01).apply(p, analyze(p))
    j1, j2 = p.controls
    jmax = next(s for s in p.params if s.name == "j_max")
    assert sp.simplify(q.running_cost - 1 - 0.01 * (j1 ** 2 + j2 ** 2) / jmax ** 2 / 2) == 0


def test_resolve() -> None:
    """Each policy's name gives its policy, and an unknown one is refused."""
    a = analyze(examples.two_axes_min_time())
    assert isinstance(resolve("auto", a), SecondaryCost)
    assert resolve("as_stated", a) is None
    with pytest.raises(IllPosedProblemError, match="Choose a policy"):
        resolve("strict", a)
    with pytest.raises(ValueError, match="policy must be"):
        resolve("fastest", a)
    fine = analyze(examples.jerk_limited_move())
    assert resolve("auto", fine) is None and resolve("strict", fine) is None


def test_lexicographic_stages_split_the_axes() -> None:
    """The lexicographic stages give each axis a problem of its own."""
    p = examples.two_axes_min_time()
    parts, final = Lexicographic(0.05).stages(p, analyze(p))
    assert [idx for _, idx in parts] == [[0, 1, 2], [3, 4, 5]]
    for sub, _idx in parts:
        assert sub.free_final_time and len(sub.states) == 3 and len(sub.terminal_constraints) == 3
        assert not analyze(sub).degenerate
    assert not final.free_final_time and final.final_time == final.params[-1]
    with pytest.raises(ValueError, match="link the components"):
        Lexicographic().stages(examples.two_link_arm_min_time(),
                               analyze(examples.two_link_arm_min_time()))


def test_homotopy_warns_when_it_applies_the_default() -> None:
    """A solve that applies the default policy says so in a warning."""
    with pytest.warns(UserWarning, match="Applied the default policy"):
        h = Homotopy(examples.two_axes_min_time())
    assert isinstance(h.policy, SecondaryCost) and h.problem is not h.stated
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = Homotopy(examples.two_axes_min_time(), policy=SecondaryCost(0.1))
        assert "0.1" in h.policy_text
        h = Homotopy(examples.jerk_limited_move())
        assert h.policy is None and h.problem is h.stated
    with pytest.raises(IllPosedProblemError):
        Homotopy(examples.two_axes_min_time(), policy="strict")


T1 = (32 * 10.0) ** (1 / 3)        # axis 1 alone: (32 D1 / J)^(1/3)


@pytest.mark.slow
def test_two_axes_secondary_cost_approaches_the_minimum_time() -> None:
    """The final time approaches the minimum as the secondary cost's weight falls."""
    h = Homotopy(examples.two_axes_min_time(), policy=SecondaryCost(1e-3))
    r = h.solve([1.0, 10.0, 2.0], ([-3] * 6, [3] * 6), (2.0, 20.0))
    assert isinstance(r, HomotopySuccess) and "secondary cost" in r.policy
    assert 0 < r.solution.tf - T1 < 1e-5


@pytest.mark.slow
def test_two_axes_lexicographic_is_bang_bang_then_quintic() -> None:
    """The slow axis moves bang-bang, and the other along a quintic in the same time."""
    h = Homotopy(examples.two_axes_min_time(), policy=Lexicographic(0.01))
    r = h.solve([1.0, 10.0, 2.0], ([-3] * 6, [3] * 6), (2.0, 20.0))
    assert isinstance(r, HomotopySuccess) and len(r.stages) == 2
    assert isinstance(r.stages[0], HomotopySuccess)
    assert r.stages[0].solution.tf == pytest.approx(T1, rel=1e-10)
    assert isinstance(r.stages[1], HomotopySuccess)
    assert r.stages[1].solution.tf == pytest.approx(4.0, rel=1e-10)     # (32 * 2)^(1/3)
    assert r.solution.tf == pytest.approx(1.01 * T1, rel=1e-12)
    assert isinstance(r, HomotopySuccess)
    tr = r.shooting.trajectory(r.solution.v, n_points=2001)
    s = tr.t / tr.t[-1]
    # The slack axis, minimizing its jerk energy in the time given, is the quintic.
    assert np.abs(tr.z[:, 3] - 2.0 * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)).max() < 1e-9
    assert np.abs(tr.u[:, 0]).max() <= 1.0 + 1e-12


def test_riding_a_torque_limit_keeps_the_jerks_within_their_bounds() -> None:
    """One limit ridden with two bounded controls leaves a line of controls; the
    law is the best point on it within the box, and mu the multiplier of the
    rows of the controls off their bounds (Karush-Kuhn-Tucker)."""
    p0 = examples.two_link_arm_min_time()
    p = SecondaryCost().apply(p0, analyze(p0))
    from auto_optimal_control.pontryagin import derive
    pmp = derive(p)
    p_mat = [1, 1, 1, 1, 1.5, 1.0, 1.0, 2.5, 0.9]
    rng = np.random.default_rng(1)
    mu_s = sp.Symbol("mu_check")
    for sc in (pmp.path_constraints[0], pmp.path_constraints[2]):
        arc, gq = sc.boundary, sc.derivatives[-1]
        assert isinstance(arc, BoundaryArc)
        args = list(pmp.z) + list(p.params)
        law = sp.lambdify(args, [arc.control[c] for c in p.controls])
        mu = sp.lambdify(args, arc.multiplier)
        ell = (p.running_cost + sum(lam * f for lam, f in zip(pmp.costates, p.dynamics, strict=True))
               + mu_s * gq)
        rate = sp.lambdify(args + list(p.controls), gq)
        grad = sp.lambdify(args + list(p.controls) + [mu_s],
                           [sp.diff(ell, c) for c in p.controls])
        clipped = infeasible = 0
        for _ in range(500):
            z = rng.uniform(-1, 1, 12) * np.r_[[1.0] * 6, [0.05] * 6]
            u = np.array(law(*z, *p_mat))
            if np.abs(u).max() > 1 + 1e-12:
                infeasible += 1        # no point of the line within the box
                continue
            at = np.abs(np.abs(u) - 1) < 1e-12
            clipped += at.any()
            assert abs(rate(*z, *p_mat, *u)) < 1e-9
            gr = np.array(grad(*z, *p_mat, *u, mu(*z, *p_mat)))
            assert np.all(np.abs(gr[~at]) < 1e-9)
            # At a bound, H + mu g^(q) decreases outward: the bound is what holds u.
            assert np.all(gr[at] * np.sign(u[at]) <= 1e-9)
        assert clipped > 100 and infeasible < 10


ARM = [1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0]     # m1, m2, l1, l2, q1f, q2f, j_max


@pytest.mark.slow
@pytest.mark.parametrize("tau, arcs", [((100.0, 100.0), ()),
                                       ((2.2, 2.0), ("tau1_max", "tau1_min")),
                                       ((1.5, 0.4), ("tau2_max", "tau1_min", "tau2_min"))])
def test_two_link_arm_in_minimum_time(tau: tuple[float, float], arcs: Sequence[str], kernel_cache: "Path") -> None:
    """The two-link arm in minimum time is solved under the default policy."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache)
    r = h.solve(ARM + list(tau), ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and "secondary cost" in r.policy
    assert tuple(dict.fromkeys(name for _, name in r.arcs)) == arcs
    assert isinstance(r, HomotopySuccess)
    tr = r.shooting.trajectory(r.solution.v, n_points=4001)
    m1, m2, l1, l2 = ARM[:4]
    q2, w1, w2, a1, a2 = tr.z[:, 1:6].T
    tau1, tau2 = examples.two_link_arm_torques(m1, m2, l1, l2, q2, w1, w2, a1, a2)
    assert np.abs(tr.u).max() <= 1 + 1e-9
    assert np.abs(tau1).max() <= tau[0] + 1e-8 and np.abs(tau2).max() <= tau[1] + 1e-8
    # Jerk alone limits joint 1 to (32 q1f / j_max)^(1/3); torque limits only slow it.
    assert r.solution.tf > (32 * 1.5) ** (1 / 3)
    if not arcs:
        assert isinstance(r, HomotopySuccess)
        assert r.solution.tf == pytest.approx((32 * 1.5) ** (1 / 3), rel=1e-3)
