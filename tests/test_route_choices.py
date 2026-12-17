"""What the route does on its way: weights, ties, merges, births and the first guess."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.policy import SecondaryCost
from auto_optimal_control.problem import OptimalControlProblem, PathConstraint
from auto_optimal_control.route import arc_values, births, numerics, sampling, seeding, structures
from auto_optimal_control.shooting import SingleShooting
from tests.route_stubs import stub_solver

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.pontryagin import PontryaginSystem

# -- tapes ------------------------------------------------------------------------

x, y = sp.symbols("x y", real=True)




def test_the_secondary_weight_is_a_runtime_parameter(kernel_cache: "Path") -> None:
    """Rule R24: the policy's weight is a kernel parameter, at its value unless the
    route moves it."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                 policy=SecondaryCost(), outline_above=0)
    n = len(h.problem.params)
    assert str(h.family.regularized.params[n]) == "w_secondary" and h.family.weight_value == 0.01
    own = np.arange(n, dtype=float)
    zero = np.zeros(h.family.nc)
    assert h.family.regularized_params(own, None, zero)[n] == 0.01
    assert h.family.regularized_params(own, 0.1, zero)[n] == 0.1
    assert h.family.exact_params(own)[n] == 0.01
    assert h.family.eps_at(np.log10(0.01)) is None
    assert h.family.eps_at(-1.0) == pytest.approx(0.1)
    assert h.family.weight_route
    plain = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                     policy="as_stated", outline_above=0)
    assert plain.family.weight_symbol is None and not plain.family.weight_route


@pytest.mark.slow
@pytest.mark.parametrize("taus, t_f", [((2.2, 2.0), 3.656661), ((1.5, 0.4), 4.164857)])
def test_rule_r24_ends_at_the_stated_weight(kernel_cache: "Path", taus: tuple[float, float], t_f: float) -> None:
    """Limits brought in at ten times the weight, which then falls to its value: the
    same answers as the route at the stated weight."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                 policy=SecondaryCost(), outline_above=0)
    h.settings.weight_start = 10
    r = h.solve([1, 1, 1, 1, 1.5, 1.0, 1.0, *taus], ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.diagnostics.rules.get("R24") == 1
    assert r.shooting.params[len(h.problem.params)] == 0.01
    assert isinstance(r, HomotopySuccess), r.message
    assert r.solution.tf == pytest.approx(t_f, abs=2e-6)


def test_a_predicted_arc_past_zero_length_stays_an_arc(kernel_cache: "Path") -> None:
    """An arc predicted to have less than no length stays in the structure."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache, policy=SecondaryCost())
    arcs = [("boundary", 0), ("boundary", 2)]
    values = [(1.0, 0.999, np.zeros(1)), (0.5, 2.0, np.zeros(1))]
    entries, kept = structures.mas_entries(h.at(np.zeros(len(h.problem.params))), arcs, values)
    assert entries == [("enter", 2), ("enter", 0), ("exit", 0), ("exit", 2)]
    assert kept[1][1] > kept[1][0]


def test_axes_with_exactly_tied_moves_solve(kernel_cache: "Path") -> None:
    """Axes whose moves take exactly the same time are solved."""
    # Their saturation corners coincide: integration used to run for ever there. The time
    # of one axis alone is (32 D / J)^(1/3), a little longer with the jerk cost shared.
    with pytest.warns(UserWarning, match="not unique"):
        h = Homotopy(examples.two_axes_min_time(), cache_dir=kernel_cache)
    r = h.solve([1.0, 1.0, 1.0], ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.tries == 0
    assert r.solution.tf == pytest.approx(32 ** (1 / 3), abs=1e-3) and r.solution.tf > 32 ** (1 / 3)


def _ends_at_one(monkeypatch: pytest.MonkeyPatch) -> SingleShooting:
    """A shooting that knows only that it runs from 0 to 1, for the rules' bookkeeping."""
    shoot = SingleShooting.__new__(SingleShooting)
    shoot.t0 = 0.0
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, 1.0))
    return shoot


def test_merging_a_limits_arcs_keeps_another_limits_arc_between_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Merging two arcs of a limit keeps another limit's arc that lies between them."""
    h = stub_solver(orders=(1, 1))
    arcs = [("boundary", 0), ("boundary", 1), ("boundary", 0)]
    values = [(0.2, 0.3, np.zeros(1)), (0.31, 0.6, np.zeros(1)), (0.5, 0.7, np.ones(1))]
    monkeypatch.setattr(arc_values, "arcs_of", lambda shoot, v: (arcs, values))

    shoot = _ends_at_one(monkeypatch)

    (merged, spans), = births.activate(h, shoot, np.zeros(0), [(0, 0.25, 0.55, 1.0)])
    assert merged == [("boundary", 0), ("boundary", 1)]
    assert spans[0][:2] == (0.2, 0.7) and spans[0][2] == pytest.approx([1.0])
    assert spans[1][:2] == (0.31, 0.6)


def test_a_violation_beside_an_arc_is_a_birth_when_the_limit_dips_between(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R26: near an arc of its limit, a violation is its own arc (a birth, Lemma E)
    when the limit is strictly below its level between them; else the arc widens."""
    h = stub_solver(orders=(1,))
    h.settings.holdable_births = h.settings.corner_touches = h.settings.collapsed_touches = False
    arcs, values = [("boundary", 0)], [(0.2, 0.3, np.zeros(1))]
    monkeypatch.setattr(arc_values, "arcs_of", lambda shoot, v: (arcs, values))
    t = np.linspace(0.3, 1.0, 71)
    dip = {"g": np.minimum(-0.1 + 40 * (t - 0.31) ** 2, 0.01)[:, None]}

    shoot = _ends_at_one(monkeypatch)

    before = (np.linspace(0.0, 0.2, 21), np.full((21, 1), -1.0), ())
    monkeypatch.setattr(sampling, "free_samples", lambda solver, shoot, v: [before, (t, dip["g"], ())])
    violation = [(0, 0.35, 0.37, 0.01)]
    (widened, spans), = births.activate(h, shoot, np.zeros(0), violation)
    assert widened == arcs and spans[0][:2] == (0.2, 0.37)
    h.settings.separate_births = True
    (born, spans), = births.activate(h, shoot, np.zeros(0), violation)
    assert born == [("boundary", 0), ("boundary", 0)]
    assert spans[0][:2] == (0.2, 0.3) and spans[1][0] > 0.3
    # The limit stays at its level between them: the arc widens over the violation.
    dip["g"] = np.zeros((71, 1))
    (widened, spans), = births.activate(h, shoot, np.zeros(0), violation)
    assert widened == arcs and spans[0][:2] == (0.2, 0.37)


def test_newton_for_a_guess_accepts_a_stall_near_the_root() -> None:
    """Newton for a guess accepts an iterate that stalls near the root."""
    # A residual that stops falling at 3e-6, the noise of a loose integration: the seed
    # depended on which BLAS kernels rounding happened to favour.
    def noisy(
        v: NDArray[np.float64], with_jacobian: bool,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        r = np.maximum(np.abs(v), 3e-6) * np.sign(v + 1e-300)
        return (r, np.eye(1)) if with_jacobian else r

    assert numerics.damped_newton(noisy, [1.0], 1e-6) is None
    root = numerics.damped_newton(noisy, [1.0], 1e-6, accept=1e-4)
    assert root is not None and abs(root[0]) < 1e-4
    assert numerics.damped_newton(noisy, [1.0], 1e-6, accept=1e-6) is None


def test_the_common_time_shares_the_cost_of_time() -> None:
    """Components that end together share the cost of time, so they end later than alone."""
    # Each path: (T, lam, H), with H = 1 + (the component's part). Alone a component would
    # stop where H = 0; two of them at the same time share it, so they stop later.
    path = [(3.0, None, 0.9), (2.0, None, 0.5), (1.0, None, 0.0)]
    assert seeding.common_time([path]) == pytest.approx(1.0)
    assert seeding.common_time([path, path]) == pytest.approx(2.0)


def test_a_violation_across_a_junction_is_one_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A limit broken on both sides of a junction counts as broken once."""
    h = stub_solver(orders=(1,))
    t1, t2 = np.linspace(0.0, 1.0, 11), np.linspace(1.0, 2.0, 11)
    g1, g2 = (t1 - 0.8)[:, None], (1.2 - t2)[:, None]    # positive from 0.8 to 1.2
    monkeypatch.setattr(sampling, "free_samples", lambda solver, shoot, v: [(t1, g1, ()), (t2, g2, (5,))])
    found = sampling.free_violations(h, SingleShooting.__new__(SingleShooting), np.zeros(0), np.ones(1))
    assert len(found) == 1
    assert found[0][0] == 0 and found[0][1] <= 0.8 and found[0][2] >= 1.2


def test_a_limit_broken_at_the_end_state_is_reported_at_once(kernel_cache: "Path") -> None:
    """An end state that breaks a limit is reported before any solve."""
    t, x, u = sp.symbols("t x u", real=True)
    ell = sp.Symbol("L", positive=True)
    problem = OptimalControlProblem(
        name="limit_below_goal", time=t, states=[x], controls=[u], params=[ell], dynamics=[u],
        running_cost=u ** 2 / 2, initial_state=[0], final_state={x: 1}, final_time=1,
        path_constraints=[PathConstraint(x - ell, "x_max")])
    h = Homotopy(problem, cache_dir=kernel_cache)
    r = h.solve([0.5], ([-5], [5]))
    assert not isinstance(r, HomotopySuccess) and "the final state violates x_max by 0.5" in r.message
    assert h.solve([1.5], ([-5], [5])).exact


@pytest.mark.slow
def test_the_arm_solves_with_overlapping_limits(
    arm_kernels: "tuple[PontryaginSystem, Kernels]", kernel_cache: "Path",
) -> None:
    """The arm is solved where two torque limits are held at once."""
    # Tightened on three joints at once: arcs overlap, and the torques hold at their limits.
    h = Homotopy(examples.six_joint_arm(), cache_dir=kernel_cache)
    duration, qf = 1.0, np.array([1.0, -1.0, 0.8, 1.0, -0.8, 1.0])
    limits = [18.8, 66.5, 20.4, 2.0, 0.2, 0.01]
    r = h.solve([duration, *np.zeros(6), *qf, *limits], ([-50] * 18, [50] * 18))
    assert isinstance(r, HomotopySuccess) and any(kind == "enter" for kind, _ in r.arcs)
    tr = r.shooting.trajectory(r.solution.v, n_points=2001)
    assert np.max(tr.g) < 1e-7
    assert r.objective > 360 * qf @ qf / duration ** 5
