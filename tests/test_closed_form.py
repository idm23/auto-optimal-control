"""Free arcs of integrator chains in closed form (rule R23, Lemma T)."""

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.build import build_kernels
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.kernels.closed_form import IntegratorChains
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.policy import SecondaryCost, analyze
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.shooting import MultiArcShooting

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.numeric import NumericSystem
    from auto_optimal_control.pontryagin import PontryaginSystem


@pytest.fixture(scope="module")
def s_curve(kernel_cache: "Path") -> "Kernels":
    """Kernels of the jerk-limited move with a secondary cost."""
    stated = examples.jerk_limited_move()
    problem = SecondaryCost(0.01).apply(stated, analyze(stated))
    return build_kernels(derive(problem), name="s_curve_clipped", cache_dir=kernel_cache)


@pytest.fixture(scope="module")
def two_link(kernel_cache: "Path") -> "Kernels":
    """Kernels of the two-link arm in minimum time, up to two limits held at once."""
    stated = examples.two_link_arm_min_time()
    problem = SecondaryCost(0.01).apply(stated, analyze(stated))
    return build_kernels(derive(problem, outline_above=0, simultaneous=2),
                         name="clipped_numeric", cache_dir=kernel_cache)


def _agree(
    k: "Kernels", p: NDArray[np.float64], scales: NDArray[np.float64], n_trials: int, seed: int,
) -> NDArray[np.float64]:
    chains, why = IntegratorChains.certify(k.system)
    assert chains is not None, why
    rng = np.random.default_rng(seed)
    worst = np.zeros(4)
    for _ in range(n_trials):
        z0 = rng.uniform(-1, 1, len(scales)) * scales
        tau = rng.choice([-1, 1]) * rng.uniform(0.05, 1.0)
        r = expect_success(k.propagate(0.0, z0, tau, p, stm=True, cost=True, rtol=1e-13, atol=1e-13,
                        constraint_events=False))
        c = expect_success(chains.propagate(0.0, z0, tau, p, stm=True, cost=True))
        c_stm, r_stm, c_cost, r_cost = c.stm, r.stm, c.cost, r.cost
        assert c_stm is not None and r_stm is not None and c_cost is not None and r_cost is not None
        worst = np.maximum(worst, [np.abs(c.z - r.z).max(), np.abs(c_stm - r_stm).max(),
                                   np.abs(c.dz_dt1 - r.dz_dt1).max(), abs(c_cost - r_cost)])
    return worst


def test_one_axis_agrees_with_the_integration_both_ways(s_curve: "Kernels") -> None:
    """The S-curve axis: one chain of three. The closed form and the integrated arc
    agree to the integration's own error, forward and backward, saturated or not."""
    p = np.array([1.0, 0.3, 1.0, 2.0] + [0.0] * (len(s_curve.system.params) - 4))
    worst = _agree(s_curve, p, np.array([1, 1, 1, 1, 2, 0.05]), 200, 0)
    assert worst[0] < 1e-12 and worst[1] < 1e-9 and worst[2] < 1e-11 and worst[3] < 1e-12


def test_two_link_arm_agrees_with_the_integration(two_link: "Kernels") -> None:
    """Two chains with their torque limits beside: the free arc ignores the limits."""
    k = two_link
    chains, _ = IntegratorChains.certify(k.system)
    assert chains is not None
    assert sorted(map(sorted, chains.chains.tolist())) == [[0, 2, 4], [1, 3, 5]]
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0] + [0.0] * (len(k.system.params) - 9))
    worst = _agree(k, p, np.array([1] * 6 + [1, 1, 2, 2, 0.05, 0.05]), 100, 1)
    assert worst[0] < 1e-11 and worst[1] < 1e-8 and worst[2] < 1e-10


def test_the_compiled_flow_is_the_numpy_flow(two_link: "Kernels", kernel_cache: "Path") -> None:
    """The C flow and the NumPy flow are the same formulas: they agree to round-off."""
    chains, _ = IntegratorChains.certify(two_link.system)
    ref, _ = IntegratorChains.certify(two_link.system)
    assert chains is not None
    assert chains.use_compiled(kernel_cache)
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0] + [0.0] * (len(two_link.system.params) - 9))
    rng = np.random.default_rng(5)
    for _ in range(100):
        z0 = rng.uniform(-1, 1, 12) * np.array([1] * 6 + [1, 1, 2, 2, 0.05, 0.05])
        tau = rng.choice([-1, 1]) * rng.uniform(0.01, 1.0)
        assert chains is not None
        a = expect_success(chains.propagate(0.0, z0, tau, p, stm=True, cost=True))
        assert ref is not None
        b = expect_success(ref.propagate(0.0, z0, tau, p, stm=True, cost=True))
        a_stm, b_stm, a_cost, b_cost = a.stm, b.stm, a.cost, b.cost
        assert a_stm is not None and b_stm is not None and a_cost is not None and b_cost is not None
        for x, y in ((a.z, b.z), (a_stm, b_stm), (a.dz_dt1, b.dz_dt1)):
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-13)
        assert abs(a_cost - b_cost) < 1e-12


def test_the_certificate_refuses_what_it_does_not_cover(
    compiled: "Mapping[str, tuple[PontryaginSystem, NumericSystem, Kernels]]",
) -> None:
    """Bang-bang jerks (H linear in u), and dynamics that are not chains."""
    assert IntegratorChains.certify(compiled["jerk_limited_move"][0])[0] is None
    for name in ("min_time", "zermelo"):
        assert IntegratorChains.certify(compiled[name][0])[0] is None


def test_a_solve_is_the_same_with_closed_free_arcs(kernel_cache: "Path") -> None:
    """The S-curve with both acceleration limits, solved both ways."""
    out = []
    for on in (False, True):
        before = MultiArcShooting.closed_free_default
        MultiArcShooting.closed_free_default = on
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache,
                             policy=SecondaryCost(), outline_above=0)
                r = h.solve([1.0, 0.3, 1.0, 2.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
        finally:
            MultiArcShooting.closed_free_default = before
        assert isinstance(r, HomotopySuccess) and isinstance(r.shooting, MultiArcShooting)
        assert (r.shooting.chains is not None) == on
        out.append((float(r.solution.tf), r.arcs))
    assert out[0][1] == out[1][1]
    assert abs(out[0][0] - out[1][0]) < 1e-10


@pytest.mark.slow
def test_rule_r60_arcs_on_chain_states_are_the_pinned_free_flow(kernel_cache: "Path") -> None:
    """Lemma T'': riding rate or position limits (orders 2 and 3) holds those chains'
    jerks at 0 and leaves the costates' equations free, so the integrated riding arc is
    the closed-form free flow with those chains' bounds at [0, 0]."""
    stated = examples.two_link_arm_min_time(rate_limits=True, position_limits=True)
    problem = SecondaryCost(0.01).apply(stated, analyze(stated))
    k = build_kernels(derive(problem, outline_above=0, simultaneous=2),
                      name="clipped_numeric_joint_limits", cache_dir=kernel_cache)
    chains, why = IntegratorChains.certify(k.system)
    assert chains is not None, why
    names = list(k.CONSTRAINT_NAMES)
    pinned = dict(zip(names, chains.pinned_of, strict=True))
    assert all(j is None for n, j in pinned.items() if n.startswith("tau"))
    assert all(j is not None for n, j in pinned.items() if not n.startswith("tau"))
    p = np.ones(len(k.system.params))
    rng = np.random.default_rng(3)
    checked = 0
    for c in range(k.N_CONSTRAINTS + len(k.BOUNDARY_SETS)):
        ids = list(k.arc_constraints(c))
        held = [pinned[names[i]] for i in ids]
        pins = tuple(sorted({h for h in held if h is not None}))
        if None in held:                 # a limit that pins no control
            continue
        z0 = rng.uniform(-0.5, 0.5, k.N_Z)
        tau = rng.choice([-1, 1]) * rng.uniform(0.05, 0.5)
        r = expect_success(k.propagate_boundary(c, 0.0, z0, tau, p, stm=True, rtol=1e-13, atol=1e-13))
        f = expect_success(chains.propagate(0.0, z0, tau, p, stm=True, pinned=pins))
        f_stm, r_stm = f.stm, r.stm
        assert f_stm is not None and r_stm is not None
        assert np.abs(f.z - r.z).max() < 1e-11
        assert np.abs(f_stm - r_stm).max() < 1e-8 * max(1.0, np.abs(r_stm).max())
        checked += 1
    assert checked >= 4
