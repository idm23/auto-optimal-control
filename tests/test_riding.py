"""Arcs ridden at run time: they agree with the symbolic ones, hold their bounds and solve."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.build import build_kernels
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.kernels.kernel_types import HeldPropagationSuccess, expect_success
from auto_optimal_control.policy import SecondaryCost, analyze
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import Box, OptimalControlProblem
from auto_optimal_control.robot import SIX_JOINT_LINKS, jerk_controlled_arm
from auto_optimal_control.shooting import Tolerances

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.build import Kernels

# -- kernels ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def two_ways(kernel_cache: "Path") -> "tuple[Kernels, Kernels]":
    """The two-link arm's kernels both ways: symbolic arcs and arcs solved at run time."""
    problem = examples.two_link_arm()
    symbolic = derive(problem)
    numeric = derive(problem, outline_above=0, simultaneous=2)
    assert symbolic.riding is None and numeric.riding is not None
    return (build_kernels(symbolic, name="arm_symbolic", cache_dir=kernel_cache),
            build_kernels(numeric, name="arm_numeric", cache_dir=kernel_cache))


PARAMS = [1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 0.5, 0.5]


def _close(a: float | NDArray[np.float64], b: float | NDArray[np.float64], rel: float = 1e-11) -> None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.max(np.abs(a - b)) <= rel * (1 + np.max(np.abs(a)))


@pytest.mark.slow
def test_run_time_arcs_agree_with_symbolic_ones(two_ways: "tuple[Kernels, Kernels]") -> None:
    """Arcs assembled at run time agree with the symbolic ones."""
    ks, kn = two_ways
    assert ks.BOUNDARY_SETS == kn.BOUNDARY_SETS
    rng = np.random.default_rng(1)
    for arc in range(4 + len(ks.BOUNDARY_SETS)):
        for _ in range(10):
            z = rng.uniform(-2, 2, ks.N_Z)
            for name in ("boundary_rhs", "boundary_jacobian", "boundary_control",
                         "boundary_multiplier", "boundary_hamiltonian"):
                _close(getattr(ks, name)(arc, 0.3, z, PARAMS), getattr(kn, name)(arc, 0.3, z, PARAMS))
            _close(ks.boundary_multiplier_gradient(arc, 0.3, z, PARAMS)[1],
                   kn.boundary_multiplier_gradient(arc, 0.3, z, PARAMS)[1])
            _close(ks.hamiltonian_gradient(0.3, z, PARAMS, boundary=arc)[1],
                   kn.hamiltonian_gradient(0.3, z, PARAMS, boundary=arc)[1])


@pytest.mark.slow
def test_outlined_free_arc_kernels_agree_with_symbolic_ones(two_ways: "tuple[Kernels, Kernels]") -> None:
    """The outlined kernels of a free arc agree with the symbolic ones."""
    ks, kn = two_ways
    rng = np.random.default_rng(2)
    for _ in range(10):
        z = rng.uniform(-2, 2, ks.N_Z)
        _close(ks.constraint(0.3, z, PARAMS), kn.constraint(0.3, z, PARAMS))
        _close(ks.rhs(0.3, z, PARAMS), kn.rhs(0.3, z, PARAMS))
        for c in range(4):
            for a, b in zip(ks.tangency_gradient(c, 0.3, z, PARAMS),
                            kn.tangency_gradient(c, 0.3, z, PARAMS), strict=True):
                _close(a, b)


def test_large_limits_share_roots_and_list_every_set() -> None:
    """The two sides of a torque limit share a root, and every set of limits is listed."""
    pmp = derive(jerk_controlled_arm(SIX_JOINT_LINKS))
    assert pmp.riding is not None
    assert pmp.riding.root_of == (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
    assert pmp.riding.sign_of[:2] == (1, -1)
    assert len(pmp.boundary_sets) + 12 == 3 ** 6 - 1     # one side of each joint, or neither


def test_what_run_time_arcs_cannot_take_is_reported() -> None:
    """A problem run-time arcs do not cover says why."""
    problem = jerk_controlled_arm(SIX_JOINT_LINKS)
    q1 = problem.states[0]
    bounded = OptimalControlProblem(
        name="state_bound", time=problem.time, states=problem.states, controls=problem.controls,
        params=problem.params, dynamics=problem.dynamics, running_cost=problem.running_cost,
        initial_state=dict(problem.initial_state), terminal_constraints=problem.terminal_constraints,
        final_time=problem.final_time, path_constraints=problem.path_constraints,
        control_sets=[Box(problem.controls[0], -1 - q1 ** 2, 1 + q1 ** 2)])
    pmp = derive(bounded)
    assert pmp.riding is None
    assert all(c.boundary is None and "free of the states" in c.unsupported
               for c in pmp.path_constraints)


@pytest.fixture(scope="module")
def clipped_two_ways(kernel_cache: "Path") -> "tuple[Kernels, Kernels]":
    """The minimum-time two-link arm with its jerk cost, both ways: jerks clipped on a line."""
    stated = examples.two_link_arm_min_time()
    problem = SecondaryCost(0.01).apply(stated, analyze(stated))
    return (build_kernels(derive(problem), name="clipped_symbolic", cache_dir=kernel_cache),
            build_kernels(derive(problem, outline_above=0, simultaneous=2), name="clipped_numeric",
                          cache_dir=kernel_cache))


@pytest.mark.slow
def test_bounded_jerks_at_run_time_agree_with_the_clipped_law(clipped_two_ways: "tuple[Kernels, Kernels]") -> None:
    """Bounded jerks on run-time arcs agree with the clipped control law."""
    ks, kn = clipped_two_ways
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0])
    rng = np.random.default_rng(3)
    at_a_bound = compared = 0
    for arc in range(4):
        for _ in range(60):
            z = rng.uniform(-1.5, 1.5, ks.N_Z)
            z[ks.N_STATES:] *= rng.choice([0.01, 0.05, 0.3])
            try:
                kn.boundary_control(arc, 0.3, z, p)
            except RuntimeError:
                continue                   # no jerks within their bounds ride this limit here
            u = ks.boundary_control(arc, 0.3, z, p)
            compared += 1
            at_a_bound += np.any(np.abs(np.abs(u) - 1.0) < 1e-12)
            _close(u, kn.boundary_control(arc, 0.3, z, p))
            _close(ks.boundary_rhs(arc, 0.3, z, p), kn.boundary_rhs(arc, 0.3, z, p))
            _close(ks.boundary_jacobian(arc, 0.3, z, p), kn.boundary_jacobian(arc, 0.3, z, p))
            _close(ks.boundary_multiplier(arc, 0.3, z, p), kn.boundary_multiplier(arc, 0.3, z, p))
    assert compared > 100 and at_a_bound > 50


@pytest.mark.slow
def test_held_set_events_follow_the_riding_in_fewer_steps(clipped_two_ways: "tuple[Kernels, Kernels]") -> None:
    """With held-set events a boundary arc's flow and STM are those of stepping across
    the riding's kinks, closer to a tight reference, in fewer evaluations; an arc whose
    held set does not change is integrated as before, and kernels without run-time
    riding ignore the option."""
    ks, kn = clipped_two_ways
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0])
    rng = np.random.default_rng(3)
    nfev_old = nfev_new = changed = unchanged = 0
    err_old: list[float] = []
    err_new: list[float] = []
    for arc in range(4):
        for _ in range(40):
            z = rng.uniform(-1.5, 1.5, ks.N_Z)
            z[ks.N_STATES:] *= rng.choice([0.01, 0.05, 0.3])
            try:
                kn.boundary_control(arc, 0.3, z, p)
                a = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, stm=True, rtol=1e-12, atol=1e-12))
            except RuntimeError:
                continue
            b = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, stm=True,
                                                     rtol=1e-12, atol=1e-12))
            assert isinstance(b, HeldPropagationSuccess)          # no fallback
            np.testing.assert_allclose(b.z, a.z, rtol=0, atol=1e-9)
            a_stm, b_stm = a.stm, b.stm
            assert a_stm is not None and b_stm is not None
            if not b.held_resets:
                unchanged += 1
                np.testing.assert_allclose(b_stm, a_stm, rtol=0, atol=1e-10)
                continue
            changed += 1
            nfev_old += a.nfev
            nfev_new += b.nfev
            ref = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, stm=True,
                                        rtol=1e-14, atol=1e-15)).stm
            assert ref is not None
            err_old.append(float(np.max(np.abs(a_stm - ref))))
            err_new.append(float(np.max(np.abs(b_stm - ref))))
    assert changed >= 10 and unchanged >= 10
    assert nfev_new < 0.5 * nfev_old
    assert np.median(err_new) < 0.1 * np.median(err_old) and max(err_new) < 1e-8
    z = np.zeros(ks.N_Z)
    assert not isinstance(ks.propagate_boundary(0, 0.0, z, 0.1, p, held_events=True), HeldPropagationSuccess)


@pytest.mark.slow
def test_held_guards_tested_inside_steps_find_a_saturation_within_one_step(
    clipped_two_ways: "tuple[Kernels, Kernels]",
) -> None:
    """Rule R78 (Lemma HE): a control that reaches its bound and leaves it within one step
    gives its guard two roots there, which the step's ends cancel. The held set then
    stays fixed, and the flow leaves the riding law: here by 1e-2 on one arc, at a
    tolerance whose steps are long enough. With the guards also tested inside each step,
    the flow is the riding law's, and the state alone and the state with its STM, which
    step differently, see the same held-set changes."""
    _, kn = clipped_two_ways
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0])
    rng = np.random.default_rng(3)
    loose = Tolerances(rtol=1e-6, atol=1e-6)
    lost = compared = 0
    for arc in range(4):
        for _ in range(200):
            z = rng.uniform(-1.5, 1.5, kn.N_Z)
            z[kn.N_STATES:] *= rng.choice([0.01, 0.05, 0.3])
            try:
                kn.boundary_control(arc, 0.3, z, p)
                # Without events the riding program is solved at every evaluation: the law.
                ref = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, rtol=1e-13, atol=1e-14))
            except RuntimeError:
                continue
            ends = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True,
                                                        rtol=loose.rtol, atol=loose.atol))
            inner = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, held_interior=4,
                                                         rtol=loose.rtol, atol=loose.atol))
            inner_stm = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, held_interior=4,
                                              stm=True, rtol=loose.rtol, atol=loose.atol))
            if not (isinstance(ends, HeldPropagationSuccess) and isinstance(inner, HeldPropagationSuccess)
                    and isinstance(inner_stm, HeldPropagationSuccess)):
                continue                   # fell back to the integration without events
            n_ends, n_inner = ends.held_resets, inner.held_resets
            compared += 1
            assert n_inner == inner_stm.held_resets
            assert np.abs(inner.z - ref.z).max() < 1e-5
            lost += (n_inner > n_ends and np.abs(ends.z - ref.z).max() > 1e-3)
    assert compared > 400 and lost >= 1


def test_the_decoupled_tangent_gives_the_riding_stm(clipped_two_ways: "tuple[Kernels, Kernels]") -> None:
    """Rule R75: with ``tangent_rtol`` the boundary arc's state is integrated alone (the
    same as without the STM, bit for bit) and its STM comes from FNI's decoupled
    tangent propagator, its error set by the tangent's tolerance, across held-set changes
    too. (These arcs are long, half a second; the arm's, between events, are short.)"""
    ks, kn = clipped_two_ways
    p = np.array([1, 1, 1, 1, 1.5, 1, 1.0, 2.2, 2.0])
    rng = np.random.default_rng(3)
    checked = changed = 0
    for arc in range(4):
        for _ in range(40):
            z = rng.uniform(-1.5, 1.5, ks.N_Z)
            z[ks.N_STATES:] *= rng.choice([0.01, 0.05, 0.3])
            try:
                kn.boundary_control(arc, 0.3, z, p)
                ref = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, stm=True,
                                            rtol=1e-13, atol=1e-13))
            except RuntimeError:
                continue
            plain = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True,
                                          rtol=1e-10, atol=1e-10))
            ref_stm = ref.stm
            assert ref_stm is not None
            scale = np.abs(ref_stm).max()
            for tol, bound in ((1e-4, 5e-6), (1e-5, 1e-6)):
                t = expect_success(kn.propagate_boundary(arc, 0.3, z, 0.8, p, held_events=True, stm=True,
                                          rtol=1e-10, atol=1e-10, tangent_rtol=tol))
                assert np.array_equal(t.z, plain.z)
                assert isinstance(t, HeldPropagationSuccess) and t.tangent is not None and t.tangent.pieces >= 1
                t_stm = t.stm
                assert t_stm is not None
                assert np.abs(t_stm - ref_stm).max() < bound * scale
            checked += 1
            changed += isinstance(t, HeldPropagationSuccess) and bool(t.held_resets)
    assert checked >= 20 and changed >= 5


@pytest.mark.slow
@pytest.mark.parametrize("taus, t_f", [((2.2, 2.0), 3.656661), ((1.5, 0.4), 4.164857)])
def test_minimum_time_through_run_time_arcs(kernel_cache: "Path", taus: tuple[float, float], t_f: float) -> None:
    """A minimum-time motion is solved on run-time arcs."""
    # The same answers as the symbolic route: the benchmark's times, seeded with no draws.
    with pytest.warns(UserWarning, match="not unique"):
        h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache, outline_above=0)
    assert h.family.kr.system.riding is not None
    r = h.solve([1, 1, 1, 1, 1.5, 1.0, 1.0, *taus], ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.tries == 0
    assert r.solution.tf == pytest.approx(t_f, abs=2e-6)
