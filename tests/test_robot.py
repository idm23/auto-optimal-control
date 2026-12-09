"""Tapes, the run-time riding kernels, and a six-joint arm."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from hybrid_variational_compiler import Graph as Tape
from hybrid_variational_compiler import Outlined, Unsupported
from numpy.typing import NDArray

from auto_optimal_control import examples, homotopy
from auto_optimal_control.build import build_kernels
from auto_optimal_control.expressions import substitute
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.kernel_types import HeldPropagationSuccess, expect_success
from auto_optimal_control.numeric import NumericSystem
from auto_optimal_control.policy import SecondaryCost, analyze
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.robot import GRAVITY, SIX_JOINT_LINKS, jerk_controlled_arm, joint_torques, link_frames
from auto_optimal_control.shooting import SingleShooting, Tolerances

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.pontryagin import PontryaginSystem
    from auto_optimal_control.robot import Link

# -- tapes ------------------------------------------------------------------------

x, y = sp.symbols("x y", real=True)
EXPRESSIONS = [
    x * y + sp.sin(x) ** 2 * sp.cos(y) - 3,
    sp.exp(x * y) / (1 + x ** 2),
    sp.log(1 + x ** 2) * sp.tan(y / 4) - x ** -3,
    (1 + x ** 2) ** sp.Rational(3, 2) * y,
    -(x + y) * (x - y) + (y - x) ** 3,
]


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_tape_values_and_derivatives_match_sympy(expr: sp.Expr) -> None:
    tape = Tape()
    step = tape.from_sympy(expr)
    point = {"x": 0.7, "y": -1.3}
    subs = {x: 0.7, y: -1.3}
    assert tape.evaluate([step], point)[0] == pytest.approx(float(expr.subs(subs)), rel=1e-13)
    forward = [tape.diff(step, n) for n in "xy"]
    reverse = tape.gradient(step, ["x", "y"])
    along = tape.directional(step, {"x": tape.const(2.0), "y": tape.const(-0.5)})
    exact = [float(sp.diff(expr, s).subs(subs)) for s in (x, y)]
    assert tape.evaluate(forward, point) == pytest.approx(exact, rel=1e-12)
    assert tape.evaluate(reverse, point) == pytest.approx(exact, rel=1e-12)
    assert tape.evaluate([along], point)[0] == pytest.approx(2 * exact[0] - 0.5 * exact[1], rel=1e-12)
    second = tape.diff(tape.diff(step, "x"), "y")
    assert tape.evaluate([second], point)[0] == pytest.approx(
        float(sp.diff(expr, x, y).subs(subs)), rel=1e-11)


def test_tape_merges_what_a_tree_writes_out() -> None:
    # Doubling a sum again and again: 2^40 terms written out, 40 steps recorded.
    tape, e = Tape(), x + y
    for _ in range(40):
        e = sp.Mul(e, x + 1, evaluate=False) + sp.Mul(e, y + 1, evaluate=False)
    step = tape.from_sympy(e)
    assert len(tape.reachable([step])) < 200
    assert np.isfinite(tape.evaluate([tape.diff(step, "x")], {"x": 0.01, "y": 0.02})[0])


def test_tape_refuses_what_it_cannot_differentiate() -> None:
    with pytest.raises(Unsupported):
        Tape().from_sympy(sp.floor(x))


def test_outlined_differentiates_through_sympy() -> None:
    tape = Tape()
    expr = sp.sin(x) * y ** 2
    o = tape.outlined(tape.from_sympy(expr))
    assert isinstance(o, Outlined)
    assert sp.diff(o, x).has(Outlined) and sp.diff(sp.diff(o, x), x, y).has(Outlined)
    assert sp.diff(o, sp.Symbol("unrelated")) == 0
    # d^3 / dx^2 dy, carried by the tape behind ordinary sp.diff calls.
    d = sp.diff(o, x, x, y)
    node = next(iter(d.atoms(Outlined)))
    index = node.args[0]
    assert isinstance(index, sp.Integer)
    value = float(d / node) * tape.evaluate([int(index)], {"x": 0.3, "y": 2.0})[0]
    assert value == pytest.approx(float(sp.diff(expr, x, x, y).subs({x: 0.3, y: 2.0})))


def test_outlined_second_derivative_after_a_substitution() -> None:
    # Code generation substitutes C names first and differentiates after.
    tape = Tape()
    expr = sp.sin(x) * y ** 2
    a, b = sp.Symbol("z[0]"), sp.Symbol("z[1]")
    o = tape.outlined(tape.from_sympy(expr)).xreplace({x: a, y: b})
    d = sp.diff(o, a, b)
    assert d != 0 and d.free_symbols == {a, b}
    index = d.args[0]
    assert isinstance(index, sp.Integer)
    assert tape.evaluate([int(index)], {"x": 0.3, "y": 2.0})[0] == pytest.approx(
        float(sp.diff(expr, x, y).subs({x: 0.3, y: 2.0})))


# -- the torques ------------------------------------------------------------------

def _numeric(point: sp.Matrix, subs: Mapping[sp.Symbol, float]) -> list[float]:
    """A symbolic point's coordinates at ``subs``."""
    out = []
    for v in point:
        assert isinstance(v, sp.Expr)
        out.append(float(substitute(v, subs)))
    return out


def _energy(
    links: "tuple[Link, Link, Link, Link, Link, Link]",
    q: NDArray[np.float64],
    w: NDArray[np.float64],
    gravity: sp.Expr,
) -> float:
    """Kinetic plus potential energy, from the frames alone (no Newton-Euler)."""
    def com_and_axes(angles: NDArray[np.float64]) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        return [(r, p + r @ np.array(link.com, dtype=float))
                for link, (r, p) in zip(links, link_frames(links, angles), strict=True)]

    h = 1e-6
    here = com_and_axes(q)
    ahead, behind = com_and_axes(q + h * w), com_and_axes(q - h * w)
    e = 0.0
    for link, (r, c), (ra, ca), (rb, cb) in zip(links, here, ahead, behind, strict=True):
        v = (ca - cb) / (2 * h)
        s = (ra - rb) / (2 * h) @ r.T          # the skew matrix of the angular rate
        omega = r.T @ np.array([s[2, 1], s[0, 2], s[1, 0]])
        e += 0.5 * float(link.mass) * v @ v
        e += 0.5 * omega @ (np.array(link.inertia, dtype=float) * omega)
        e += float(link.mass) * float(gravity) * c[2]
    return float(e)


def test_torques_do_the_work_the_energy_gains() -> None:
    # sum tau_i w_i = dE/dt, with E from the frames: a check independent of the recursion.
    n = 6
    q, w, a = (sp.symbols(f"{s}1:{n + 1}", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, GRAVITY), "numpy")
    rng = np.random.default_rng(3)
    for _ in range(5):
        q_mat, w_mat, a_mat = rng.uniform(-2, 2, (3, n))
        h = 1e-4
        rate = (_energy(SIX_JOINT_LINKS, q_mat + h * w_mat + h ** 2 / 2 * a_mat, w_mat + h * a_mat, GRAVITY)
                - _energy(SIX_JOINT_LINKS, q_mat - h * w_mat + h ** 2 / 2 * a_mat, w_mat - h * a_mat,
                          GRAVITY)) / (2 * h)
        power = float(np.dot(np.array(f(q_mat, w_mat, a_mat), dtype=float), w_mat))
        assert power == pytest.approx(rate, rel=1e-5, abs=1e-5)


def test_mass_matrix_is_symmetric_positive_definite() -> None:
    n = 6
    q, w, a = (sp.symbols(f"{s}1:{n + 1}", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, 0), "numpy")
    q_mat = np.random.default_rng(1).uniform(-2, 2, n)
    m = np.column_stack([np.array(f(q_mat, np.zeros(n), e), dtype=float) for e in np.eye(n)])
    assert np.max(np.abs(m - m.T)) < 1e-13
    assert np.min(np.linalg.eigvalsh(m)) > 0


def test_a_twist_must_be_a_quarter_turn() -> None:
    bad = [SIX_JOINT_LINKS[0].__class__(0, 0, sp.pi / 3, 1, (0, 0, 0), (1, 1, 1))]
    with pytest.raises(ValueError, match="multiple of pi / 2"):
        joint_torques(bad, [sp.Symbol("q")], [sp.Symbol("w")], [sp.Symbol("a")])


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
    pmp = derive(jerk_controlled_arm(SIX_JOINT_LINKS))
    assert pmp.riding is not None
    assert pmp.riding.root_of == (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
    assert pmp.riding.sign_of[:2] == (1, -1)
    assert len(pmp.boundary_sets) + 12 == 3 ** 6 - 1     # one side of each joint, or neither


def test_what_run_time_arcs_cannot_take_is_reported() -> None:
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
    # The same answers as the symbolic route: the benchmark's times, seeded with no draws.
    with pytest.warns(UserWarning, match="not unique"):
        h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache, outline_above=0)
    assert h.kr.system.riding is not None
    r = h.solve([1, 1, 1, 1, 1.5, 1.0, 1.0, *taus], ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.tries == 0
    assert r.solution.tf == pytest.approx(t_f, abs=2e-6)


def test_the_secondary_weight_is_a_runtime_parameter(kernel_cache: "Path") -> None:
    """Rule R24: the policy's weight is a kernel parameter, at its value unless the
    route moves it."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                 policy=SecondaryCost(), outline_above=0)
    n = len(h.problem.params)
    assert str(h.regularized.params[n]) == "w_secondary" and h.weight_value == 0.01
    h.params = np.arange(n, dtype=float)
    zero = np.zeros(h.nc)
    assert h.regularized_params(None, zero)[n] == 0.01
    assert h.regularized_params(0.1, zero)[n] == 0.1
    assert h.exact_params()[n] == 0.01
    assert h._eps_at(np.log10(0.01)) is None
    assert h._eps_at(-1.0) == pytest.approx(0.1)
    assert h._weight_route()
    plain = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                     policy="as_stated", outline_above=0)
    assert plain.weight_symbol is None and not plain._weight_route()


@pytest.mark.slow
@pytest.mark.parametrize("taus, t_f", [((2.2, 2.0), 3.656661), ((1.5, 0.4), 4.164857)])
def test_rule_r24_ends_at_the_stated_weight(kernel_cache: "Path", taus: tuple[float, float], t_f: float) -> None:
    """Limits brought in at ten times the weight, which then falls to its value: the
    same answers as the route at the stated weight."""
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache,
                 policy=SecondaryCost(), outline_above=0)
    h.weight_start = 10
    r = h.solve([1, 1, 1, 1, 1.5, 1.0, 1.0, *taus], ([-3] * 6, [3] * 6), (1.0, 20.0))
    assert isinstance(r, HomotopySuccess) and r.diagnostics["rules"].get("R24") == 1
    assert r.shooting.params[len(h.problem.params)] == 0.01
    assert isinstance(r, HomotopySuccess), r.message
    assert r.solution.tf == pytest.approx(t_f, abs=2e-6)


def test_a_predicted_arc_past_zero_length_stays_an_arc(kernel_cache: "Path") -> None:
    h = Homotopy(examples.two_link_arm_min_time(), cache_dir=kernel_cache, policy=SecondaryCost())
    arcs = [("boundary", 0), ("boundary", 2)]
    values = [(1.0, 0.999, np.zeros(1)), (0.5, 2.0, np.zeros(1))]
    entries, kept = h._mas_entries(arcs, values)
    assert entries == [("enter", 2), ("enter", 0), ("exit", 0), ("exit", 2)]
    assert kept[1][1] > kept[1][0]


def test_axes_with_exactly_tied_moves_solve(kernel_cache: "Path") -> None:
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
    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", type("K", (), {"CONSTRAINT_ORDERS": (1, 1)})(), raising=False)
    arcs = [("boundary", 0), ("boundary", 1), ("boundary", 0)]
    values = [(0.2, 0.3, np.zeros(1)), (0.31, 0.6, np.zeros(1)), (0.5, 0.7, np.ones(1))]
    h._arcs_of = lambda shoot, v: (arcs, values)

    shoot = _ends_at_one(monkeypatch)

    (merged, spans), = h._activate(shoot, np.zeros(0), [(0, 0.25, 0.55, 1.0)])
    assert merged == [("boundary", 0), ("boundary", 1)]
    assert spans[0][:2] == (0.2, 0.7) and spans[0][2] == pytest.approx([1.0])
    assert spans[1][:2] == (0.31, 0.6)


def test_a_violation_beside_an_arc_is_a_birth_when_the_limit_dips_between(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R26: near an arc of its limit, a violation is its own arc (a birth, Lemma E)
    when the limit is strictly below its level between them; else the arc widens."""
    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", type("K", (), {"CONSTRAINT_ORDERS": (1,)})(), raising=False)
    h.diagnostics = homotopy.Diagnostics()
    h.holdable_births = h.corner_touches = h.collapsed_touches = False
    arcs, values = [("boundary", 0)], [(0.2, 0.3, np.zeros(1))]
    h._arcs_of = lambda shoot, v: (arcs, values)
    t = np.linspace(0.3, 1.0, 71)
    dip = {"g": np.minimum(-0.1 + 40 * (t - 0.31) ** 2, 0.01)[:, None]}

    shoot = _ends_at_one(monkeypatch)

    monkeypatch.setattr(h, "_free_samples", lambda shoot, v: [(np.linspace(0.0, 0.2, 21), np.full((21, 1), -1.0), ()),
                                        (t, dip["g"], ())])
    violation = [(0, 0.35, 0.37, 0.01)]
    (widened, spans), = h._activate(shoot, np.zeros(0), violation)
    assert widened == arcs and spans[0][:2] == (0.2, 0.37)
    h.separate_births = True
    (born, spans), = h._activate(shoot, np.zeros(0), violation)
    assert born == [("boundary", 0), ("boundary", 0)]
    assert spans[0][:2] == (0.2, 0.3) and spans[1][0] > 0.3
    # The limit stays at its level between them: the arc widens over the violation.
    dip["g"] = np.zeros((71, 1))
    (widened, spans), = h._activate(shoot, np.zeros(0), violation)
    assert widened == arcs and spans[0][:2] == (0.2, 0.37)


def test_newton_for_a_guess_accepts_a_stall_near_the_root() -> None:
    # A residual that stops falling at 3e-6, the noise of a loose integration: the seed
    # depended on which BLAS kernels rounding happened to favour.
    def noisy(
        v: NDArray[np.float64], with_jacobian: bool,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        r = np.maximum(np.abs(v), 3e-6) * np.sign(v + 1e-300)
        return (r, np.eye(1)) if with_jacobian else r

    assert homotopy._newton(noisy, [1.0], 1e-6) is None
    root = homotopy._newton(noisy, [1.0], 1e-6, accept=1e-4)
    assert root is not None and abs(root[0]) < 1e-4
    assert homotopy._newton(noisy, [1.0], 1e-6, accept=1e-6) is None


def test_the_common_time_shares_the_cost_of_time() -> None:
    # Each path: (T, lam, H), with H = 1 + (the component's part). Alone a component would
    # stop where H = 0; two of them at the same time share it, so they stop later.
    path = [(3.0, None, 0.9), (2.0, None, 0.5), (1.0, None, 0.0)]
    assert Homotopy._common_time([path]) == pytest.approx(1.0)
    assert Homotopy._common_time([path, path]) == pytest.approx(2.0)


@pytest.fixture(scope="module")
def arm_kernels(kernel_cache: "Path") -> "tuple[PontryaginSystem, Kernels]":
    pmp = derive(jerk_controlled_arm(SIX_JOINT_LINKS, name="six_joint_arm"))
    return pmp, build_kernels(pmp, cache_dir=kernel_cache)


def _arm_params(k: "Kernels", limit: float = 50.0) -> NDArray[np.float64]:
    p = np.zeros(len(k.param_names))
    p[0] = 1.0
    p[-6:] = limit
    return p


@pytest.mark.slow
def test_every_arc_of_the_arm_holds_exactly_its_limits(arm_kernels: "tuple[PontryaginSystem, Kernels]") -> None:
    # Along F_b, the rate of each limit ridden is zero, and mu is what the KKT system says.
    _, k = arm_kernels
    p = _arm_params(k)
    rng = np.random.default_rng(4)
    arcs = list(range(12)) + list(rng.choice(np.arange(12, 12 + len(k.BOUNDARY_SETS)), 40))
    h = 1e-6
    for arc in arcs:
        z = rng.uniform(-1, 1, k.N_Z)
        dz = k.boundary_rhs(arc, 0.3, z, p)
        rate = (k.constraint(0.3, z + h * dz, p) - k.constraint(0.3, z - h * dz, p)) / (2 * h)
        for c in k.arc_constraints(arc):
            assert abs(rate[c]) < 1e-5


@pytest.mark.slow
def test_arc_jacobians_of_the_arm_match_differences(arm_kernels: "tuple[PontryaginSystem, Kernels]") -> None:
    _, k = arm_kernels
    p = _arm_params(k)
    rng = np.random.default_rng(5)
    h = 1e-6
    for arc in (0, 7, k.boundary_set([0, 3]), k.boundary_set([1, 2, 5, 7, 8, 11])):
        z = rng.uniform(-1, 1, k.N_Z)
        a = k.boundary_jacobian(arc, 0.3, z, p)
        for j in range(k.N_Z):
            e = np.zeros(k.N_Z)
            e[j] = h
            fd = (k.boundary_rhs(arc, 0.3, z + e, p) - k.boundary_rhs(arc, 0.3, z - e, p)) / (2 * h)
            assert np.max(np.abs(a[:, j] - fd)) < 2e-5 * (1 + np.max(np.abs(fd)))


def test_numeric_reference_refuses_outlined_limits() -> None:
    with pytest.raises(ValueError, match="on a tape"):
        NumericSystem(derive(examples.two_link_arm(), outline_above=0, simultaneous=1))


def test_the_arm_integrates_only_the_entries_of_phi_a_free_arc_can_hold(
    arm_kernels: "tuple[PontryaginSystem, Kernels]",
) -> None:
    # On a free arc each joint is a triple integrator, with 21 entries of its 36.
    _, k = arm_kernels
    n = k.N_Z
    assert k.STM_IS_SPARSE and k.N_PHI == 21 * 6
    p = _arm_params(k)
    z0 = np.linspace(-0.4, 0.5, n)
    dense = expect_success(k.propagate(0.0, z0, 0.8, p, stm=True, sparse_stm=False, rtol=1e-11, atol=1e-11))
    sparse = expect_success(k.propagate(0.0, z0, 0.8, p, stm=True, rtol=1e-11, atol=1e-11))
    sparse_stm, dense_stm = sparse.stm, dense.stm
    assert sparse_stm is not None and dense_stm is not None
    assert sparse.z == pytest.approx(dense.z, abs=1e-9)
    assert sparse_stm == pytest.approx(dense_stm, abs=1e-8)
    outside = np.ones(n * n, dtype=bool)
    outside[k.PHI_ENTRIES] = False
    assert (dense_stm.reshape(-1)[outside] == 0.0).all()


def test_a_penalty_that_comes_on_mid_flight_gets_the_whole_phi(kernel_cache: "Path") -> None:
    # Off, the two axes are separate and Phi is sparse. On, the penalty ties them together.
    t = sp.Symbol("t", real=True)
    x1, v1, x2, v2, u1, u2 = sp.symbols("x1 v1 x2 v2 u1 u2", real=True)
    problem = OptimalControlProblem(
        name="two_axes_penalized", time=t, states=[x1, v1, x2, v2], controls=[u1, u2],
        dynamics=[v1, u1, v2, u2], running_cost=(u1 ** 2 + u2 ** 2) / 2,
        initial_state=[0, 0, 0, 0], final_state={x1: 1, v1: 0, x2: 1, v2: 0}, final_time=1,
        path_constraints=[PathConstraint(x1 + x2 - 1, "both", penalty=10)])
    k = build_kernels(derive(problem), cache_dir=kernel_cache)
    assert k.STM_IS_SPARSE and k.N_PHI == 20
    quiet = [0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1]
    across = [0, 1, 0, 1, 0, 0, 0, 0]
    for z0, crosses in ((quiet, False), (across, True)):
        dense = expect_success(k.propagate(0.0, z0, 1.0, stm=True, sparse_stm=False, rtol=1e-11, atol=1e-11))
        sparse = expect_success(k.propagate(0.0, z0, 1.0, stm=True, rtol=1e-11, atol=1e-11))
        assert len(dense.constraint_times) == int(crosses)
        sparse_stm, dense_stm = sparse.stm, dense.stm
        assert sparse_stm is not None and dense_stm is not None
        assert sparse.z == pytest.approx(dense.z, abs=1e-12)
        assert sparse_stm == pytest.approx(dense_stm, abs=1e-12)
        outside = np.ones(64, dtype=bool)
        outside[k.PHI_ENTRIES] = False
        assert np.abs(dense_stm.reshape(-1)[outside]).max() > 0.0 if crosses else True
    # Starting on the penalty, and integrating sensitivities to the parameters, are dense too.
    on = expect_success(k.propagate(0.0, [2, 0, 0, 0, 0, 0, 0, 0], 0.5, stm=True, rtol=1e-11, atol=1e-11)).stm
    assert on is not None
    assert np.abs(on.reshape(-1)[outside]).max() > 0.0


def test_tangency_derivatives_of_a_limit_and_its_opposite_match_differences(
    arm_kernels: "tuple[PontryaginSystem, Kernels]",
) -> None:
    # The second limit on a joint scales the first's derivatives: the sign has to be right.
    pmp, k = arm_kernels
    p = _arm_params(k)
    n = len(pmp.states)
    z = np.random.default_rng(5).uniform(-1, 1, k.N_Z)
    h = 1e-6
    for c in range(12):
        _, n_x, n_xx, _ = k.tangency_gradient(c, 0.3, z, p)
        for i in range(n):
            step = np.zeros(k.N_Z)
            step[i] = h
            hi, lo = (k.tangency_gradient(c, 0.3, z + s * step, p)[1] for s in (1, -1))
            assert n_xx[:, :, i] == pytest.approx((hi - lo) / (2 * h), abs=1e-4)
            value = (k.tangency(c, 0.3, z + step, p) - k.tangency(c, 0.3, z - step, p)) / (2 * h)
            assert n_x[:, i] == pytest.approx(value, abs=1e-4)


def test_a_violation_across_a_junction_is_one_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Homotopy.__new__(Homotopy)
    h.nc = 1
    t1, t2 = np.linspace(0.0, 1.0, 11), np.linspace(1.0, 2.0, 11)
    g1, g2 = (t1 - 0.8)[:, None], (1.2 - t2)[:, None]    # positive from 0.8 to 1.2
    monkeypatch.setattr(h, "_free_samples", lambda shoot, v: [(t1, g1, ()), (t2, g2, (5,))])
    found = h._free_violations(SingleShooting.__new__(SingleShooting), np.zeros(0), np.ones(1))
    assert len(found) == 1
    assert found[0][0] == 0 and found[0][1] <= 0.8 and found[0][2] >= 1.2


def test_a_limit_broken_at_the_end_state_is_reported_at_once(kernel_cache: "Path") -> None:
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
    # Tightened on three joints at once: arcs overlap, and the torques hold at their limits.
    h = Homotopy(examples.six_joint_arm(), cache_dir=kernel_cache)
    duration, qf = 1.0, np.array([1.0, -1.0, 0.8, 1.0, -0.8, 1.0])
    limits = [18.8, 66.5, 20.4, 2.0, 0.2, 0.01]
    r = h.solve([duration, *np.zeros(6), *qf, *limits], ([-50] * 18, [50] * 18))
    assert isinstance(r, HomotopySuccess) and any(kind == "enter" for kind, _ in r.arcs)
    tr = r.shooting.trajectory(r.solution.v, n_points=2001)
    assert np.max(tr.g) < 1e-7
    assert r.objective > 360 * qf @ qf / duration ** 5


# -- obstacles ------------------------------------------------------------------


@pytest.mark.parametrize("kind, obs", [("sphere", [0.3, -0.2, 0.4, 0.1]),
                                       ("box", [-0.2, 0.35, 0.1, 0.02, 0.15, 0.12, 0.7])])
def test_obstacle_limits_match_their_numeric_values(kind: str, obs: Sequence[float]) -> None:
    """``obstacle_limits`` (SymPy, compiled into the problem) and ``obstacle_values``
    (NumPy, used by the case generator and the census page) give the same ``g``, and the
    body points agree with ``link_frames``."""
    from auto_optimal_control.robot import (
        SIX_JOINT_BODY,
        body_points,
        body_points_numeric,
        obstacle_limits,
        obstacle_values,
    )

    q = sp.symbols("q1:7", real=True)
    constraints, params = obstacle_limits(SIX_JOINT_LINKS, q, kind)
    assert [c.name for c in constraints] == [f"obs_{n}" for n, *_ in SIX_JOINT_BODY]
    rng = np.random.default_rng(3)
    for qv in rng.uniform(-2, 2, (3, 6)):
        subs = dict(zip(q, qv, strict=True)) | dict(zip(params, obs, strict=True))
        g = [float(substitute(c.expr, subs)) for c in constraints]
        assert obstacle_values(SIX_JOINT_LINKS, qv, kind, obs)[0] == pytest.approx(g, rel=1e-10, abs=1e-12)
        sym = np.array([_numeric(p, subs) for _, p, _ in body_points(SIX_JOINT_LINKS, q)])
        assert body_points_numeric(SIX_JOINT_LINKS, qv) == pytest.approx(sym, abs=1e-12)


def test_obstacle_g_is_zero_on_the_inflated_surface() -> None:
    """A body point of radius ``r`` at distance ``R + r`` from a sphere's centre, or on a
    box's face pushed out by ``r``, has ``g = 0``; deeper in, ``g > 0``."""
    from auto_optimal_control.robot import SIX_JOINT_BODY, body_points_numeric, obstacle_values

    q = np.array([0.3, -0.5, 0.8, 0.1, -0.4, 0.2])
    p = body_points_numeric(SIX_JOINT_LINKS, q)
    r = float(SIX_JOINT_BODY[-1][-1])
    tool = p[-1]
    radius = 0.1
    c = tool + np.array([0, 0, radius + r])
    assert obstacle_values(SIX_JOINT_LINKS, q, "sphere", [*c, radius])[0, -1] == pytest.approx(0, abs=1e-12)
    a, b, cc = 0.02, 0.15, 0.12
    c = tool + np.array([a + r, 0, 0])               # yaw 0: the tool on the face x = -a - r
    g = obstacle_values(SIX_JOINT_LINKS, q, "box", [*c, a, b, cc, 0.0])[0, -1]
    assert g == pytest.approx(0, abs=1e-12)
    assert obstacle_values(SIX_JOINT_LINKS, q, "box", [*(c - [0.01, 0, 0]), a, b, cc, 0.0])[0, -1] > 0
