"""Rate and angle limits on jerk-controlled joints: orders 2 and 3, at run time too.

With jerk control a rate limit has order 2 (ridden through ``g'' = j``) and an
angle limit order 3. With a smooth control law (the jerk cost of the default
policy) an order-3 limit is only ever touched, never ridden (Jacobson, Lele &
Speyer 1971), so its arcs are touch points.
"""

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control import examples
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.policy import SecondaryCost
from auto_optimal_control.pontryagin import OUTLINE_ABOVE_OPS
from auto_optimal_control.route import arc_values, event_margins, tangents
from auto_optimal_control.shooting import MultiArcShooting, SingleShooting

if TYPE_CHECKING:
    from pathlib import Path



@pytest.mark.parametrize("d", [2.0, 8.0])
def test_a_rate_limit_ridden_at_run_time_matches_its_symbolic_arc(kernel_cache: "Path", d: float) -> None:
    """A rate limit held at run time agrees with its symbolic arc."""
    # The jerk-limited axis with the jerk cost: at D = 8 it rides v <= V (order 2).
    hs = [Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                   outline_above=above) for above in (OUTLINE_ABOVE_OPS, 0)]
    assert hs[0].family.kr.system.riding is None and hs[1].family.kr.system.riding is not None
    symbolic, run_time = (h.solve([1.0, 1.0, 1.0, d], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
                          for h in hs)
    assert isinstance(symbolic, HomotopySuccess) and isinstance(run_time, HomotopySuccess)
    assert symbolic.arcs == run_time.arcs
    assert (("boundary", "v_max") in run_time.arcs) == (d > 4)
    assert isinstance(run_time, HomotopySuccess)
    assert isinstance(symbolic, HomotopySuccess)
    assert abs(symbolic.solution.tf - run_time.solution.tf) < 1e-10
    assert np.max(np.abs(symbolic.solution.lam0 - run_time.solution.lam0)) < 1e-8


def test_lemma_h2_rows_at_order2_junctions_give_the_same_extremal(kernel_cache: "Path") -> None:
    """Rule R43: at D = 8 the axis rides v <= V (order 2). Lemma H2's rows at its
    junctions (mu = 0 at the exit, mu = pi_2 at the entry) replace H continuity, and
    the extremal is the same, symbolic arcs and arcs ridden at run time alike."""

    outcomes = {}
    for rows in (False, True):
        MultiArcShooting.order2_rows_default = rows
        try:
            for above in (OUTLINE_ABOVE_OPS, 0):
                h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache,
                             policy=SecondaryCost(), outline_above=above)
                r = h.solve([1.0, 1.0, 1.0, 8.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
                assert isinstance(r, HomotopySuccess), r.message
                assert isinstance(r, HomotopySuccess)
                outcomes[rows, above == 0] = r.solution, r.arcs
        finally:
            MultiArcShooting.order2_rows_default = False
    for run_time in (False, True):
        (a, a_arcs), (b, b_arcs) = outcomes[False, run_time], outcomes[True, run_time]
        assert ("boundary", "v_max") in b_arcs and a_arcs == b_arcs
        assert abs(a.tf - b.tf) < 1e-10
        assert np.max(np.abs(a.lam0 - b.lam0)) < 1e-8


def test_lemma_ws_the_exact_tangent_is_the_paths(kernel_cache: "Path") -> None:
    """Rule R95 (Lemma WS): the exact tangent of the solution along the weight (per
    decade) and along the offsets is the path's own. From ``v`` the Euler step
    ``v + d t`` is within O(d^2) of the solution at ``d``, so its relative error falls
    with ``d``. (Below ``d = 1e-3`` the order-2 arc's exit time, nearly free at the
    solver's tolerance, wanders by more than the error. For the same reason ``v`` is
    first polished by the Newton solve the moved points get: where the solve stopped
    along that direction differs by a few 1e-6 from one machine's rounding to
    another's, which at ``d = 1e-3`` is as large as the error itself.)"""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost())
    at = h.at([1.0, 1.0, 1.0, 8.0])
    r = h.solve(at.params, ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert h.family.weight_scales and ("boundary", "v_max") in r.arcs
    assert isinstance(r, HomotopySuccess)
    sh, v = r.shooting, np.asarray(r.solution.v, dtype=float)
    assert isinstance(sh, MultiArcShooting)
    assert len(sh.params) == len(at.params) + 1 + 2 * h.family.nc
    v = tangents.moved(at, sh, 0.0, np.zeros(h.family.nc)).solve_newton(v, tol=1e-12, max_iterations=10).v
    for dle, doff in ((1.0, np.zeros(h.family.nc)), (0.0, np.full(h.family.nc, 0.05))):
        t = tangents.exact_tangent(at, sh, v, dle, doff)
        assert t is not None
        errors = []
        for d in (1e-2, 1e-3):
            moved = tangents.moved(at, sh, d * dle, d * doff)
            s = moved.solve_newton(v + d * t, tol=1e-12, max_iterations=10)
            assert s.residual_norm < 1e-10
            errors.append(np.linalg.norm(s.v - v - d * t) / np.linalg.norm(s.v - v))
        assert errors[1] < 0.3 * errors[0] and errors[0] < 0.05, errors


def test_the_route_derivative_is_exact(kernel_cache: "Path") -> None:
    """Lemmas WS and OF: ``dR/ds`` along the weight (per decade) and the offsets, from
    one evaluation with no integration (``route_rows``, used by R95, Lemma X's rates
    and R2's width step), agrees with a central difference of the residual."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost())
    at = h.at([1.0, 1.0, 1.0, 8.0])
    r = h.solve(at.params, ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    sh, v = r.shooting, np.asarray(r.solution.v, dtype=float)
    assert isinstance(sh, MultiArcShooting)
    here = sh.linearize(v)
    nc = h.family.nc
    for dle, doff in ((1.0, np.zeros(nc)), (0.0, np.full(nc, 0.05)), (0.5, np.full(nc, 0.02))):
        exact = tangents.route_rows(at, sh, v, dle, doff, here)
        # The residual carries the integrator's noise (about 1e-10), which a difference
        # divides by 2d: d = 1e-3 keeps it, and the truncation O(d^2), near 1e-6.
        d = 1e-3
        diff = (np.asarray(tangents.moved(at, sh, d * dle, d * doff).residual(v))
                - np.asarray(tangents.moved(at, sh, -d * dle, -d * doff).residual(v))) / (2 * d)
        assert np.max(np.abs(diff - exact)) < 1e-4 * max(1.0, np.max(np.abs(exact))), (dle, diff, exact)


def test_the_margins_rates_are_exact(kernel_cache: "Path") -> None:
    """R64 under R95: each limit's margin (its peak off its arcs) moves along the route
    at the envelope theorem's rate, ``g_x dx*/ds`` at the peak with the weight's part by
    Lemma WS and the offsets' by Lemma OF; a central difference along the tangent
    agrees. The peaks are refined to their times (a vertex and one exact Newton step),
    since a sampled maximum moves with its samples, which move with the events."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost())
    at = h.at([1.0, 1.0, 1.0, 8.0])
    r = h.solve(at.params, ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    sh, v = r.shooting, np.asarray(r.solution.v, dtype=float)
    assert isinstance(sh, MultiArcShooting)
    arcs = arc_values.arcs_of(sh, v)[0]
    checked = 0
    for dle, doff in ((1.0, np.zeros(h.family.nc)), (0.0, np.full(h.family.nc, 0.05))):
        t = tangents.exact_tangent(at, sh, v, dle, doff)
        assert t is not None
        rates = event_margins.margin_rates(at, sh, v, arcs, t, dle, doff)
        d = 1e-4
        up, down = (event_margins.margin_rates(
            at, tangents.moved(at, sh, s * dle, s * doff), v + s * t, arcs, t, dle, doff) for s in (d, -d))
        assert rates is not None and up is not None and down is not None
        (m, rate), (up, _), (down, _) = rates, up, down
        for c in np.flatnonzero(np.isfinite(m) & np.isfinite(rate)):
            fd = (up[c] - down[c]) / (2 * d)
            assert abs(rate[c] - fd) < 5e-3 * max(0.01, abs(fd)), (c, dle, rate[c], fd)
            checked += 1
    assert checked >= 2


def test_lemma_of_the_offsets_move_only_the_limits_values(kernel_cache: "Path") -> None:
    """Lemma OF: the residual's derivative in each limit's offset is -1 on the rows that
    hold that limit's value (an entry's first tangency row) and the boundary kernel's
    own, and zero elsewhere: the flow does not move. A central difference of the
    residual agrees to its truncation."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost())
    at = h.at([1.0, 1.0, 1.0, 8.0])
    r = h.solve(at.params, ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    sh, v = r.shooting, np.asarray(r.solution.v, dtype=float)
    assert isinstance(sh, MultiArcShooting)
    here = sh.evaluate(v)
    assert here.limit_rows
    for c in range(h.family.nc):
        doff = np.zeros(h.family.nc)
        doff[c] = 1.0
        exact = tangents.offset_rows(sh, v, here, doff)
        d = 1e-6
        diff = (np.asarray(tangents.moved(at, sh, 0.0, d * doff).residual(v))
                - np.asarray(tangents.moved(at, sh, 0.0, -d * doff).residual(v))) / (2 * d)
        assert np.max(np.abs(diff - exact)) < 1e-5, (c, diff, exact)


ARM = [1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0, 1.5, 0.4]      # m, l, q_f, j_max, tau_max
LOOSE_RATES, LOOSE_ANGLES = [100.0, 100.0], [-100.0, -100.0, 100.0, 100.0]


@pytest.fixture(scope="module")
def arm(kernel_cache: "Path") -> Homotopy:
    """The two-link arm in minimum time with rate and angle limits."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the default policy's notice
        return Homotopy(examples.two_link_arm_min_time(rate_limits=True, position_limits=True),
                        cache_dir=kernel_cache)


def solve(
    h: Homotopy, base: Sequence[float], rates: Sequence[float], angles: Sequence[float],
) -> "tuple[HomotopySuccess, NDArray[np.float64]]":
    """The solution at the given limits, and its sampled trajectory."""
    r = h.solve([*base, *rates, *angles], ([-3] * 6, [3] * 6), (1.0, 20.0), seed=0)
    assert isinstance(r, HomotopySuccess), r.message
    return r, r.shooting.trajectory(r.solution.v, 4000).z


def test_loose_joint_limits_change_nothing(arm: Homotopy) -> None:
    """Limits the motion never reaches leave it as it was."""
    r, _ = solve(arm, ARM, LOOSE_RATES, LOOSE_ANGLES)
    assert isinstance(r, HomotopySuccess)
    assert abs(r.solution.tf - 4.164857446) < 1e-8
    assert all(c.startswith("tau") for _, c in r.arcs)


def test_an_arm_rides_its_rate_limit(arm: Homotopy) -> None:
    """The arm holds a rate limit it would exceed."""
    # The elbow's free peak rate is 0.5131; at 70% of it the elbow rides its limit twice.
    w_max = 0.7 * 0.5131
    r, z = solve(arm, ARM, [100.0, w_max], LOOSE_ANGLES)
    assert [a for a in r.arcs if a[1].startswith("w")] == [("enter", "w2_max"), ("exit", "w2_max")] * 2
    assert abs(np.abs(z[:, 3]).max() - w_max) < 1e-8
    assert isinstance(r, HomotopySuccess)
    assert r.solution.tf > 4.164857446


def test_an_overlap_needing_too_much_jerk_is_shortened(arm: Homotopy) -> None:
    """A stretch on two limits that needs more jerk than allowed gives way."""
    # At 90% of the shoulder's peak rate the route reaches a stretch riding both torques
    # that needs jerk 1.51 against a bound of 1: the overlap must give way.
    w_max = 0.9 * 0.6979
    r, z = solve(arm, ARM, [w_max, 100.0], LOOSE_ANGLES)
    assert isinstance(r, HomotopySuccess)
    assert abs(r.solution.tf - 4.192579166) < 1e-6
    assert abs(np.abs(z[:, 2]).max() - w_max) < 1e-8


def test_an_arm_touches_its_angle_limit(arm: Homotopy) -> None:
    """The arm touches an angle limit it would pass."""
    # Rest to rest with the elbow back at 0: it swings out to +-0.049 on the way.
    base = [*ARM[:5], 0.0, *ARM[6:]]
    r, z = solve(arm, base, LOOSE_RATES, LOOSE_ANGLES)
    swing = z[:, 1].max()
    assert 0.04 < swing < 0.06
    q_max = 0.5 * swing
    r2, z2 = solve(arm, base, LOOSE_RATES, [-100.0, -100.0, 100.0, q_max])
    assert [a for a in r2.arcs if a[1].startswith("q")] == [("touch", "q2_max")]
    assert abs(z2[:, 1].max() - q_max) < 1e-8
    assert isinstance(r, HomotopySuccess)
    assert isinstance(r2, HomotopySuccess)
    assert r2.solution.tf > r.solution.tf



def assert_riding_sensitivities(
    sh: "MultiArcShooting | SingleShooting | None", v: NDArray[np.float64], arcs: int = 1,
) -> None:
    """On the first ``arcs`` riding segments of ``sh`` at ``v``: ``boundary_dfdp`` at the
    middle, and ``Psi = dz/dp`` integrated along the segment, agree with central
    differences over the parameters."""
    assert isinstance(sh, MultiArcShooting)
    k, p = sh.kernels, np.asarray(sh.params, dtype=float)
    riding = [s for s in sh.evaluate(v).segments if s.kind == "boundary" and s.t_end > s.t_start][:arcs]
    assert riding

    def central(f: Callable[[NDArray[np.float64]], ArrayLike], h_: float = 1e-6) -> NDArray[np.float64]:
        cols = []
        for j in range(len(p)):
            up, down = p.copy(), p.copy()
            # Relative to the parameter (a secondary weight of 0.01 moves by 1% in a step
            # of 1e-4): the truncation is then O(h^2) of the function's own scale.
            step = h_ * (abs(p[j]) if p[j] else 1.0)
            up[j] += step
            down[j] -= step
            cols.append((np.asarray(f(up)) - np.asarray(f(down))) / (2 * step))
        return np.array(cols).T

    for _kind, aid, ta, tb, za, _, _ in riding:
        assert aid is not None
        tm = 0.5 * (ta + tb)
        zm = np.asarray(expect_success(k.propagate_boundary(aid, ta, za, tm, p)).z, dtype=float)
        exact = k.boundary_dfdp(aid, tm, zm, p)
        fd = central(lambda q, aid=aid, tm=tm, zm=zm: k.boundary_rhs(aid, tm, zm, q))
        np.testing.assert_allclose(exact, fd, atol=1e-6 * max(1.0, np.abs(fd).max()))
        # The junction rows' parameter gradients: H on the arc and off it, the
        # multipliers, and each ridden limit's tangency and its x-gradient.
        for b in (aid, None):
            fd = central(lambda q, aid=aid, b=b, tm=tm, zm=zm: np.atleast_1d(
                k.boundary_hamiltonian(aid, tm, zm, q) if b is not None else k.hamiltonian(tm, zm, q)))
            np.testing.assert_allclose(k.hamiltonian_pgradient(tm, zm, p, boundary=b), fd[0],
                                       atol=1e-6 * max(1.0, np.abs(fd).max()))
        fd = central(lambda q, aid=aid, tm=tm, zm=zm: np.atleast_1d(k.boundary_multiplier(aid, tm, zm, q)))
        np.testing.assert_allclose(k.boundary_multiplier_pgradient(aid, tm, zm, p), fd,
                                   atol=1e-6 * max(1.0, np.abs(fd).max()))
        for c in k.arc_constraints(aid):
            n_p, n_xp = k.tangency_pgradient(c, tm, zm, p)
            fd = central(lambda q, c=c, tm=tm, zm=zm: k.tangency(c, tm, zm, q))
            np.testing.assert_allclose(n_p, fd, atol=1e-7 * max(1.0, np.abs(fd).max()))
            for i in range(len(n_p)):
                fd = central(lambda q, c=c, i=i, tm=tm, zm=zm: k.tangency_gradient(c, tm, zm, q)[1][i])
                np.testing.assert_allclose(n_xp[i], fd, atol=1e-7 * max(1.0, np.abs(fd).max()))
        # At 1e-12 the integration's noise over a relative step of 1e-4 is near 1e-6 of
        # the scale, and the difference's truncation O(1e-8) (at 1e-10 the noise is
        # larger than the difference's accuracy on the arm).
        dz_dp = expect_success(k.propagate_boundary(aid, ta, za, tb, p, stm=True, param_sensitivity=True,
                                                    rtol=1e-12, atol=1e-14)).dz_dp
        assert dz_dp is not None
        fd = central(lambda q, aid=aid, ta=ta, tb=tb, za=za:
                     expect_success(k.propagate_boundary(aid, ta, za, tb, q, rtol=1e-12, atol=1e-14)).z, h_=1e-4)
        np.testing.assert_allclose(dz_dp, fd, atol=1e-5 * max(1.0, np.abs(fd).max()))


@pytest.mark.parametrize("run_time", [False, True])
def test_riding_arcs_have_exact_parameter_sensitivities(kernel_cache: "Path", run_time: bool) -> None:
    """``boundary_dfdp`` and ``Psi`` on a riding arc of the jerk-limited move's answer,
    symbolic and ridden at run time (the riding system's parameter derivative from its
    factors: ``K dy/dp = -dr/dp``)."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                 outline_above=0 if run_time else OUTLINE_ABOVE_OPS)
    r = h.solve([1.0, 1.0, 1.0, 8.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    assert (r.shooting.kernels.system.riding is not None) == run_time
    assert isinstance(r, HomotopySuccess)
    assert_riding_sensitivities(r.shooting, np.asarray(r.solution.v, dtype=float))


def test_an_arm_s_riding_arcs_have_exact_parameter_sensitivities(arm: Homotopy) -> None:
    """The same on the two-link arm riding its elbow's rate limit: the masses and lengths
    enter the riding law through the limits' rates and the Lagrangian (the tape's
    parameter derivatives), and the torque and jerk bounds through the held rows."""
    r, _ = solve(arm, ARM, [100.0, 0.7 * 0.5131], LOOSE_ANGLES)
    assert isinstance(r, HomotopySuccess)
    assert_riding_sensitivities(r.shooting, np.asarray(r.solution.v, dtype=float), arcs=3)


def assert_parameter_jacobian(sh: "MultiArcShooting | SingleShooting | None", v: NDArray[np.float64]) -> None:
    """``MultiArcShooting.parameter_jacobian``: its residual and Jacobian are the
    evaluation's, and ``dR/dp`` agrees with a central difference over shootings built at
    moved parameters (``with_params``: the start and the times computed again)."""
    assert isinstance(sh, MultiArcShooting)
    res, jac, r_p = sh.parameter_jacobian(v)
    r0, j0 = sh.residual_jacobian(v)
    # The sensitivities' integration takes other steps: R agrees to the tolerance.
    np.testing.assert_allclose(res, r0, atol=1e-9)
    np.testing.assert_allclose(jac, j0, atol=1e-9 * max(1.0, np.abs(j0).max()))
    p = np.asarray(sh.params, dtype=float)
    assert r_p.shape == (len(res), len(p))
    def central(j: int, rel: float) -> NDArray[np.float64]:
        step = rel * (abs(p[j]) if p[j] else 1.0)
        up, down = p.copy(), p.copy()
        up[j] += step
        down[j] -= step
        return (np.asarray(sh.with_params(up).residual(v))
                - np.asarray(sh.with_params(down).residual(v))) / (2 * step)

    for j in range(len(p)):
        # The best of a ladder of steps: the residual's noise (held events, the riding
        # solve) spoils a difference below a step that depends on the parameter (1e-3 of
        # a secondary weight of 0.01), and its truncation O(h^2) is not small above one
        # where dz/dp grows along the motion (the arm's masses: 1e-4).
        errors, scale = [], 1.0
        for rel in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
            fd = central(j, rel)
            scale = max(scale, float(np.abs(fd).max()))
            errors.append(float(np.max(np.abs(r_p[:, j] - fd))))
        assert min(errors) < 2e-5 * scale, (sh.kernels.param_names[j], errors, scale)


@pytest.mark.parametrize("run_time", [False, True])
def test_the_multi_arc_parameter_jacobian_is_exact(kernel_cache: "Path", run_time: bool) -> None:
    """On the jerk-limited move's answer (a riding arc of order 2, symbolic and at run
    time): every row's parameter gradient, Psi through the segments, the jumps."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                 outline_above=0 if run_time else OUTLINE_ABOVE_OPS)
    r = h.solve([1.0, 1.0, 1.0, 8.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    assert_parameter_jacobian(r.shooting, np.asarray(r.solution.v, dtype=float))


def test_an_arm_s_multi_arc_parameter_jacobian_is_exact(arm: Homotopy) -> None:
    """On the two-link arm: riding its elbow's rate limit twice, and touching its angle
    limit (the masses, lengths and bounds through every kind of row)."""
    r, _ = solve(arm, ARM, [100.0, 0.7 * 0.5131], LOOSE_ANGLES)
    assert isinstance(r, HomotopySuccess)
    assert_parameter_jacobian(r.shooting, np.asarray(r.solution.v, dtype=float))
    base = [*ARM[:5], 0.0, *ARM[6:]]
    _, z = solve(arm, base, LOOSE_RATES, LOOSE_ANGLES)
    r2, _ = solve(arm, base, LOOSE_RATES, [-100.0, -100.0, 100.0, 0.5 * z[:, 1].max()])
    assert any(a[0] == "touch" for a in r2.arcs)
    assert isinstance(r2, HomotopySuccess)
    assert_parameter_jacobian(r2.shooting, np.asarray(r2.solution.v, dtype=float))


def test_the_flow_s_time_derivative_is_exact(kernel_cache: "Path") -> None:
    """``dfdt`` and ``boundary_dfdt`` (a rate row's t-derivative, ``N_xt F + N_x F_t``) on
    a forced axis ``x'' = u + a sin t`` with a position limit: they agree with central
    differences in t at fixed z."""
    import sympy as sp

    from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
    t, x, v, u = sp.symbols("t x v u", real=True)
    a, ell = sp.symbols("a ell", positive=True)
    prob = OptimalControlProblem(
        name="forced_axis", time=t, states=[x, v], controls=[u], params=[a, ell],
        dynamics=[v, u + a * sp.sin(t)], running_cost=u ** 2 / 2, initial_state=[0, 0],
        final_state={x: 1, v: 0}, final_time=2, control_sets=[Box(u, -20, 20)],
        path_constraints=[PathConstraint(x - ell, "x_max")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = Homotopy(prob, cache_dir=kernel_cache)
    k = h.family.exact_kernels
    p = np.r_[0.7, 0.8, np.zeros(len(k.param_names) - 2)]       # a, ell; any more zero
    z = np.array([0.8, 0.0, -3.0, 1.2])
    for tt in (0.3, 1.1):
        dt = 1e-6
        arc = k.initial_arc(tt, z, p) if k.N_MODES else None
        fd = (np.asarray(k.rhs_arc(tt + dt, z, p, arc))
              - np.asarray(k.rhs_arc(tt - dt, z, p, arc))) / (2 * dt)
        assert np.abs(fd).max() > 0.1                             # the forcing is there
        np.testing.assert_allclose(k.dfdt(tt, z, p, arc), fd, atol=1e-7)
        fd = (np.asarray(k.boundary_rhs(0, tt + dt, z, p))
              - np.asarray(k.boundary_rhs(0, tt - dt, z, p))) / (2 * dt)
        np.testing.assert_allclose(k.boundary_dfdt(0, tt, z, p), fd, atol=1e-6)


def test_run_time_riding_has_no_time_part_on_an_autonomous_problem(kernel_cache: "Path") -> None:
    """Run-time riding solves its law with time as one more column of the riding
    system's right-hand sides (riding_dfdt); on the autonomous jerk-limited move it is
    zero, exactly."""
    h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                 outline_above=0)
    r = h.solve([1.0, 1.0, 1.0, 8.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    assert isinstance(r, HomotopySuccess)
    sh, v = r.shooting, np.asarray(r.solution.v, dtype=float)
    assert isinstance(sh, MultiArcShooting)
    assert sh.kernels.system.riding is not None
    _kind, aid, ta, _tb, za, _, _ = next(
        s for s in sh.evaluate(v).segments if s.kind == "boundary" and s.t_end > s.t_start)
    assert aid is not None
    assert np.array_equal(sh.kernels.boundary_dfdt(aid, ta, za, sh.params), np.zeros(len(za)))
