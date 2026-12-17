"""Extremals generated from one end, and the embedding that answers queries from them.

A single jerk-limited axis in minimum time with acceleration limits (order 1):
as stated its jerk is bang-bang, so arcs are entered at a corner; with the
secondary jerk cost the control law is continuous, so entries are tangential.
Both ends are parameters, so one set of kernels generates and polishes.
"""

import contextlib
import warnings
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Unpack

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import arc_values
from auto_optimal_control.embedding import EndpointIndex, ExtremalSet
from auto_optimal_control.examples import jerk_limited_min_time
from auto_optimal_control.generation import ExtremalGenerator, GeneratorOptions, RejectedError
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.policy import SecondaryCost
from auto_optimal_control.polishing import Polisher, PolishSuccess
from auto_optimal_control.problem import Box, OptimalControlProblem, PathConstraint
from auto_optimal_control.shooting import MultiArcShooting

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import TempPathFactory

    from auto_optimal_control.generation import Extremal


def axis_between() -> OptimalControlProblem:
    """``x''' = j``, ``|j| <= J``, ``|a| <= A``, in minimum time from ``(x0, v0, a0)`` to ``(xf, vf, af)``."""
    t, x, v, a, j = sp.symbols("t x v a j", real=True)
    jerk, accel = sp.symbols("J A", positive=True)
    e0, ef = sp.symbols("x0 v0 a0", real=True), sp.symbols("xf vf af", real=True)
    return OptimalControlProblem(
        name="axis_between", time=t, states=[x, v, a], controls=[j], params=[*e0, *ef, jerk, accel],
        dynamics=[v, a, j], running_cost=1, initial_state=dict(zip([x, v, a], e0, strict=True)),
        final_state=dict(zip([x, v, a], ef, strict=True)), control_sets=[Box(j, -jerk, jerk)],
        path_constraints=[PathConstraint(a - accel, "a_max"), PathConstraint(-a - accel, "a_min")])


def params(x0: NDArray[np.float64], xf: NDArray[np.float64]) -> list[float]:
    """The parameter vector for the ends ``x0`` and ``xf``, with unit limits."""
    return [*x0, *xf, 1.0, 1.0]


@pytest.fixture(scope="module")
def bang(tmp_path_factory: "TempPathFactory") -> Homotopy:
    """The axis in minimum time, solved as stated."""
    return Homotopy(axis_between(), cache_dir=tmp_path_factory.mktemp("k"), policy="as_stated")


@pytest.fixture(scope="module")
def smooth(tmp_path_factory: "TempPathFactory") -> Homotopy:
    """The axis in minimum time with a secondary cost."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Homotopy(axis_between(), cache_dir=tmp_path_factory.mktemp("k"),
                        policy=SecondaryCost())


def generate(
    h: Homotopy, n: int, seed: int = 0, moving: bool = False, **kwargs: Unpack[GeneratorOptions],
) -> "tuple[ExtremalGenerator, list[Extremal]]":
    """``n`` draws from rest at 0 (or, ``moving``, from a random speed and acceleration)."""
    gen = ExtremalGenerator.from_homotopy(h, params(np.zeros(3), np.zeros(3)), **kwargs)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x0 = np.array([0.0, *rng.uniform(-0.5, 0.5, 2)]) if moving else np.zeros(3)
        with contextlib.suppress(RejectedError):
            out.append(gen.generate(x0, rng.normal(size=3), rng.uniform(0.5, 6), rng=rng))
    return gen, out


@pytest.fixture(scope="module")
def bang_set(bang: Homotopy) -> "tuple[ExtremalGenerator, list[Extremal]]":
    """Generated bang-bang extremals, from rest and from moving starts."""
    gen, rest = generate(bang, 80)
    _, moving = generate(bang, 80, seed=1, moving=True)
    return gen, rest + moving


def assert_valid(samples: "Sequence[Extremal]") -> None:
    """Assert that each extremal meets every first-order condition."""
    for e in samples:
        assert e.junction_residual < 1e-9
        assert e.checks is not None
        assert e.checks.violation < 1e-8
        assert e.checks.multiplier_min > -1e-8
        assert e.checks.pi_min > -1e-8
        assert e.checks.hamiltonian < 1e-7      # H = 0 all along (free final time)


def test_generated_extremals_with_corner_entries_meet_every_condition(
    bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]",
) -> None:
    """Extremals that enter their arcs at a corner meet every condition."""
    gen, samples = bang_set
    assert not gen.regular
    assert len(samples) >= 120
    assert_valid(samples)
    with_arcs = [e for e in samples if e.arcs]
    assert len(with_arcs) >= 10
    assert any(len(e.arcs) >= 4 for e in with_arcs)            # two arcs, both limits


def test_generated_extremals_with_tangential_entries_meet_every_condition(smooth: Homotopy) -> None:
    """Extremals that enter their arcs tangentially meet every condition."""
    gen, samples = generate(smooth, 40, seed=1)
    assert gen.regular
    assert_valid(samples)
    k, p = gen.kernels, gen.params
    entered = 0
    for e in samples:
        shoot, v = gen.shooting_of(e)
        _, _, segs = shoot._evaluate(v, jac=False)
        for (_kind, c), (t_in, _, pi) in zip([a for a in e.arcs if a[0] == "enter"], e.values, strict=True):
            # dg/dt = 0 at the end of the free arc before the entry: the arrival is tangential.
            before = next(sg for sg in segs if sg[0] is None and abs(sg[3] - t_in) < 1e-12)
            rate = np.atleast_1d(k.constraint_rate(t_in, before[-1].z, p))[c]
            assert abs(rate) < 1e-7
            assert pi >= -1e-12
            entered += 1
    assert entered >= 3


def test_a_generated_extremal_solves_its_own_boundary_value_problem(
    bang: Homotopy, bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]",
) -> None:
    """A generated extremal is a root of the shooting problem between its ends."""
    _gen, samples = bang_set
    pol = Polisher(bang, params)
    for e in [s for s in samples if s.arcs][:4]:
        res = pol.solve(e.x0, e.xf, [e])
        assert isinstance(res, PolishSuccess), res
        assert abs(res.tf - e.tf) < 1e-8
        assert res.arcs == e.arcs


def test_an_arc_open_at_the_end_has_an_exact_jacobian(
    bang: Homotopy, bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]",
) -> None:
    """The Jacobian is exact for an arc still held at the final time."""
    gen, samples = bang_set
    open_end = [e for e in samples if e.arcs and e.arcs[-1][0] == "enter"]
    if not open_end:
        pytest.skip("no sample ends on an arc")
    e = open_end[0]
    shoot, v = gen.shooting_of(e)
    v = v + 1e-3 * np.random.default_rng(0).normal(size=len(v)) * np.abs(v).clip(1e-3)
    _res, jac = shoot.residual_jacobian(v)
    fd = np.zeros_like(jac)
    for i in range(len(v)):
        h = 1e-6 * max(1.0, abs(v[i]))
        vp, vm = v.copy(), v.copy()
        vp[i] += h
        vm[i] -= h
        fd[:, i] = (shoot.residual(vp) - shoot.residual(vm)) / (2 * h)
    assert np.allclose(jac, fd, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("d", [0.5, 2.0, 4.0, 8.0])
def test_rest_to_rest_from_the_embedding_matches_the_s_curve(
    bang: Homotopy, bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]", d: float,
) -> None:
    """A rest-to-rest query of the embedding gives the closed-form S-curve."""
    gen, samples = bang_set
    data = ExtremalSet.from_extremals(samples)
    index = EndpointIndex(data, invariant=[0])
    pol = Polisher(bang, params, generator=gen)
    x0, xf = np.zeros(3), np.array([d, 0.0, 0.0])
    ids, _ = index.nearest(x0, xf, k=24)
    res = pol.solve(x0, xf, [index.shifted(i, x0) for i in ids])
    assert isinstance(res, PolishSuccess), res
    tf, _, _ = jerk_limited_min_time(1.0, 1.0, 1e9, d)
    assert abs(res.tf - tf) < 1e-8


def test_the_structure_at_a_query_is_voted_by_its_neighbours(
    bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]",
) -> None:
    """The neighbours of a query rank the structures, and mostly name the right one."""
    _, samples = bang_set
    data = ExtremalSet.from_extremals(samples)
    held, rest = data.extremal(0), ExtremalSet.from_extremals(samples[1:])
    index = EndpointIndex(rest, invariant=[0])
    ranked = index.structures(held.x0, held.xf)
    assert abs(sum(p for _, p in ranked) - 1.0) < 1e-12
    assert all(a[1] >= b[1] for a, b in pairwise(ranked))
    hits = 0
    for i in range(1, 41):                     # leave one out over 40 samples
        e = data.extremal(i)
        others = ExtremalSet.from_extremals([*samples[:i], *samples[i + 1:]])
        hits += EndpointIndex(others, invariant=[0]).structures(e.x0, e.xf)[0][0] == tuple(e.arcs)
    assert hits >= 28
    arcs = ranked[0][0]
    assert all(tuple(rest.arcs[j]) == arcs for j in index.nearest_with(held.x0, held.xf, arcs, k=3))


def test_a_set_of_extremals_saves_and_loads(
    bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]", tmp_path: "Path",
) -> None:
    """A set of extremals is the same after saving and loading."""
    _, samples = bang_set
    data = ExtremalSet.from_extremals(samples)
    data.save(tmp_path / "set.npz")
    back = ExtremalSet.load(tmp_path / "set.npz")
    assert len(back) == len(data)
    assert np.array_equal(back.lam0, data.lam0) and back.arcs == data.arcs
    assert back.values == data.values
    assert (data + back).x0.shape == (2 * len(data), 3)


def test_an_arc_left_open_needs_open_end(bang: Homotopy) -> None:
    """An arc that is never left is refused without ``open_end``."""
    bang.params = np.array(params(np.zeros(3), np.array([4.0, 0, 0])))
    kx, px = bang.exact_kernels, bang.exact_params()
    with pytest.raises(ValueError, match="never left"):
        MultiArcShooting(kx, px, [("enter", 0)])
    shoot = MultiArcShooting(kx, px, [("enter", 0)], open_end=True)
    assert shoot.n_unknowns == shoot.n_base + 2          # t_in and pi, no exit


def test_learned_proposals_train() -> None:
    """The flow learns a distribution well enough to propose from it."""
    torch = pytest.importorskip("torch")
    from auto_optimal_control import learn

    rng = np.random.default_rng(0)
    c = rng.normal(size=(400, 3))
    y_mat = np.hstack([np.sin(c[:, :1]) + 0.05 * rng.normal(size=(400, 1)), c[:, 1:2] ** 2])
    flow, sc, sy = learn.train_flow(c, y_mat, epochs=40, batch=100)
    with torch.no_grad():
        nll = -flow.log_prob(torch.as_tensor(sy(y_mat), dtype=torch.float32),
                             torch.as_tensor(sc(c), dtype=torch.float32)).mean()
    assert float(nll) < 1.0                    # well below a standard normal's 2.84
    ys = learn.flow_proposals(flow, sc, sy, c[0], 16, seed=0)
    assert ys.shape == (16, 2)
    model, ss, sy2, se = learn.train_jepa(c, y_mat, y_mat[:, :1] + c[:, :1], epochs=20, batch=100)
    y, err = learn.jepa_refine(model, ss, sy2, se, c[0], y_mat[0, :1] + c[0, :1], y_mat[:4], steps=20)
    assert y.shape == (4, 2) and np.all(np.diff(err) >= 0)


def test_anchored_extremals_start_on_an_exact_entry(smooth: Homotopy) -> None:
    """An anchored extremal passes its anchor with an exact entry."""
    gen = ExtremalGenerator.from_homotopy(smooth, params(np.zeros(3), np.zeros(3)))
    k, p = gen.kernels, gen.params
    rng = np.random.default_rng(2)
    kept = []
    for _ in range(40):
        z = np.r_[0.0, rng.uniform(-0.5, 0.5, 2), rng.normal(size=3)]
        duration = rng.uniform(1, 5)
        with contextlib.suppress(RejectedError):
            kept.append(gen.generate_anchored(int(rng.integers(2)), z, 0.4 * duration, 0.6 * duration, rng=rng))
    assert len(kept) >= 15
    assert_valid(kept)
    anchored = [(e, name) for e in kept if (name := e.anchored)]
    assert len(anchored) >= 10
    for e, name in anchored:
        shoot, v = gen.shooting_of(e)
        _, _, segs = shoot._evaluate(v, jac=False)
        c = k.CONSTRAINT_NAMES.index(name)
        entries = [(cc, val[0]) for (kind, cc), val in zip([a for a in e.arcs if a[0] == "enter"], e.values,
                                                           strict=True)]
        t_in = next(t for cc, t in entries if cc == c)
        before = next(sg for sg in segs if sg[0] is None and abs(sg[3] - t_in) < 1e-12)
        assert abs(np.atleast_1d(k.constraint_rate(t_in, before[-1].z, p))[c]) < 1e-7


def test_a_constructed_anchor_is_a_peak_of_the_limit(smooth: Homotopy) -> None:
    """A constructed anchor is where the limit's function peaks."""
    # Drawn costates saturate the free jerk, and half the draws would bend the wrong
    # way; the anchor is built so the free motion meets the limit from inside.
    gen = ExtremalGenerator.from_homotopy(smooth, params(np.zeros(3), np.zeros(3)))
    k, p = gen.kernels, gen.params
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = int(rng.integers(2))
        z = gen._construct_anchor(c, 0.0, np.r_[0.0, rng.uniform(-0.5, 0.5, 2), rng.normal(size=3)])
        assert abs(k.constraint(0.0, z, p)[c]) < 1e-9
        assert abs(np.atleast_1d(k.constraint_rate(0.0, z, p))[c]) < 1e-9
        assert abs(k.hamiltonian(0.0, z, p)) < 1e-9
        assert gen._curvature(c, 0.0, z) < 0


def test_an_integration_past_its_evaluation_budget_rejects_the_draw(smooth: Homotopy) -> None:
    """A draw whose integration runs past its budget is rejected."""
    # A stiff or stalled integration must end the draw, not run on.
    gen = ExtremalGenerator.from_homotopy(smooth, params(np.zeros(3), np.zeros(3)))
    gen.max_nfev = 5
    rng = np.random.default_rng(0)
    for _ in range(5):
        z = np.r_[0.0, rng.uniform(-0.5, 0.5, 2), rng.normal(size=3)]
        with pytest.raises(RejectedError):
            gen.generate_anchored(0, z, 1.0, 2.0, rng=rng)


def test_the_entry_rows_have_exact_jacobians(smooth: Homotopy) -> None:
    """The anchor's and the start's Newton use the entry rows' exact gradients (the
    tangency, flow and Hamiltonian kernels): they agree with a central difference at
    the entries of generated extremals, and so do the limits' state gradients."""
    gen, samples = generate(smooth, 40, seed=1)
    k, p = gen.kernels, gen.params
    checked = 0
    for e in samples:
        shoot, v = gen.shooting_of(e)
        _, _, segs = shoot._evaluate(v, jac=False)
        for (_kind, c), (t_in, _, _) in zip([a for a in e.arcs if a[0] == "enter"], e.values, strict=True):
            before = next(sg for sg in segs if sg[0] is None and abs(sg[3] - t_in) < 1e-12)
            z = np.asarray(before[-1].z, dtype=float)
            # Off the junction a little, where every row is smooth.
            z = z + 1e-3 * np.random.default_rng(checked).normal(size=len(z)) * np.abs(z).clip(1e-2)
            for gap in (False, True):
                jac = gen._entry_jacobian(c, t_in, z, gap)
                fd_ = np.zeros_like(jac)
                for i in range(len(z)):
                    h = 1e-6 * max(1.0, abs(z[i]))
                    a, b = z.copy(), z.copy()
                    a[i] += h
                    b[i] -= h
                    fd_[:, i] = (gen._entry_rows(c, t_in, a, gap) - gen._entry_rows(c, t_in, b, gap)) / (2 * h)
                assert np.allclose(jac, fd_, rtol=1e-5, atol=1e-6), (gap, jac, fd_)
            n = k.N_STATES
            for cc in range(k.N_CONSTRAINTS):
                fd = [(k.constraint(t_in, z + h_ * np.eye(2 * n)[i], p)[cc]
                       - k.constraint(t_in, z - h_ * np.eye(2 * n)[i], p)[cc]) / (2 * h_)
                      for i in range(n) for h_ in [1e-6]]
                assert np.allclose(gen._limit_gradient(cc, t_in, z), fd, atol=1e-7)
            checked += 1
    assert checked >= 3


def test_the_jacobian_carries_exact_start_columns(monkeypatch: pytest.MonkeyPatch, smooth: Homotopy) -> None:
    """The fixed start's columns of the multi-arc Jacobian come from the STM
    (``start_columns``, used by the projection's ``vary_start``): they agree with a
    central difference in ``x0``, and the unknowns' columns are unchanged."""
    gen, samples = generate(smooth, 40, seed=1)
    e = next(s for s in samples if s.arcs)
    shoot, v = gen.shooting_of(e)
    _, j0, _ = shoot._evaluate(v, jac=True)
    monkeypatch.setattr(shoot, "start_columns", (0, 1, 2), raising=False)
    try:
        res, jac, _ = shoot._evaluate(v, jac=True)
    finally:
        shoot.start_columns = ()
    n = shoot.n_unknowns
    assert jac is not None
    assert jac.shape == (len(res), n + 3) and np.array_equal(jac[:, :n], j0)
    x0 = shoot.x0.copy()
    for j, i in enumerate((0, 1, 2)):
        h = 1e-3 * max(1.0, abs(x0[i]))
        out = []
        for sign in (1.0, -1.0):
            shoot.x0 = x0.copy()
            shoot.x0[i] += sign * h
            out.append(np.asarray(shoot.residual(v)))
        shoot.x0 = x0
        # The residual carries the integrator's noise (about 1e-8), which the difference
        # divides by 2h; its truncation is O(h^2). The tolerance is the exact-Jacobian
        # test's below.
        assert jac is not None
        assert np.allclose(jac[:, n + j], (out[0] - out[1]) / (2 * h), rtol=1e-3, atol=2e-4)


def test_multiple_shooting_has_an_exact_jacobian_and_the_same_answer(smooth: Homotopy) -> None:
    """Multiple shooting has an exact Jacobian and gives single shooting's answer."""
    _gen, samples = generate(smooth, 40, seed=1)
    e = max((s for s in samples if s.arcs and s.arcs[-1][0] == "exit"),
            key=lambda s: min(b - a for a, b, _ in s.values))
    pol = Polisher(smooth, params)
    pol.nodes, pol.continuation = 3, False
    shoot = pol._shooting(e.x0, e.xf, e.arcs)
    v = pol.carried(shoot, e, e.x0, e.xf)
    assert shoot.n_nodes == 2 * (len(e.arcs) + 1) and len(v) == shoot.n_unknowns
    assert np.max(np.abs(shoot.residual(v))) < 1e-7        # nodes on the trajectory: no defects
    w = v + 1e-6 * np.random.default_rng(0).normal(size=len(v)) * np.abs(v).clip(1e-3)
    _res, jac = shoot.residual_jacobian(w)
    fd = np.zeros_like(jac)
    for i in range(len(w)):
        # The residual carries the integrator's noise (about 1e-10), which a central
        # difference divides by h: at h = 1e-6 that is about 1e-4, at the tolerance.
        h = 1e-5 * max(1.0, abs(w[i]))
        a, b = w.copy(), w.copy()
        a[i] += h
        b[i] -= h
        fd[:, i] = (shoot.residual(a) - shoot.residual(b)) / (2 * h)
    assert np.allclose(jac, fd, rtol=1e-3, atol=2e-4)
    out, msg = pol._attempt(e.x0, e.xf, e, 1)
    assert out is not None, msg
    assert abs(out.tf - e.tf) < 1e-8


def test_an_answer_can_join_the_set_it_came_from(
    bang: Homotopy, bang_set: "tuple[ExtremalGenerator, Sequence[Extremal]]",
) -> None:
    """A solved query can be added to the set that proposed it."""
    _, samples = bang_set
    e = next(s for s in samples if s.arcs and s.arcs[-1][0] == "exit")
    pol = Polisher(bang, params)
    res = pol.solve(e.x0, e.xf, [e])
    assert isinstance(res, PolishSuccess), res
    data = ExtremalSet.from_extremals(samples)
    grown = data + pol.extremal_of(res, e.x0, e.xf)
    assert len(grown) == len(data) + 1 and grown.arcs[-1] == tuple(e.arcs)
    assert abs(grown.tf[-1] - e.tf) < 1e-8


def test_an_anchored_extremal_can_be_made_to_start_at_rest(smooth: Homotopy) -> None:
    """An anchored extremal can be moved to a start at rest."""
    gen = ExtremalGenerator.from_homotopy(smooth, params(np.zeros(3), np.zeros(3)))
    rng = np.random.default_rng(3)
    kept = []
    for _ in range(40):
        z = np.r_[0.0, rng.uniform(-0.5, 0.5, 2), rng.normal(size=3)]
        duration = rng.uniform(1, 5)
        with contextlib.suppress(RejectedError):
            kept.append(gen.generate_anchored(int(rng.integers(2)), z, 0.4 * duration, 0.6 * duration, rng=rng,
                                              start={1: 0.0, 2: 0.0}))
    assert kept
    assert_valid(kept)
    assert max(np.abs(e.x0[1:]).max() for e in kept) < 1e-8


def test_the_quasimetric_obeys_the_triangle_inequality_untrained() -> None:
    """The quasimetric obeys the triangle inequality before any training."""
    torch = pytest.importorskip("torch")
    from auto_optimal_control import learn

    torch.manual_seed(0)
    model = learn.Quasimetric(2, 1)
    x, y, z = (torch.randn(500, 2) for _ in range(3))
    px, py, pz = (torch.randn(500, 1) for _ in range(3))
    with torch.no_grad():
        dxz = model(x, px, z, pz)
        assert torch.all(dxz <= model(x, px, y, py) + model(y, py, z, pz) + 1e-5)
        assert torch.all(model(x, px, x, px) < 1e-5)


def test_an_arc_ridden_from_the_start_matches_a_vanishing_free_stretch(smooth: Homotopy) -> None:
    """An arc held from the start agrees with one after a vanishing free stretch."""
    # On a_max at t0, a free stretch of 2e-9 s before the arc is the old way to say it.
    start = np.array([0.0, 0.0, 1.0])
    end = np.array([3.0, 0.0, 0.0])
    r = smooth.solve(params(start, end), ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    assert isinstance(r, HomotopySuccess), r.message
    values = [arc_values(a) for a in r.shooting.unpack_arcs(r.solution.v)]
    assert values[0][0] < 1e-6
    kx, p = smooth.exact_kernels, smooth.exact_params()
    shoot = MultiArcShooting(kx, p, [("start", "a_max"), ("exit", "a_max"), ("boundary", "a_min")])
    shoot.tangent_junctions = True
    v = shoot.pack_arcs(r.solution.v[:shoot.n_base], [(0.0, values[0][1], np.zeros(1)), values[1]])
    w = v + 1e-5 * np.random.default_rng(0).normal(size=len(v)) * np.abs(v).clip(1e-3)
    _res, jac = shoot.residual_jacobian(w)

    def central(step: float) -> NDArray[np.float64]:
        fd = np.zeros_like(jac)
        for i in range(len(w)):
            h = step * max(1.0, abs(w[i]))
            a, b = w.copy(), w.copy()
            a[i] += h
            b[i] -= h
            fd[:, i] = (shoot.residual(a) - shoot.residual(b)) / (2 * h)
        return fd

    # The residual is piecewise smooth (the clipped jerk switches modes), so one
    # difference step can straddle a switch, and rounding spoils a step that is too
    # small. Each entry must match differences at one of two steps; a wrong Jacobian
    # matches neither.
    ok = np.zeros(jac.shape, dtype=bool)
    for step in (1e-6, 1e-5):
        ok |= np.isclose(jac, central(step), rtol=1e-3, atol=2e-4)
    assert ok.all()
    sol = shoot.solve_damped(v, tol=1e-9)
    assert sol.success, sol.residual_norm
    assert abs(sol.tf - r.solution.tf) < 1e-6
    d = shoot.diagnostics(sol.v)
    assert min(lo for lo, _ in d.boundary_mu) > -1e-8


def test_the_anchors_kernels_are_exact(smooth: Homotopy) -> None:
    """The anchors' Newton in the costates uses the free law's gradient ``du*/dz`` and the
    limit's ``d2g/dt2`` along the free flow with its gradient, all generated: they agree
    with central differences (the curvature with one of ``dg/dt`` along the flow)."""
    gen, samples = generate(smooth, 20, seed=1)
    k, p = gen.kernels, gen.params
    rng = np.random.default_rng(0)
    for e in samples[:4]:
        z = np.r_[e.x0, e.lam0] + 1e-2 * rng.normal(size=2 * len(e.x0))
        t = e.t0
        h = 1e-6
        fd = np.array([(np.asarray(k.control(t, z + h * d, p)) - np.asarray(k.control(t, z - h * d, p))) / (2 * h)
                       for d in np.eye(len(z))]).T
        np.testing.assert_allclose(k.control_gradient(t, z, p), fd, atol=1e-6)
        f = np.asarray(k.rhs(t, z, p), dtype=float)
        for c in range(k.N_CONSTRAINTS):
            a, az = k.constraint_acceleration(c, t, z, p)
            s = 1e-6
            def rate(w: NDArray[np.float64], tt: float, c: int = c) -> float:
                return float(np.atleast_1d(k.constraint_rate(tt, w, p))[c])
            fd_a = (rate(z + s * f, t + s) - rate(z - s * f, t - s)) / (2 * s)
            assert a == pytest.approx(fd_a, abs=1e-5)
            fd_z = np.array([(k.constraint_acceleration(c, t, z + h * d, p)[0]
                              - k.constraint_acceleration(c, t, z - h * d, p)[0]) / (2 * h)
                             for d in np.eye(len(z))])
            np.testing.assert_allclose(az, fd_z, atol=1e-5)
