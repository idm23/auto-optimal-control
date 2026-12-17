"""The rules that change a structure: touches, splits, merges, retirements and reversal."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control.route import arc_values, reversal, rises, sampling, splits, structures, touches
from auto_optimal_control.route.solve import Solve
from auto_optimal_control.shooting import MultiArcShooting
from tests.route_stubs import UNKNOWNS, sampled, stub_solver, stub_structure

if TYPE_CHECKING:
    from pytest import MonkeyPatch



def test_collapsed_order1_arc_becomes_a_touch_only_under_r20(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R20: an order-1 arc of zero width that still carries a jump is kept as a
    touch point; without the rule, or with no jump, it goes."""
    import numpy as np

    arcs = [("boundary", 0), ("boundary", 1)]
    values = [(0.1, 0.4, np.array([0.015])), (0.6312, 0.6312, np.array([2.7e-6]))]
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1])
    h.settings.collapsed_touches = False
    assert structures.retire(h, shoot, UNKNOWNS) == ([("boundary", 0)], [values[0]])
    h.settings.collapsed_touches = True
    retired = structures.retire(h, shoot, UNKNOWNS)
    assert retired is not None
    out_a, out_v = retired
    assert out_a == [("boundary", 0), ("touch", 1)]
    assert out_v[1] == pytest.approx((0.6312, 2.7e-6))
    assert h.diagnostics.rules.get("R20 collapse") == 1
    # A collapsed arc whose jump is zero is gone, as before.
    values[1] = (0.6312, 0.6312, np.array([0.0]))
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1])
    h.settings.collapsed_touches = True
    assert structures.retire(h, shoot, UNKNOWNS) == ([("boundary", 0)], [values[0]])


def test_order1_touches_become_short_arcs_for_the_exact_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R20: the exact problem gets each order-1 touch as an arc centred on it,
    carrying its jump; touches of higher order stay touches."""
    import numpy as np

    arcs = [("boundary", 0), ("touch", 1), ("touch", 2)]
    values = [(0.1, 0.4, np.array([0.015])), (0.63, 3e-6), (1.2, 0.5)]
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1, 2], duration=1.5)
    out = touches.touch_arcs(h.family.kr, shoot, UNKNOWNS, widths=(1e-3, 1e-2))
    assert len(out) == 2
    for (new_a, new_v), rel in zip(out, (1e-3, 1e-2), strict=True):
        assert new_a == [("boundary", 0), ("boundary", 1), ("touch", 2)]
        lo, hi, pi = new_v[1]
        assert (lo + hi) / 2 == pytest.approx(0.63)
        assert hi - lo == pytest.approx(rel * 1.5)
        assert np.asarray(pi).tolist() == [3e-6]
        assert new_v[2] == (1.2, 0.5)
    # Nothing to do without an order-1 touch.
    h, shoot = stub_structure(monkeypatch, arcs[:1] + arcs[2:], values[:1] + values[2:], [1, 1, 2])
    assert touches.touch_arcs(h.family.kr, shoot, UNKNOWNS) == []


def test_split_gap_is_the_normal_form() -> None:
    """Rule R27: the split's gap is centred on the density's minimum, with half-width
    h, h^2 = -6 eta_min / eta'' (Lemma E3), sqrt(3) times where eta < 0."""
    import numpy as np

    t = np.linspace(0.0, 1.0, 2001)
    eta_min, curv, tm = -0.02, 8.0, 0.4
    eta = eta_min + 0.5 * curv * (t - tm) ** 2
    # mu(t) = int_t^1 eta, so that eta = -dmu/dt.
    mu = np.concatenate([[0.0], np.cumsum(0.5 * (eta[1:] + eta[:-1]) * np.diff(t))])
    mu = mu[-1] - mu
    gap = splits.split_gap(t, mu, eta=eta)
    assert gap is not None
    a, b, level = gap
    assert np.interp(a, t, mu) == pytest.approx(level) and np.interp(b, t, mu) == pytest.approx(level)
    h = np.sqrt(-6 * eta_min / curv)
    assert (a + b) / 2 == pytest.approx(tm, abs=1e-6)
    assert (b - a) / 2 == pytest.approx(h, rel=1e-4)
    assert (b - a) / 2 == pytest.approx(np.sqrt(3) * np.sqrt(-2 * eta_min / curv), rel=1e-4)
    # A negative window between two jumps of eta (a held set, Lemma P): the gap is the
    # window, a little widened on each side.
    eta = np.where((t > 0.5) & (t < 0.52), -0.5, 4.0)
    mu = np.concatenate([[0.0], np.cumsum(0.5 * (eta[1:] + eta[:-1]) * np.diff(t))])
    mu = mu[-1] - mu
    gap = splits.split_gap(t, mu, eta=eta)
    assert gap is not None
    a, b, _ = gap
    assert 0.497 < a < 0.5 and 0.52 < b < 0.523
    # The density nowhere negative: no split.
    assert splits.split_gap(t, -np.cumsum(np.full_like(t, 1e-3)),
                               eta=np.full_like(t, 1e-3 / (t[1] - t[0]))) is None


def test_a_split_is_taken_only_if_it_resolves_the_rise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R28: a split solution counts only with no rise left on the limit's arcs and
    no piece or gap of zero width (V4)."""
    import numpy as np

    h, shoot = stub_structure(monkeypatch, [("boundary", 0), ("boundary", 0)],
                               [(0.2, 0.4, np.zeros(1)), (0.5, 0.7, np.zeros(1))], [1])
    h.memory.split_limit = 0
    monkeypatch.setattr(sampling, "densities", lambda *a: [(0, None, None, 0.0, 1.0), (0, None, None, 0.0, 1.0)])
    assert rises.split_resolved(h, shoot, UNKNOWNS)
    monkeypatch.setattr(sampling, "densities", lambda *a: [(0, None, None, 1e-3, 1.0), (0, None, None, 0.0, 1.0)])
    assert not rises.split_resolved(h, shoot, UNKNOWNS)
    monkeypatch.setattr(sampling, "densities", lambda limits, shoot, v: [(0, None, None, 0.0, 1.0)])
    monkeypatch.setattr(arc_values, "arcs_of", lambda shoot, v: ([("boundary", 0), ("boundary", 0)],
                                                         [(0.2, 0.4, np.zeros(1)), (0.4, 0.7, np.zeros(1))]))
    assert not rises.split_resolved(h, shoot, UNKNOWNS)       # the gap closed


def _two_rising_arcs(
    monkeypatch: pytest.MonkeyPatch,
) -> "tuple[Solve, MultiArcShooting, list[tuple[float, float, NDArray[np.float64]]]]":
    """Two order-1 arcs whose multipliers both rise over the window [0.5, 0.52] (another
    limit held there, Lemma P): limit 0 with mu ~ 3 and a small relative rise, limit 1
    with mu ~ 1e-4 that dips below zero before the window."""
    import types

    import numpy as np

    def mu0(t: float) -> np.float64:
        return 3 * (0.9 - t) / 0.8 + 0.1 * np.clip((t - 0.5) / 0.02, 0, 1) - 0.1

    def mu1(t: float) -> np.float64:
        return 1e-4 * (0.8 - t) / 0.6 + 2e-4 * np.clip((t - 0.5) / 0.02, 0, 1) - 2e-4

    arcs = [("boundary", 0), ("boundary", 1)]
    values = [(0.1, 0.9, np.array([mu0(0.1)])), (0.2, 0.8, np.array([mu1(0.2)]))]
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1], duration=1.0, names=["a_min", "b_min"])
    h.settings.trim_rising = h.settings.exit_before_saturation = h.settings.split_normal_form = False
    t = np.linspace(0.0, 1.0, 801)
    monkeypatch.setattr(shoot, "params", None, raising=False)
    monkeypatch.setattr(shoot, "kernels", types.SimpleNamespace(
        N_CONSTRAINTS=2, arc_constraints=lambda aid: (0, 1),
        boundary_multiplier=lambda aid, t_, z, p: np.array([mu0(t_), mu1(t_)])), raising=False)
    monkeypatch.setattr(shoot, "trajectory", lambda v, n: sampled(
        t, t, arc=np.full(len(t), 2),
        active=np.stack([(t >= 0.1) & (t <= 0.9), (t >= 0.2) & (t <= 0.8)], axis=1)))
    return h, shoot, values


def test_r5_splits_the_largest_relative_rise_under_r33(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R33: scaling a limit by k scales its multiplier by 1/k, so R5 compares rises
    relative to each arc's largest multiplier. Without the rule the large multiplier's
    small rise is split; with it, the arc whose multiplier dips below zero."""
    h, shoot, _ = _two_rising_arcs(monkeypatch)
    h.settings.relative_rise = False
    splits.split_rising(h, shoot, UNKNOWNS)
    assert h.memory.split_limit == 0
    h.settings.relative_rise = True
    out = splits.split_rising(h, shoot, UNKNOWNS)
    assert h.memory.split_limit == 1
    assert out is not None
    assert out[0][0] == [("boundary", 0), ("boundary", 1), ("boundary", 1)]
    assert h.diagnostics.rules.get("R33") == 1


def test_wider_gaps_seeded_by_continuity_under_r34(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R34: after R5's gaps, the split is offered with the first piece keeping the
    arc's entry jump, and the gap wider by half and twice the rise's stretch."""
    import numpy as np

    h, shoot, values = _two_rising_arcs(monkeypatch)
    h.settings.relative_rise = True
    h.settings.wide_gaps = False
    plain = splits.split_rising(h, shoot, UNKNOWNS)
    h.settings.wide_gaps = True
    out = splits.split_rising(h, shoot, UNKNOWNS)
    assert out is not None and plain is not None
    assert len(out) == len(plain) + 2
    gaps = []
    for arcs, vals in out[len(plain):]:
        assert arcs == [("boundary", 0), ("boundary", 1), ("boundary", 1)]
        (a1, b1, p1), (a2, b2, _) = vals[1], vals[2]
        assert a1 == values[1][0] and b2 == values[1][1]
        assert np.asarray(p1).tolist() == values[1][2].tolist()      # continuity: the entry jump kept
        gaps.append((b1, a2))
    # Widened by half and by twice the rise's stretch w on each side: 2w and 5w wide,
    # about the same stretch, which lies in the window.
    (lo1, hi1), (lo2, hi2) = gaps
    assert (hi2 - lo2) / (hi1 - lo1) == pytest.approx(2.5, rel=1e-9)
    assert (lo1 + hi1) / 2 == pytest.approx((lo2 + hi2) / 2)
    assert lo2 < lo1 < 0.5 < 0.52 < hi1 < hi2
    assert h.diagnostics.rules.get("R34") == 2
    assert np.all(np.isfinite([lo1, hi1, lo2, hi2]))


def test_an_order1_arc_with_a_negative_entry_multiplier_goes_under_r31(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R31: 0 <= mu <= pi on an order-1 arc (Lemma H), so an arc whose entry
    multiplier pi is negative is retired; without the rule it stays."""
    import numpy as np

    arcs = [("boundary", 0), ("boundary", 1)]
    values = [(0.1, 0.4, np.array([0.015])), (0.2, 0.3, np.array([-5e-4]))]
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1])
    h.settings.retire_negative = False
    assert structures.retire(h, shoot, UNKNOWNS) is None
    h.settings.retire_negative = True
    assert structures.retire(h, shoot, UNKNOWNS) == ([("boundary", 0)], [values[0]])
    assert h.diagnostics.rules.get("R31") == 1
    # A jump at rounding level is not a death.
    values[1] = (0.2, 0.3, np.array([-1e-12]))
    h, shoot = stub_structure(monkeypatch, arcs, values, [1, 1])
    h.settings.retire_negative = True
    assert structures.retire(h, shoot, UNKNOWNS) is None


def test_touches_become_arcs_from_a_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R20's conversion, from a structure rather than a shooting (R32 uses it on
    the births it offers)."""
    import numpy as np

    h, _ = stub_structure(monkeypatch, [], [], [1, 2])
    arcs = [("boundary", 0), ("touch", 0), ("touch", 1)]
    values = [(0.1, 0.3, np.array([0.2])), (0.5, 1e-5), (0.7, 0.1)]
    (a1, v1), = touches.touches_as_arcs(h.family.kr, arcs, values, 2.0, widths=(1e-2,))
    assert a1 == [("boundary", 0), ("boundary", 0), ("touch", 1)]
    assert v1[1][0] == pytest.approx(0.49) and v1[1][1] == pytest.approx(0.51)
    nu = v1[1][2]
    assert isinstance(nu, np.ndarray) and nu.tolist() == [1e-5] and v1[2] == (0.7, 0.1)
    assert touches.touches_as_arcs(h.family.kr, arcs[:1] + arcs[2:], values[:1] + values[2:], 2.0) == []


def test_a_convex_order2_touch_becomes_an_arc_under_r35(monkeypatch: "MonkeyPatch") -> None:
    """Rule R35: a touch is a local maximum of its limit, so g'' <= 0 there. A touch
    where g' rises through zero (g'' > 0) becomes a short arc about it, clear of its
    neighbours' events, the touch's jump as the arc's entry jump; a concave one stays."""

    import numpy as np

    from auto_optimal_control.symbolic import lemmas

    t = np.linspace(0.0, 1.0, 801)

    def setup(
        monkeypatch: pytest.MonkeyPatch, curv: Sequence[float],
    ) -> "tuple[Solve, MultiArcShooting, list[tuple[float, float]]]":
        arcs = [("touch", 0), ("touch", 1)]
        values = [(0.5, 0.2), (0.5004, 0.1)]
        h, shoot = stub_structure(monkeypatch, arcs, values, [2, 2], duration=1.0)
        h.settings.touch_curvature = True
        monkeypatch.setattr(shoot, "kernels", None, raising=False)
        monkeypatch.setattr(shoot, "params", None, raising=False)
        monkeypatch.setattr(shoot, "trajectory", lambda v, n_points=801: sampled(
            t, t[:, None], u=np.zeros((len(t), 1))))

        class Objects:                     # g_c' = curv_c (t - t_touch)
            def __init__(self, k: None, p: None) -> None:
                pass

            def rate_parts(self, c: int, t_: float, z: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
                return np.zeros(1), curv[c] * (t_ - values[c][0])

            def curvature(self, c: int, t_: float, z: NDArray[np.float64], u: NDArray[np.float64]) -> float:
                return curv[c]

        monkeypatch.setattr(lemmas, "LimitObjects", Objects)
        return h, shoot, values

    h, shoot, _values = setup(monkeypatch, [2.0, -2.0])
    assert set(touches.touch_curvatures(h.family.kr, shoot, UNKNOWNS)) == {0}
    retired = structures.retire(h, shoot, UNKNOWNS)
    assert retired is not None
    out_a, out_v = retired
    assert out_a == [("boundary", 0), ("touch", 1)]
    lo, hi, pi = out_v[0]
    assert (lo + hi) / 2 == pytest.approx(0.5) and hi - lo == pytest.approx(2 * 0.25 * 0.0004)
    assert np.asarray(pi).tolist() == [0.2, 0.0]
    assert h.diagnostics.rules.get("R35") == 1
    h, shoot, _ = setup(monkeypatch, [-2.0, -2.0])
    assert touches.touch_curvatures(h.family.kr, shoot, UNKNOWNS) == {}
    assert structures.retire(h, shoot, UNKNOWNS) is None


def test_an_order2_arc_whose_multiplier_rises_is_split_only_under_r36(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R36 (Lemma H2): on an order-2 arc mu is convex and falls to zero, so a rise
    is a wrong structure as at order 1. Without the rule an order-2 arc is never split;
    with it the arc is split about the rise, the second piece entering with
    ``(-mu', mu)``, and each piece is also offered alone."""
    import types

    import numpy as np

    def mu(t: float) -> np.float64:     # falls, rises over [0.5, 0.55] (another limit's arc), falls to 0 at 0.9
        return 1e-3 * (0.9 - t) + 4e-4 * np.clip((t - 0.5) / 0.05, 0, 1)

    def dmu(
        t: NDArray[np.float64],
    ) -> NDArray[np.float64]:    # its exact rate (the stub's boundary_multiplier_rate_batch)
        t = np.asarray(t, dtype=float)
        return np.asarray(-1e-3 + 8e-3 * ((t > 0.5) & (t < 0.55)), dtype=float)[:, None]

    arcs = [("boundary", 0)]
    values = [(0.2, 0.9, np.array([3e-3, mu(0.2)]))]
    h, shoot = stub_structure(monkeypatch, arcs, values, [2], duration=1.0, names=["w_min"])
    h.settings.trim_rising = h.settings.exit_before_saturation = h.settings.split_normal_form = False
    h.settings.relative_rise = h.settings.wide_gaps = False
    t = np.linspace(0.0, 1.0, 801)
    monkeypatch.setattr(shoot, "params", None, raising=False)
    monkeypatch.setattr(shoot, "kernels", types.SimpleNamespace(
        N_CONSTRAINTS=1, arc_constraints=lambda aid: (0,),
        boundary_multiplier=lambda aid, t_, z, p: mu(t_),
        boundary_multiplier_rate_batch=lambda aid, duration, z_mat, p: dmu(duration)), raising=False)
    monkeypatch.setattr(shoot, "trajectory", lambda v, n: sampled(
        t, t, arc=np.zeros(len(t), int), active=((t >= 0.2) & (t <= 0.9))[:, None]))
    h.settings.order2_rise = False
    assert splits.split_rising(h, shoot, UNKNOWNS) is None
    h.settings.order2_rise = True
    out = splits.split_rising(h, shoot, UNKNOWNS)
    assert h.diagnostics.rules.get("R36") == 1
    assert out is not None
    halves = [vals for a, vals in out if len(a) == 2]
    alone = [vals for a, vals in out if len(a) == 1]
    assert halves and alone
    for (a1, b1, p1), (a2, b2, p2) in halves:
        assert a1 == 0.2 and b2 == 0.9 and b1 < 0.502 and a2 > 0.548   # 2% narrower or wider
        assert np.allclose(p1, values[0][2]) and np.asarray(p2)[1] == pytest.approx(mu(float(a2)), rel=1e-2)
    ends = sorted(round(float(v[0][1]), 3) for v in alone if v[0][0] == 0.2)
    starts = sorted(round(float(v[0][0]), 3) for v in alone if v[0][1] == 0.9)
    assert ends and max(ends) < 0.5 and starts and min(starts) > 0.55


def test_r36_seeds_stay_finite_where_a_junction_is_sampled_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A trajectory samples each junction from both sides, so a time can repeat on an
    arc. R36's jump seed takes mu' there, and a difference across the repeated time
    made it NaN, so every split it offered failed to propagate."""
    import types

    import numpy as np

    def mu(t: float) -> np.float64:
        return 1e-3 * (0.9 - t) + 4e-4 * np.clip((t - 0.5) / 0.05, 0, 1)

    def dmu(t: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(t, dtype=float)
        return np.asarray(-1e-3 + 8e-3 * ((t > 0.5) & (t < 0.55)), dtype=float)[:, None]

    arcs = [("boundary", 0)]
    values = [(0.2, 0.9, np.array([3e-3, mu(0.2)]))]
    h, shoot = stub_structure(monkeypatch, arcs, values, [2], duration=1.0, names=["w_min"])
    h.settings.trim_rising = h.settings.exit_before_saturation = h.settings.split_normal_form = False
    h.settings.relative_rise = h.settings.wide_gaps = False
    h.settings.order2_rise = True
    t = np.sort(np.concatenate([np.linspace(0.0, 1.0, 801), [0.6, 0.7]]))   # two repeats
    monkeypatch.setattr(shoot, "params", None, raising=False)
    monkeypatch.setattr(shoot, "kernels", types.SimpleNamespace(
        N_CONSTRAINTS=1, arc_constraints=lambda aid: (0,),
        boundary_multiplier=lambda aid, t_, z, p: mu(t_),
        boundary_multiplier_rate_batch=lambda aid, duration, z_mat, p: dmu(duration)), raising=False)
    monkeypatch.setattr(shoot, "trajectory", lambda v, n: sampled(
        t, t, arc=np.zeros(len(t), int), active=((t >= 0.2) & (t <= 0.9))[:, None]))
    out = splits.split_rising(h, shoot, UNKNOWNS)
    assert out
    for _, vals in out:
        for val in vals:
            assert np.all(np.isfinite(np.atleast_1d(val[2])))


def test_arcs_of_one_limit_merge_across_another_limits_arc() -> None:
    """Lemma E4 and R11: two arcs of one limit whose gap has closed are one arc, entered
    with both jumps, even when an arc of another limit starts between them."""
    import numpy as np

    h = stub_solver()
    h.settings.merge_touching = True
    arcs = [("boundary", 0), ("boundary", 1), ("boundary", 0)]
    values = [(0.50, 0.5385, np.array([0.008])),          # tau4_min, first piece
              (0.537, 0.657, np.array([0.19, 0.01])),     # w3_min starts between them
              (0.5385, 0.749, np.array([0.043]))]         # tau4_min, second piece
    out_a, out_v = structures.merge_touching(h, arcs, values)
    assert out_a == [("boundary", 0), ("boundary", 1)]
    merged = next(v for a, v in zip(out_a, out_v, strict=True) if a == ("boundary", 0))
    assert merged[0] == 0.50 and merged[1] == 0.749
    np.testing.assert_allclose(merged[2], [0.051])
    # A gap that is still open is left alone.
    values[2] = (0.540, 0.749, np.array([0.043]))
    assert len(structures.merge_touching(h, arcs, values)[0]) == 3


def test_touch_on_its_own_limits_arc_is_absorbed() -> None:
    """Lemma IT and R66: a touch point of a limit that lies on an arc of that limit (its
    closure included) joins the arc, its jump added to the arc's entry jump; a touch of
    another limit, or one off the arc, is left alone."""
    import numpy as np

    h = stub_solver()
    h.settings.merge_touching = True
    h.settings.absorb_touches = True
    arcs = [("boundary", 0), ("touch", 0), ("touch", 1), ("touch", 0), ("boundary", 1)]
    values = [(0.12, 0.73, np.array([0.5])),   # tau1_max
              (0.28, 0.3),                      # tau1_max touch on it: absorbed
              (0.40, 0.2),                      # another limit's touch: kept
              (0.80, 0.1),                      # off the arc: kept
              (0.95, 1.10, np.array([0.1, 0.0]))]
    out_a, out_v = structures.merge_touching(h, arcs, values)
    assert out_a == [("boundary", 0), ("touch", 1), ("touch", 0), ("boundary", 1)]
    np.testing.assert_allclose(out_v[0][2], [0.8])
    assert values[0][2][0] == 0.5                # the caller's values are not changed
    # At the arc's end (the closure).
    values = [(0.12, 0.73, np.array([0.5])), (0.73, 0.3)]
    out_a, out_v = structures.merge_touching(h, arcs[:2], values)
    assert out_a == [("boundary", 0)]
    np.testing.assert_allclose(out_v[0][2], [0.8])
    # Order 2: the jump carried to the entry is nu (1, t_c - t_in) (E4's shift).
    values = [(0.2, 0.6, np.array([0.1, 0.02])), (0.5, 0.4)]
    out_a, out_v = structures.merge_touching(h, arcs[:2], values)
    np.testing.assert_allclose(out_v[0][2], [0.5, 0.02 + 0.4 * 0.3])
    # An arc ridden from the start has no entry jump: the touch stays.
    values = [(-np.inf, 0.73, np.array([0.5])), (0.5, 0.3)]
    assert len(structures.merge_touching(h, arcs[:2], values)[0]) == 2
    # Off by default.
    h.settings.absorb_touches = False
    assert len(structures.merge_touching(h, arcs[:2], values)[0]) == 2


def test_reversal_maps_an_order2_arcs_jump_by_its_measure() -> None:
    """Lemma F2 (R4): an order-2 arc's jump (pi_1, pi_2) is its measure's mass and first
    moment about the entry. Under t -> T - t the measure reflects, so the reflected arc's
    jump, computed from the reflected measure, is what ``reversal.reflected`` maps to; order-1
    jumps and touches keep their values."""
    import numpy as np


    duration, a, b = 2.0, 0.3, 1.1
    # An asymmetric measure on [a, b]: atoms at both ends and a density between.
    tau = np.linspace(a, b, 4001)
    dens = (tau - a) ** 2 * np.exp(-3 * (tau - a))
    w = np.full_like(tau, (b - a) / (len(tau) - 1))
    w[[0, -1]] /= 2
    mass_c, mom_c = (dens * w).sum(), (dens * w * (tau - a)).sum()
    nu_in, nu_out = 0.07, 0.31

    def jump(
        entry: float, exit_: float, nu_at_entry: float, nu_at_exit: float, moment_about_entry: float,
    ) -> NDArray[np.float64]:
        return np.array([nu_at_entry + mass_c + nu_at_exit, moment_about_entry + nu_at_exit * (exit_ - entry)])

    forward = jump(a, b, nu_in, nu_out, mom_c)
    # The reversed arc on [T - b, T - a]: atoms swap ends, the density's moment about
    # the reversed entry is the moment of the original about its exit.
    reversed_ = jump(duration - b, duration - a, nu_out, nu_in, mass_c * (b - a) - mom_c)
    arcs = [("boundary", 0), ("boundary", 1), ("touch", 2)]
    values = [(duration - b, duration - a, reversed_), (0.2, 0.5, np.array([0.4])), (1.5, 0.9)]
    f_arcs, f_vals = reversal.reflected(arcs, values, duration, [3, 4, 5])
    assert [c for _, c in f_arcs] == [3, 4, 5]
    lo, hi, pi = f_vals[0]
    assert np.isclose(lo, a) and np.isclose(hi, b)
    assert np.allclose(pi, forward)
    assert np.allclose(f_vals[1][2], [0.4]) and np.isclose(f_vals[1][0], 1.5)
    assert np.isclose(f_vals[2][0], 0.5) and f_vals[2][1] == 0.9
