"""Where the route's steps end: births, splits, deaths, crossings and ties located."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control.homotopy import Homotopy
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.shooting import MultiArcShooting, Tolerances
from tests.route_stubs import UNKNOWNS, bare_shooting, stub_structure

if TYPE_CHECKING:
    pass


def test_birth_fraction_is_the_secant_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R16: the step to the birth is the secant root of the peak excess (Lemma N)."""

    h = Homotopy.__new__(Homotopy)
    g = np.array([[-0.5, -1.0], [-0.1, -2.0], [-0.3, -1.0]])
    monkeypatch.setattr(h, "_free_samples", lambda shoot, v: [(np.arange(3.0), g, ())])
    scale = np.array([1.0, 1.0])
    # Limit 0 goes from peak -0.1 to +0.9 over the step: the target 2e-4 is reached
    # at (2e-4 + 0.1) / 1.0 of it.
    assert h._birth_fraction(bare_shooting(), UNKNOWNS, {0: 0.9}, scale) == pytest.approx(0.1002)
    # The smallest fraction over the limits that overshot, clipped to [0.05, 0.9].
    assert h._birth_fraction(bare_shooting(), UNKNOWNS, {0: 0.9, 1: 1e6}, scale) == pytest.approx(0.05)
    assert h._birth_fraction(bare_shooting(), UNKNOWNS, {}, scale) is None


def test_split_fraction_is_the_secant_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R25: the step to a split is the secant root of the density at the time of
    its minimum (V2), aimed a tenth of the way past it."""
    from types import SimpleNamespace


    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", SimpleNamespace(CONSTRAINT_NAMES=["g0", "g1"]), raising=False)
    h._detail = lambda *a: None
    t = np.linspace(0.0, 1.0, 11)
    start = [(1, t, np.full(11, 2.0), 0.0, 5.0)]
    # The density at t = 0.5 goes from 2 to -1 over the step; mu rises by 0.1 there.
    dip = np.full(11, 2.0)
    dip[5] = -1.0
    end = [(1, t, dip, 0.1, 5.0)]
    before, after = bare_shooting(), bare_shooting()
    monkeypatch.setattr(h, "_densities", lambda shoot, v: start if shoot is before else end)
    # eta(0.5) = 2 + theta * (-1 - 2) = 0.1 * (-1): theta = 2.1 / 3.
    assert h._split_fraction(before, UNKNOWNS, after, UNKNOWNS) == pytest.approx(0.7)
    # A rise below the threshold, or a step that starts past the zero, is left to R5.
    end[0] = (1, t, dip, 1e-4, 5.0)
    assert h._split_fraction(before, UNKNOWNS, after, UNKNOWNS) is None
    end[0] = (1, t, dip, 0.1, 5.0)
    start[0] = (1, t, np.full(11, -0.5), 0.0, 5.0)
    assert h._split_fraction(before, UNKNOWNS, after, UNKNOWNS) is None
    # A rise from a jump of mu (no negative density) is not a split.
    start[0] = (1, t, np.full(11, 2.0), 0.0, 5.0)
    end[0] = (1, t, np.full(11, 2.0), 0.1, 5.0)
    assert h._split_fraction(before, UNKNOWNS, after, UNKNOWNS) is None


def test_the_order_monitor_measures_how_far_junctions_crossed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R30: the largest step back between consecutive junctions, relative to T;
    zero when they are in order."""

    _h, shoot = stub_structure(monkeypatch, [("boundary", 0), ("boundary", 1)], [], [1, 1], duration=2.0)
    monkeypatch.setattr(shoot, "arcs", [("boundary", 0, None), ("boundary", 1, None)], raising=False)
    monkeypatch.setattr(shoot, "event_times", lambda v: np.array([0.2, 0.5, 0.9, 1.1]))
    assert Homotopy._order_crossing(shoot, UNKNOWNS) == 0.0
    monkeypatch.setattr(shoot, "event_times", lambda v: np.array([0.2, 0.9, 0.86, 1.1]))
    assert Homotopy._order_crossing(shoot, UNKNOWNS) == pytest.approx(0.04 / 2.0)


def test_the_exact_check_sees_violations_below_the_route_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R32: the route counts a violation from 1e-6 of the limit's scale; the
    exact check from 1e-7. ``floor`` lowers the route's threshold to the exact one."""

    h, shoot = stub_structure(monkeypatch, [], [], [1, 1])
    h.nc = 2
    t = np.linspace(0.0, 1.0, 11)
    g = np.full((11, 2), -1.0)
    g[5, 1] = 3e-7                       # above the exact check, below the route's
    monkeypatch.setattr(h, "_free_samples", lambda shoot, v: [(t, g, set())])
    scale = np.ones(2)
    assert h._free_violations(shoot, UNKNOWNS, scale) == []
    (c, a, b, peak), = h._free_violations(shoot, UNKNOWNS, scale, floor=1e-7)
    assert (c, a, b) == (1, t[4], t[6]) and peak == pytest.approx(3e-7)


def test_junctions_crossed_by_rounding_are_coincident_under_r38(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R38: symmetry makes junctions of different limits coincide exactly, and Newton
    leaves them crossed by rounding. Below ``coincide_tol`` of T they count as in order,
    for acceptance and for retiring arcs alike; a real crossing still does not."""

    arcs = [("touch", 0), ("touch", 1)]
    values = [(0.5, 0.2), (0.5 - 1e-10, 0.1)]       # the second touch "before" the first
    h, shoot = stub_structure(monkeypatch, arcs, values, [2, 2], duration=1.0)
    shoot.event_times = lambda v: [values[0][0], values[1][0]]
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, 1.0))
    assert not MultiArcShooting.in_order(shoot, UNKNOWNS)
    assert MultiArcShooting.in_order(shoot, UNKNOWNS, tol=1e-8)
    h.coincident_junctions, h.coincide_tol = False, 1e-8
    assert h._coincide() == 0.0
    h.coincident_junctions = True
    assert h._coincide() == 1e-8
    values[1] = (0.5 - 1e-6, 0.1)                    # a real crossing
    assert not MultiArcShooting.in_order(shoot, UNKNOWNS, tol=h._coincide())


def test_junctions_crossed_below_the_integration_tolerance_coincide_without_r38(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without R38, junctions crossed by less than the integration's rtol of T still
    coincide: the backward segment between them moves the motion by less than the
    integration's own error. A crossing above it is out of order."""
    arcs = [("boundary", 0), ("boundary", 1)]
    values = [(0.5, 0.8, None), (0.5 - 7.7e-17, 0.8, None)]
    h, shoot = stub_structure(monkeypatch, arcs, values, [2, 2], duration=1.0)
    shoot.event_times = lambda v: [values[0][0], values[1][0]]
    h.options = Tolerances(rtol=1e-12, atol=1e-12)
    h.coincident_junctions, h.coincide_tol = False, 1e-8
    assert h._coincide() == 1e-12
    assert MultiArcShooting.in_order(shoot, UNKNOWNS, tol=h._coincide())
    values[1] = (0.5 - 1e-10, 0.8, None)
    assert not MultiArcShooting.in_order(shoot, UNKNOWNS, tol=h._coincide())
    h.coincident_junctions = True
    assert h._coincide() == 1e-8


def test_a_locked_pair_of_junctions_is_tied_under_r39(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R39: a limit that leaves where another enters, at one instant step after step,
    is one junction. The closest such pair (different limits, no touch) is tied, and the
    tie maps to the events wherever the two are adjacent."""
    import types

    from auto_optimal_control.route.diagnostics import Diagnostics

    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", types.SimpleNamespace(CONSTRAINT_NAMES=["tau1_min", "w4_min", "w5_min"]),
                        raising=False)
    h.diagnostics = Diagnostics()
    h._detail = lambda *a: None
    h._ties = set()
    shoot = MultiArcShooting.__new__(MultiArcShooting)
    shoot.t0 = 0.0
    shoot.arcs = [("boundary", 0, 1), ("boundary", 1, 2), ("touch", 2, 2)]
    shoot.events = [("in", 0), ("out", 0), ("in", 1), ("touch", 2), ("out", 1)]
    times = [0.65, 0.70366, 0.70366 + 2e-7, 0.70366 + 3e-7, 0.8]
    shoot.event_times = lambda v: list(times)
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, 1.0))
    assert h._tie_locked(shoot, UNKNOWNS)
    assert h._ties == {(("out", 0), ("in", 1))}          # not the touch, though closer
    assert h._tied_events(shoot) == {1}
    assert h.diagnostics.rules.get("R39") == 1
    assert not h._tie_locked(shoot, UNKNOWNS)                  # nothing else within 1e-5 T
    shoot.events = [("in", 0), ("in", 1), ("out", 0), ("out", 1)]
    assert h._tied_events(shoot) == set()                  # no longer adjacent


def test_order2_arc_death_is_located_by_the_secant_in_its_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lemmas E'' and Z, rule R50: an order-2 arc whose width is positive at the base and
    negative one step on dies at the secant's zero of the width (linear in s); order-1
    arcs and arcs that keep a positive width are left alone."""
    import types



    def shoot(
        monkeypatch: pytest.MonkeyPatch,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[tuple[float, float, NDArray[np.float64]]],
    ) -> "MultiArcShooting":
        sh = MultiArcShooting.__new__(MultiArcShooting)
        sh.t0, sh._open, sh._started = 0.0, set(), set()
        monkeypatch.setattr(sh, "unpack", lambda v: (None, None, None, 2.0))
        monkeypatch.setattr(sh, "_test_arcs", (arcs, values), raising=False)
        return sh

    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", types.SimpleNamespace(CONSTRAINT_ORDERS=[1, 2]), raising=False)
    monkeypatch.setattr(h, "_arcs_of", lambda sh, v: sh._test_arcs)
    arcs = [("boundary", 0), ("boundary", 1)]
    # The slopes of the w2_min arc of goal 3 at 70% (Lemma E''): 0.00032 at the base, and
    # 0.00032 - 21 * 4.6e-5 one step on.
    s0 = shoot(monkeypatch, arcs, [(0.20, 0.30, np.array([0.1])), (0.58834, 0.58866, np.array([0.3, 0.0]))])
    s1 = shoot(monkeypatch, arcs, [(0.20, 0.29, np.array([0.1])), (0.58930, 0.58866, np.array([0.3, 0.0]))])
    death = h._order2_death(s0, UNKNOWNS, s1, UNKNOWNS)
    assert death is not None
    i, th = death
    assert i == 1
    np.testing.assert_allclose(th, 0.00032 / (0.00032 + 0.00064))
    # An order-1 arc's death is R17's (w^2 linear), not this rule's.
    monkeypatch.setattr(h.kr, "CONSTRAINT_ORDERS", [2, 1], raising=False)
    assert h._order2_death(s0, UNKNOWNS, s1, UNKNOWNS) is None
    # Still positive: no death.
    monkeypatch.setattr(h.kr, "CONSTRAINT_ORDERS", [1, 2], raising=False)
    s2 = shoot(monkeypatch, arcs, [(0.20, 0.29, np.array([0.1])), (0.58840, 0.58866, np.array([0.3, 0.0]))])
    assert h._order2_death(s0, UNKNOWNS, s2, UNKNOWNS) is None


def test_a_density_that_jumps_at_the_base_is_not_located_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lemma V2' and rule R54: R25's located step makes a continuous density's end value
    about a tenth of the last; one that does not shrink by half jumps at the base (P),
    and R25 stops locating there."""
    import types


    h = Homotopy.__new__(Homotopy)
    h.diagnostics = Diagnostics()
    monkeypatch.setattr(h, "kr", types.SimpleNamespace(CONSTRAINT_NAMES=["tau5_max"]), raising=False)
    h.density_jumps = True
    monkeypatch.setattr(h, "_detail", lambda msg: None)
    t = np.linspace(0.70, 0.80, 11)
    shoot = bare_shooting()
    shoot.t0 = 0.0
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, 1.6))
    ends = {"eta1": -0.95}
    old, new = np.zeros(1), np.ones(1)

    def densities(
        sh: MultiArcShooting, v: NDArray[np.float64],
    ) -> list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]]:
        if v is old:
            return [(0, t, np.full_like(t, 3.8), 0.0, 1.0)]
        eta = np.full_like(t, 3.8)
        eta[5] = ends["eta1"]
        return [(0, t, eta, 0.5, 1.0)]

    monkeypatch.setattr(h, "_densities", densities)
    first = h._split_fraction(shoot, old, shoot, new)
    assert first is not None and 0.05 <= first <= 0.9
    # The shorter step ends with the same negative density: a jump at the base.
    assert h._split_fraction(shoot, old, shoot, new) is None
    assert h.diagnostics.rules.get("R54") == 1
    # A density that shrinks as a continuous one does is located again.
    h._split_fraction(shoot, old, shoot, new)
    ends["eta1"] = -0.095
    assert h._split_fraction(shoot, old, shoot, new) is not None


def test_r101_ties_a_junction_that_each_order_puts_the_other_way(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R101's evidence: a junction (w5_min's entry) that a structure lists before a
    tied pair (w4_max's and tau5_max's entries) and whose solution puts it after them,
    and that the structure listing it after them puts before them, is one instant with
    the pair: the three are tied as a group, both ways."""
    import types


    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", types.SimpleNamespace(CONSTRAINT_NAMES=["w5_min", "w4_max", "tau5_max"]),
                        raising=False)
    h.diagnostics = Diagnostics()
    h._detail = lambda *a: None
    w5, w4, t5 = ("in", 0), ("in", 1), ("in", 2)
    h._ties = {(w4, t5), (t5, w4)}

    def shooting(
        monkeypatch: pytest.MonkeyPatch, order: Sequence[tuple[str, int]], times: Sequence[float],
    ) -> "MultiArcShooting":
        sh = MultiArcShooting.__new__(MultiArcShooting)
        sh.arcs = [("boundary", 0, 1), ("boundary", 1, 1), ("boundary", 2, 1)]
        sh.events = [(ev, c) for ev, c in order]
        sh.t0 = 0.0
        sh.event_times = lambda v: list(times)
        monkeypatch.setattr(sh, "unpack", lambda v: (None, None, None, 1.0))
        return sh

    h._crossing_evidence(shooting(monkeypatch, [w5, w4, t5], [0.638, 0.539, 0.539]), UNKNOWNS)
    assert (w5, w4) not in h._ties              # one order's evidence alone ties nothing
    h._crossing_evidence(shooting(monkeypatch, [w4, t5, w5], [0.539, 0.539, 0.538]), UNKNOWNS)
    assert {(a, b) for a in (w5, w4, t5) for b in (w5, w4, t5) if a != b} <= h._ties
    assert h.diagnostics.rules.get("R101") == 1
