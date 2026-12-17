"""The solver's diagnostics: failures by class, step outcomes, and snapshots that replay."""

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import ArrayLike

from auto_optimal_control import examples
from auto_optimal_control.build import Kernels
from auto_optimal_control.homotopy import Homotopy, HomotopySuccess
from auto_optimal_control.policy import SecondaryCost
from auto_optimal_control.route import exact_solves
from auto_optimal_control.route.diagnostics import Diagnostics, load_snapshot, replay
from tests.route_stubs import bare_shooting, solution

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch, TempPathFactory

    from auto_optimal_control.homotopy import HomotopyResult

CLASSES = {"negative_width", "riding_failed", "free_failed", "singular_failed",
           "bad_final_time", "violated", "other"}
# A segment integrated backward (rule R10b) tags its failure (MultiArcShooting._segment).
CLASSES |= {f"{c} backward" for c in ("riding_failed", "free_failed", "singular_failed")}


@pytest.fixture(scope="module")
def axis(kernel_cache: "Path", tmp_path_factory: "TempPathFactory") -> "tuple[Homotopy, HomotopyResult]":
    """A solved jerk-limited move that keeps its snapshots."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                     outline_above=0)
    h.snapshot_dir = str(tmp_path_factory.mktemp("snapshots"))
    h.snapshot_tag = "axis"
    r = h.solve([1.0, 1.0, 1.0, 8.0], ([-1.0] * 3, [1.0] * 3), (0.5, 20.0))
    return h, r


def test_a_solve_reports_what_it_ran_into(axis: "tuple[Homotopy, HomotopyResult]") -> None:
    """A solve counts the failures it met on its way."""
    _, r = axis
    assert isinstance(r, HomotopySuccess)
    d = r.diagnostics
    assert set(d.record()) == {"evaluations", "steps", "rejected", "rules", "oracles", "snapshots", "routes"}
    assert d.steps.get("converged", 0) > 0
    assert set(d.evaluations) <= CLASSES


def test_a_snapshot_rebuilds_its_step(axis: "tuple[Homotopy, HomotopyResult]") -> None:
    """A failed step can be rebuilt from its snapshot."""
    h, r = axis
    paths = r.diagnostics.snapshots
    assert paths
    for path in paths:
        snap = load_snapshot(path)
        assert snap["failure"] and snap["tag"] == "axis"
        _sh, sol, failures = replay(h, snap)
        assert set(failures) <= CLASSES
        if snap["failure"] == "settle failed":
            # The step's solve converged; it was the structure that had to change.
            assert sol.success


def test_snapshots_are_capped_per_class(tmp_path: "Path") -> None:
    """Only so many snapshots of each class are kept."""
    from auto_optimal_control.route.diagnostics import SnapshotPayload, SnapshotSide

    d = Diagnostics()
    side = SnapshotSide(arcs=[], values=[], base=np.zeros(1), le=0.0, off=np.zeros(1))
    paths = [d.snapshot(str(tmp_path), "t", "seed failed: riding_failed",
                        SnapshotPayload(params=np.zeros(1), path_tol=0.0, frac=float(i), f=0.0, ds=0.0,
                                        before=side, attempt=side), per_class=2)
             for i in range(4)]
    assert sum(p is not None for p in paths) == 2
    assert len(d.snapshots) == 2


def test_every_rule_can_be_switched(axis: "tuple[Homotopy, HomotopyResult]") -> None:
    """Each rule of the route has a setting that turns it on or off."""
    from auto_optimal_control.route.rules import RULES, enabled, set_rule
    h, _ = axis
    before = enabled(h)
    try:
        for r in RULES:
            if r.switch == "always":
                assert enabled(h)[r.name]
                continue
            set_rule(h, r.name, True)
            assert enabled(h)[r.name]
            set_rule(h, r.name, False)
            assert not enabled(h)[r.name]
    finally:
        for name, on in before.items():
            set_rule(h, name, on)
    assert enabled(h) == before


def test_the_censuses_share_one_rule_configuration(axis: "tuple[Homotopy, HomotopyResult]") -> None:
    """The arm census (``--census-rules``) and the orbit census turn on the same rules,
    ``rules.CENSUS_RULES``: one configuration of one solver."""
    import argparse
    import sys
    from pathlib import Path

    from auto_optimal_control.route.rules import CENSUS_RULES, RULES, enabled, set_rule

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import arm_census
    import orbit_census

    assert orbit_census.RULES == CENSUS_RULES
    assert set(CENSUS_RULES) <= {r.name for r in RULES}
    h, _ = axis
    before = enabled(h)
    kept = {k: getattr(h, k) for k in ("active_set_seconds", "solve_seconds", "snapshot_dir",
                                       "parallel_routes")}
    try:
        arm_census._configure(h, argparse.Namespace(
            seconds=kept["active_set_seconds"], cap=kept["solve_seconds"], solves=None,
            snapshots=kept["snapshot_dir"], parallel_routes=kept["parallel_routes"], set=None,
            rule=None, census_rules=True))
        on = enabled(h)
        assert all(on[name] for name in CENSUS_RULES)
    finally:
        for name, state in before.items():
            set_rule(h, name, state)
        for k, value in kept.items():
            setattr(h, k, value)
    assert enabled(h) == before


def test_rejected_exact_solution_is_kept_for_r21() -> None:
    """Rule R21 needs the last exact solution rejected and why; an accepted one or an
    unconverged one leaves nothing behind."""

    h = Homotopy.__new__(Homotopy)
    h.diagnostics = Diagnostics()
    h._last_rejected = None
    sol, shoot = solution(True, 1e-12), bare_shooting()
    h._verdict = lambda shoot, sol: "mu rises (Lemma H)"
    assert not h._accept(shoot, sol, 1e-10)
    assert h._last_rejected == (shoot, sol, "mu rises (Lemma H)")
    h._last_rejected = None
    h._verdict = lambda shoot, sol: "not converged"
    assert not h._accept(shoot, solution(False, 1.0), 1e-10)
    assert h._last_rejected is None
    h._verdict = lambda shoot, sol: None
    assert h._accept(shoot, sol, 1e-10)
    assert h._last_rejected is None


def test_the_solve_budget_covers_the_reversal(monkeypatch: pytest.MonkeyPatch) -> None:
    """``Homotopy.solve_seconds`` bounds a whole solve: the route gets at most the
    budget, the reversed problem (R4) only what is left of it, and none once it is
    spent; the route's own budget is restored afterwards."""
    import time
    import types

    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "stated", types.SimpleNamespace(params=[None]), raising=False)
    h._stages, h.reversal, h.policy_text = None, True, ""
    h.active_set_seconds, h.solve_seconds, h._solve_end = 300.0, 0.2, None
    seen = []

    def slow() -> types.SimpleNamespace:
        seen.append(h.active_set_seconds)
        time.sleep(0.25)
        return types.SimpleNamespace(exact=False)

    monkeypatch.setattr(h, "_solve", lambda *a, **k: slow())
    h._through_reversal = lambda *a, **k: seen.append(("reversal", h.active_set_seconds))
    h.solve([1.0], ((0.0,), (1.0,)))
    assert seen == [0.2]
    assert h.active_set_seconds == 300.0 and h._solve_end is None

    seen.clear()
    h.solve_seconds = 5.0

    def quick() -> types.SimpleNamespace:
        seen.append(h.active_set_seconds)
        return types.SimpleNamespace(exact=False)

    monkeypatch.setattr(h, "_solve", lambda *a, **k: quick())
    h.solve([1.0], ((0.0,), (1.0,)))
    assert seen[0] == 5.0 and seen[1][0] == "reversal" and 4.0 < seen[1][1] <= 5.0
    assert h.active_set_seconds == 300.0


def test_boundary_arcs_ridden_at_run_time_get_their_own_evaluation_caps(monkeypatch: "MonkeyPatch") -> None:
    """A riding that cannot hold its limits runs away until a cap stops it, so arcs solved
    at run time get ``riding_nfev`` (``riding_stm_nfev`` with the STM) instead of the
    attempt's cap; symbolic arcs keep the attempt's."""
    import types


    class Stub:
        def __init__(
            self, kernels: Kernels, params: ArrayLike, arcs: Sequence[tuple[str, int]], **options: int,
        ) -> None:
            self.boundary_max_nfev = self.boundary_stm_max_nfev = None

    monkeypatch.setattr(exact_solves, "MultiArcShooting", Stub)
    h = Homotopy.__new__(Homotopy)
    h.riding_nfev, h.riding_stm_nfev = 10000, 2000
    ridden, symbolic = Kernels.__new__(Kernels), Kernels.__new__(Kernels)
    monkeypatch.setattr(ridden, "system", types.SimpleNamespace(riding=types.SimpleNamespace()), raising=False)
    monkeypatch.setattr(symbolic, "system", types.SimpleNamespace(riding=None), raising=False)
    s = h._multi_arc(ridden, (), (), max_nfev=50000)
    assert (s.boundary_max_nfev, s.boundary_stm_max_nfev) == (10000, 2000)
    s = h._multi_arc(symbolic, (), (), max_nfev=50000)
    assert (s.boundary_max_nfev, s.boundary_stm_max_nfev) == (None, None)
