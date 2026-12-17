"""The solver's diagnostics: failures by class, step outcomes, and snapshots that replay."""

import time
import types
import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import ArrayLike

from auto_optimal_control import examples
from auto_optimal_control.build import Kernels
from auto_optimal_control.homotopy import Homotopy, HomotopyFailure, HomotopySuccess
from auto_optimal_control.policy import SecondaryCost
from auto_optimal_control.route import exact_solves, extremals, path_problem, reversal
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.snapshots import load_snapshot, replay
from auto_optimal_control.route.solve import Solve
from tests.route_stubs import bare_shooting, solution, stub_solver

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch, TempPathFactory

    from auto_optimal_control.homotopy import HomotopyResult

CLASSES = {"negative_width", "riding_failed", "free_failed", "singular_failed",
           "bad_final_time", "violated", "other"}
# A segment integrated backward (rule R10b) tags its failure (``arcs.segments.propagate_segment``).
CLASSES |= {f"{c} backward" for c in ("riding_failed", "free_failed", "singular_failed")}


@pytest.fixture(scope="module")
def axis(kernel_cache: "Path", tmp_path_factory: "TempPathFactory") -> "tuple[Homotopy, HomotopyResult]":
    """A solved jerk-limited move that keeps its snapshots."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = Homotopy(examples.jerk_limited_move(), cache_dir=kernel_cache, policy=SecondaryCost(),
                     outline_above=0)
    h.settings.snapshot_dir = str(tmp_path_factory.mktemp("snapshots"))
    h.settings.snapshot_tag = "axis"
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
        _sh, sol, failures = replay(h.at(snap["params"]), snap)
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
    before = enabled(h.settings)
    try:
        for r in RULES:
            if r.switch == "always":
                assert enabled(h.settings)[r.name]
                continue
            set_rule(h.settings, r.name, True)
            assert enabled(h.settings)[r.name]
            set_rule(h.settings, r.name, False)
            assert not enabled(h.settings)[r.name]
    finally:
        for name, on in before.items():
            set_rule(h.settings, name, on)
    assert enabled(h.settings) == before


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
    before = enabled(h.settings)
    kept = {k: getattr(h.settings, k) for k in ("active_set_seconds", "solve_seconds", "snapshot_dir",
                                       "parallel_routes")}
    try:
        arm_census._configure(h, argparse.Namespace(
            seconds=kept["active_set_seconds"], cap=kept["solve_seconds"], solves=None,
            snapshots=kept["snapshot_dir"], parallel_routes=kept["parallel_routes"], set=None,
            rule=None, census_rules=True))
        on = enabled(h.settings)
        assert all(on[name] for name in CENSUS_RULES)
    finally:
        for name, state in before.items():
            set_rule(h.settings, name, state)
        for k, value in kept.items():
            setattr(h.settings, k, value)
    assert enabled(h.settings) == before


def test_rejected_exact_solution_is_kept_for_r21(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule R21 needs the last exact solution rejected and why; an accepted one or an
    unconverged one leaves nothing behind."""

    h = stub_solver()
    sol, shoot = solution(True, 1e-12), bare_shooting()
    monkeypatch.setattr(exact_solves, "verdict", lambda solver, shoot, sol: "mu rises (Lemma H)")
    assert not exact_solves.accept(h, shoot, sol, 1e-10)
    assert h.memory.last_rejected == (shoot, sol, "mu rises (Lemma H)")
    h.memory.last_rejected = None
    monkeypatch.setattr(exact_solves, "verdict", lambda solver, shoot, sol: "not converged")
    assert not exact_solves.accept(h, shoot, solution(False, 1.0), 1e-10)
    assert h.memory.last_rejected is None
    monkeypatch.setattr(exact_solves, "verdict", lambda solver, shoot, sol: None)
    assert exact_solves.accept(h, shoot, sol, 1e-10)
    assert h.memory.last_rejected is None


def test_the_solve_budget_covers_the_reversal(
    axis: "tuple[Homotopy, HomotopyResult]", monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``Settings.solve_seconds`` bounds a whole solve: the route gets at most the
    budget, the reversed problem (R4) only what is left of it, and none once it is
    spent; the solver's own settings are never touched."""
    h, _ = axis
    seen: list[tuple[str, float]] = []

    def failing(seconds: float) -> None:
        def route(run: Solve, *a: object, **k: object) -> HomotopyFailure:
            seen.append(("route", run.settings.active_set_seconds))
            time.sleep(seconds)
            return HomotopyFailure(last=None, steps=[], tries=0, message="not found")
        monkeypatch.setattr(extremals, "find_extremal", route)

    monkeypatch.setattr(reversal, "through_reversal",
                        lambda run, *a, **k: seen.append(("reversal", run.settings.active_set_seconds)))
    params, box = np.zeros(len(h.stated.params)), ((0.0,), (1.0,))
    monkeypatch.setattr(h, "settings", replace(h.settings, reversal=True, active_set_seconds=300.0, solve_seconds=0.2))
    failing(0.25)
    h.solve(params, box)
    assert seen == [("route", 0.2)]
    assert h.settings.active_set_seconds == 300.0

    seen.clear()
    h.settings.solve_seconds = 5.0
    failing(0.0)
    h.solve(params, box)
    assert [what for what, _ in seen] == ["route", "reversal"]
    assert seen[0][1] == 5.0 and 4.0 < seen[1][1] <= 5.0
    assert h.settings.active_set_seconds == 300.0


def test_boundary_arcs_ridden_at_run_time_get_their_own_evaluation_caps(monkeypatch: "MonkeyPatch") -> None:
    """A riding that cannot hold its limits runs away until a cap stops it, so arcs solved
    at run time get ``riding_nfev`` (``riding_stm_nfev`` with the STM) instead of the
    attempt's cap; symbolic arcs keep the attempt's."""

    class Stub:
        def __init__(
            self, kernels: Kernels, params: ArrayLike, arcs: Sequence[tuple[str, int]], **options: float | None,
        ) -> None:
            self.boundary_max_nfev = self.boundary_stm_max_nfev = None
            made.append(self)

    made: list[Stub] = []
    monkeypatch.setattr(path_problem, "MultiArcShooting", Stub)
    h = stub_solver(riding_nfev=10000, riding_stm_nfev=2000)
    arcs = [("enter", 0), ("exit", 0)]
    ridden, symbolic = Kernels.__new__(Kernels), Kernels.__new__(Kernels)
    monkeypatch.setattr(ridden, "system", types.SimpleNamespace(riding=types.SimpleNamespace()), raising=False)
    monkeypatch.setattr(symbolic, "system", types.SimpleNamespace(riding=None), raising=False)
    path_problem.shooting(h, ridden, (), arcs, h.options)
    path_problem.shooting(h, symbolic, (), arcs, h.options)
    assert [(s.boundary_max_nfev, s.boundary_stm_max_nfev) for s in made] == [(10000, 2000), (None, None)]
