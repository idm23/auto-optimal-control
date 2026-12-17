from collections.abc import Sequence
from typing import NoReturn

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.homotopy import Homotopy
from auto_optimal_control.route.contexts import STEP_FAILED_SIZE, RouteState, StepContext
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.pipeline import Pipeline, default_pipelines, is_on
from auto_optimal_control.shooting import MultiArcShooting, ShootingSolution, SingleShooting


def _h(**switches: bool) -> Homotopy:
    """The little of a Homotopy that the step's rules read: every rule's switch off but
    those named, with nothing compiled."""
    from auto_optimal_control.route.rules import RULES
    h = Homotopy.__new__(Homotopy)
    for r in RULES:
        name = r.switch.partition("=")[0]
        if not name.startswith("MultiArcShooting.") and r.switch != "always":
            setattr(h, name, False)
    h.portfolio = []
    h.contraction_target = 0.25
    h.verbose = False
    h.diagnostics = Diagnostics()
    for k, v in switches.items():
        setattr(h, k, v)
    return h


def _ctx(h: Homotopy, located: float | None = None) -> StepContext:
    """A step's context with no route behind it: the rules tested here read only the
    step's numbers, and the route's own fields are never reached."""
    v0 = np.array([1.0, 2.0])
    arcs = (("boundary", 0),)
    sh0 = SingleShooting.__new__(SingleShooting)
    leg = (0.0, np.zeros(1), 1.0, np.zeros(1))

    def solve_structure(
        arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
        base: NDArray[np.float64], le: float, off: NDArray[np.float64], /,
    ) -> NoReturn:
        raise AssertionError("the route is not part of these tests")

    def settle(
        sh: MultiArcShooting | SingleShooting, r: ShootingSolution, le: float, off: NDArray[np.float64], /,
        changed: bool = False,
    ) -> NoReturn:
        raise AssertionError("the route is not part of these tests")

    return StepContext(h, frac=0.5, f=0.6, ds=0.1, ds_min=1e-6, v0=v0, arcs=arcs,
                       prev=(0.4, np.array([0.9, 1.8]), arcs), prev2=(0.3, np.array([0.8, 1.6]), arcs),
                       moves_weight=True, located=located, sh0=sh0, leg=leg, path_tol=1e-6,
                       state=RouteState(sh0, v0, 0.0, np.zeros(1)), solve_structure=solve_structure,
                       settle=settle, ended=set())


def test_the_predictor_composes_its_rules_best_first() -> None:
    """The predictor's candidates come from its rules, best first."""
    off, on = _h(), _h(quadratic_predictor=True)
    p = default_pipelines().predict
    secant_and_last = [g for got in p.collect(_ctx(off)) for g in got]
    assert len(secant_and_last) == 2 and np.allclose(secant_and_last[0], [1.1, 2.2])
    quad = [g for got in p.collect(_ctx(on)) for g in got]
    assert len(quad) == 3 and np.allclose(quad[0], [1.1, 2.2])   # exact on a line
    quadratic = next(r for r in p.rules if r.name == "R48")
    assert not is_on(quadratic, off) and is_on(quadratic, on)


def test_a_failed_step_takes_the_first_rule_that_answers() -> None:
    """A failed step takes the answer of the first rule that has one."""
    h = _h(locate_births=True)
    p = default_pipelines().step_failed_size
    assert p.first(_ctx(h)) == 0.05                       # halving
    located = p.first(_ctx(h, located=0.3))
    assert located is not None and np.isclose(located, 0.03)  # R16: the birth's fraction
    assert h.diagnostics.summary().rules.get("R16") == 1


def test_a_rule_of_ones_own_slots_into_a_hook() -> None:
    """A rule written outside the package can be added to a hook."""
    class Third:
        name, hook, fires = None, STEP_FAILED_SIZE, False

        def act(self, ctx: StepContext) -> float:
            return ctx.ds / 3

    p = Pipeline(STEP_FAILED_SIZE, [Third(), *default_pipelines().step_failed_size.rules])
    first = p.first(_ctx(_h()))
    assert first is not None and np.isclose(first, 0.1 / 3)
