"""The problem zoo (``benchmarks/zoo.py``): each problem, plugged in as stated, must reach
the catalogue's objective.

Slow (each problem compiles its kernels); run with ``--runslow``. The problems that do not
solve yet are marked xfail and not run, with what stops them.

TODO (tabled 2026-12-02): come back to the xfail problems below at a later date. What
they need is written up in ``docs/zoo.md``:

- the control law has no closed form ``derive`` can prove (an angle as the control, a
  curvature in ``u`` whose sign depends on the costates, or ``dH/du = 0`` with no closed
  form): a law solved at run time, or symbolic rewrites for its common patterns;
- no costate draw solves the smoothed problem (exponentially growing costates on jackson,
  draws saturating the smoothed controls elsewhere): multiple shooting in the first stage,
  or draws that keep the controls unsaturated;
- an order-3 limit touched infinitely often (robbins), and moonlander's structure;
- a statement the problem class cannot write (bounds on the initial state).
"""

import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from auto_optimal_control.homotopy import HomotopySuccess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from zoo import ZOO, costate_sampler

if TYPE_CHECKING:
    from pytest import ParameterSet

#: Relative agreement with the catalogue's objective, a discretization on 200 to 600
#: steps (the first run's largest difference was 1.3e-4, on mountain_car).
TOLERANCE = 2e-4

_CONTROL_LAW = "no closed-form control law (tabled 2026-12-02; see docs/zoo.md)"
_FIRST_SOLVE = "no costate draw solves the smoothed problem (tabled 2026-12-02; see docs/zoo.md)"
TABLED = {
    "balanced_field": _CONTROL_LAW + ": H is neither linear nor quadratic in the angle of attack",
    "brachistochrone": _CONTROL_LAW + ": the heading enters through sin and cos",
    "steering": _CONTROL_LAW + ": the heading enters through sin and cos",
    "space_shuttle": _CONTROL_LAW + ": the angles enter nonlinearly, d2H/dalpha2 has a "
                                    "costate's sign",
    "chain": _CONTROL_LAW + ": dH/du = 0 has a spurious root from squaring",
    "dielectrophoretic_particle": _CONTROL_LAW + ": d2H/du2 = -3/2 lam_x has its sign",
    "glider": _CONTROL_LAW + ": d2H/dc_L2 has a costate's sign",
    "jackson": _FIRST_SOLVE + ": the costates grow about 1e18 over the horizon",
    "ducted_fan": _FIRST_SOLVE,
    "cart_pendulum": _FIRST_SOLVE,
    "insurance": _FIRST_SOLVE,
    "moonlander": "no exact structure accepted (tabled 2026-12-02; see docs/zoo.md)",
    "robbins": "an order-3 limit touched infinitely often: no exact structure accepted "
               "(tabled 2026-12-02; see docs/zoo.md)",
    "bioreactor": "not statable: bounds on the initial state (tabled 2026-12-02; see "
                  "docs/zoo.md)",
}


def _params() -> "Iterator[str | ParameterSet | None]":
    for name in ZOO:
        if name in TABLED:
            yield pytest.param(name, marks=pytest.mark.xfail(reason=TABLED[name], run=False))
        else:
            yield name


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_params()))
def test_zoo_problem_reaches_the_catalogue_objective(name: str, kernel_cache: Path) -> None:
    """Each problem reaches the catalogue's objective."""
    from auto_optimal_control.homotopy import Homotopy
    case = ZOO[name]()
    problem = case.problem
    assert problem is not None, case.unsupported
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = Homotopy(problem, cache_dir=kernel_cache)
    h.settings.solve_seconds = h.settings.active_set_seconds = 300.0
    tf_guess = case.tf_guess
    final = None
    if problem.free_final_time:
        assert tf_guess is not None, "a free final time has the catalogue's guess"
        final = (tf_guess / 3, tf_guess * 3)
    r = h.solve([], costate_sampler("box", len(problem.states), 10.0), final, seed=0)
    assert isinstance(r, HomotopySuccess), r.message
    rel = abs(r.objective - case.reference) / abs(case.reference)
    assert rel < TOLERANCE, f"{name}: {r.objective!r} vs {case.reference!r}"
