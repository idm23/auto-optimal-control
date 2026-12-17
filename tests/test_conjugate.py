"""Conjugate times from the STM (auto_optimal_control.conjugate)."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from auto_optimal_control import examples
from auto_optimal_control.build import build_kernels
from auto_optimal_control.conjugate import ConjugateNotApplicable, ConjugateTimes, conjugate_times
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import OptimalControlProblem
from auto_optimal_control.shooting import SingleShooting

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import FixtureRequest

    from auto_optimal_control.build import Kernels


def _jacobi_oscillator(free_end: bool) -> OptimalControlProblem:
    """min int (u^2 - x^2), x' = u: the Jacobi equation is x'' = -x, so the conjugate
    times are the multiples of pi, whatever the ends."""
    t, x, u, thrust = sp.symbols("t x u T", real=True)
    return OptimalControlProblem(
        name="jacobi_oscillator" + ("_free" if free_end else ""), time=t, states=[x],
        controls=[u], dynamics=[u], params=[thrust], running_cost=u ** 2 - x ** 2,
        initial_state=[1], final_state=None if free_end else {x: 0}, final_time=thrust)


@pytest.fixture(scope="module", params=[False, True], ids=["fixed_end", "free_end"])
def oscillator(request: "FixtureRequest", kernel_cache: "Path") -> "tuple[bool, Kernels]":
    """Kernels of the Jacobi oscillator, and which of its two forms they are of."""
    return request.param, build_kernels(derive(_jacobi_oscillator(request.param)),
                                        cache_dir=kernel_cache)


@pytest.mark.parametrize("times, expected", [(2.0, 0), (3.0, 0), (4.0, 1), (6.5, 2)])
def test_conjugate_times_are_the_multiples_of_pi(
    oscillator: "tuple[bool, Kernels]", times: float, expected: int,
) -> None:
    """The oscillator's conjugate times are the multiples of pi."""
    free_end, k = oscillator
    sh = SingleShooting(k, [times])
    sol = sh.solve(sh.pack([0.0], [0.0] * k.N_MULTIPLIERS))
    assert sol.success
    rep = conjugate_times(sh, sol.v, n=200)
    assert isinstance(rep, ConjugateTimes)
    assert len(rep.inside) == expected
    np.testing.assert_allclose(rep.inside, np.pi * np.arange(1, expected + 1), atol=1e-9)
    # With the final state fixed, a conjugate time inside refutes a minimum; with it
    # free, the fixed-endpoint test is only necessary, and refutes nothing by itself.
    assert rep.local_minimum_refuted == (expected > 0 and not free_end)


def test_conjugate_times_say_what_they_do_not_cover(kernel_cache: "Path") -> None:
    """A problem the conjugate-time test does not cover is refused with a reason."""
    k = build_kernels(derive(examples.double_integrator_min_time()), cache_dir=kernel_cache)
    sh = SingleShooting(k, [1.0, 1.0, 0.0])          # u_max, x(0), v(0)
    rep = conjugate_times(sh, np.ones(sh.n_unknowns))
    assert isinstance(rep, ConjugateNotApplicable) and rep.reason
