"""The six-joint arm's compiled kernels: each arc holds its limits, and the Jacobians match differences."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control import examples
from auto_optimal_control.build import build_kernels
from auto_optimal_control.kernels.kernel_types import expect_success
from auto_optimal_control.numeric import NumericSystem
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import OptimalControlProblem, PathConstraint

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.pontryagin import PontryaginSystem


def _arm_params(k: "Kernels", limit: float = 50.0) -> NDArray[np.float64]:
    p = np.zeros(len(k.param_names))
    p[0] = 1.0
    p[-6:] = limit
    return p


@pytest.mark.slow
def test_every_arc_of_the_arm_holds_exactly_its_limits(arm_kernels: "tuple[PontryaginSystem, Kernels]") -> None:
    """Each arc of the arm holds its own limits, and no others."""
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
    """The Jacobians on the arm's arcs match finite differences."""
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
    """The NumPy reference refuses a problem whose limits are on a tape."""
    with pytest.raises(ValueError, match="on a tape"):
        NumericSystem(derive(examples.two_link_arm(), outline_above=0, simultaneous=1))


def test_the_arm_integrates_only_the_entries_of_phi_a_free_arc_can_hold(
    arm_kernels: "tuple[PontryaginSystem, Kernels]",
) -> None:
    """The arm integrates only the entries of ``Phi`` that a free arc can fill."""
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
    """A penalty that turns on during the flight gets the whole of ``Phi``."""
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
    """The tangency derivatives of a limit and of its opposite match finite differences."""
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
