"""The types of a generated kernel module (``wrapper_template.pyx``), as
:class:`~auto_optimal_control.build.Kernels` exposes it.

The module is compiled per problem, so its functions are found at run time; these
are their signatures and results, for the type checker. Every function takes
``z = [x, lambda]`` and the parameter vector in the orders of ``system.z`` and
``system.params``.
"""

from typing import NotRequired, Protocol, TypedDict

import numpy as np
from fast_numerical_integration.integrators import EventFunction, OdeSystem
from numpy.typing import ArrayLike, NDArray

#: A vector or matrix of the kernels.
Floats = NDArray[np.float64]


class ResidualJacobian(TypedDict):
    """``residual_jacobian``: the boundary residual's derivatives in each argument."""

    z0: Floats
    zf: Floats
    nu: Floats
    tf: Floats
    p: Floats


class Propagation(TypedDict):
    """One arc's propagation (``propagate``, ``propagate_boundary``, ``propagate_singular``
    and the closed-form free arcs): the end ``t, z``, ``stm = dz/dz0`` and the running
    ``cost`` when asked for, ``dz_dt1`` (the flow at the end), the evaluations and the
    status (0 on success), and the parameter sensitivities ``dz_dp`` when asked for."""

    t: float
    z: Floats
    stm: Floats | None
    cost: float | None
    dz_dt1: Floats
    nfev: int
    status: int
    dz_dp: Floats | None


class FreePropagation(Propagation):
    """``propagate``: :class:`Propagation` with the switches and constraint crossings on
    the way, and the free arc's mode flags at both ends."""

    switch_times: Floats
    switch_index: NDArray[np.intp]
    constraint_times: Floats
    constraint_index: NDArray[np.intp]
    arc0: NDArray[np.intc]
    arc: NDArray[np.intc]


class HeldPropagation(Propagation):
    """``propagate_boundary`` and ``propagate_singular``: :class:`Propagation` with the
    held set's restarts (None on a singular arc) and the tangent integrator's work."""

    held_resets: int | None
    tangent_pieces: NotRequired[int | None]
    tangent_jacs: NotRequired[int | None]



class BatchPropagation(TypedDict):
    """``propagate_batch``: :class:`FreePropagation` per row, events padded with NaN and
    -1 (``n_switches`` and ``n_crossings`` of them valid)."""

    t: Floats
    z: Floats
    stm: Floats | None
    dz_dp: Floats | None
    cost: Floats | None
    switch_times: Floats
    switch_index: NDArray[np.intp]
    n_switches: NDArray[np.intp]
    constraint_times: Floats
    constraint_index: NDArray[np.intp]
    n_crossings: NDArray[np.intp]
    arc0: NDArray[np.intc]
    arc: NDArray[np.intc]
    nfev: NDArray[np.intp]
    status: NDArray[np.intc]


class DynamicsType(Protocol):
    def __call__(self, params: ArrayLike | None = None) -> OdeSystem: ...


class ArcDynamicsType(Protocol):
    def __call__(
        self, params: ArrayLike | None = None, arc: ArrayLike | None = None, stm: bool = False,
        param_sensitivity: bool = False,
    ) -> OdeSystem: ...


class HeldDynamicsType(Protocol):
    """``BoundaryDynamics(c, params)`` and ``SingularDynamics(k, params)``."""

    def __call__(self, c: int, params: ArrayLike | None = None) -> OdeSystem: ...


class EventType(Protocol):
    """``Switching(k, ...)`` and ``Constraint(c, ...)``."""

    def __call__(
        self, c: int, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> EventFunction: ...


class ArcEventType(Protocol):
    """``ConstraintRate(c, ...)`` and ``Kink(k, ...)``, on a given arc."""

    def __call__(
        self, c: int, params: ArrayLike | None = None, arc: ArrayLike | None = None, terminal: bool = False,
        direction: float = 0.0,
    ) -> EventFunction: ...
