"""The types of a generated kernel module (``kernels/wrapper``), as
:class:`~auto_optimal_control.build.Kernels` exposes it.

The module is compiled per problem, so its functions are found at run time; these
are their signatures and results, for the type checker. Every function takes
``z = [x, lambda]`` and the parameter vector in the orders of ``system.z`` and
``system.params``.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, TypeAlias, overload

import numpy as np
from fast_numerical_integration.integrators import EventFunction, OdeSystem
from numpy.typing import ArrayLike, NDArray

#: A vector or matrix of the kernels.
Floats = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class ResidualJacobian:
    """``residual_jacobian``: the boundary residual's derivatives in each argument."""

    z0: Floats
    zf: Floats
    nu: Floats
    tf: Floats
    p: Floats


class PropagationFailureReason(IntEnum):
    """Why a propagation stopped early (the kernels' negative status codes)."""

    #: The step size fell below the spacing between floating-point numbers (FNI's).
    STEP_TOO_SMALL = -1
    #: More switches than ``max_switches``.
    TOO_MANY_SWITCHES = -2
    #: The state transition matrix could not jump at a switch (a tangential crossing).
    JUMP_FAILED = -3
    #: A path constraint the arc may not cross was violated (``STATUS_VIOLATED``).
    CONSTRAINT_VIOLATED = -4


@dataclass(frozen=True, eq=False)
class PropagationSuccess:
    """One arc's propagation (``propagate``, ``propagate_boundary``, ``propagate_singular``
    and the closed-form free arcs): the end ``t, z``; ``stm = dz/dz0``, the running
    ``cost`` and the parameter sensitivities ``dz_dp``, each when asked for (None
    otherwise); ``dz_dt1`` (the flow at the end) and the evaluations."""

    t: float
    z: Floats
    stm: Floats | None
    cost: float | None
    dz_dp: Floats | None
    dz_dt1: Floats
    nfev: int


@dataclass(frozen=True, eq=False)
class PropagationFailure:
    """A propagation that stopped early: why, and where (``t, z``)."""

    reason: PropagationFailureReason
    t: float
    z: Floats
    nfev: int


@dataclass(frozen=True, eq=False)
class SwitchLog:
    """The switches and constraint crossings on a free arc, in order, and its mode flags
    at both ends."""

    switch_times: Floats
    switch_index: NDArray[np.intp]
    constraint_times: Floats
    constraint_index: NDArray[np.intp]
    arc0: NDArray[np.intc]
    arc: NDArray[np.intc]


@dataclass(frozen=True, eq=False)
class FreePropagationSuccess:
    """``propagate``: a :class:`PropagationSuccess`'s fields, and a :class:`SwitchLog`'s
    (the switches on the way). The classes are separate; :data:`ArcPropagation` names
    any success."""

    t: float
    z: Floats
    stm: Floats | None
    cost: float | None
    dz_dp: Floats | None
    dz_dt1: Floats
    nfev: int
    switch_times: Floats
    switch_index: NDArray[np.intp]
    constraint_times: Floats
    constraint_index: NDArray[np.intp]
    arc0: NDArray[np.intc]
    arc: NDArray[np.intc]


@dataclass(frozen=True, eq=False)
class FreePropagationFailure:
    """``propagate`` stopped early: a :class:`PropagationFailure`'s fields, and a
    :class:`SwitchLog`'s (the switches before it stopped)."""

    reason: PropagationFailureReason
    t: float
    z: Floats
    nfev: int
    switch_times: Floats
    switch_index: NDArray[np.intp]
    constraint_times: Floats
    constraint_index: NDArray[np.intp]
    arc0: NDArray[np.intc]
    arc: NDArray[np.intc]


@dataclass(frozen=True)
class TangentWork:
    """The decoupled tangent integrator's work on a held arc."""

    pieces: int
    jacobians: int


@dataclass(frozen=True, eq=False)
class HeldPropagationSuccess:
    """``propagate_boundary`` on a held set: a :class:`PropagationSuccess`'s fields, the
    held set's restarts and, with the decoupled tangent integrator, its work."""

    t: float
    z: Floats
    stm: Floats | None
    cost: float | None
    dz_dp: Floats | None
    dz_dt1: Floats
    nfev: int
    held_resets: int
    tangent: TangentWork | None


#: Any one arc's propagation that reached its end. The unions, not subclassing, say which
#: results stand in for which.
ArcPropagation: TypeAlias = PropagationSuccess | FreePropagationSuccess | HeldPropagationSuccess
#: Any one arc's propagation that stopped early.
ArcFailure: TypeAlias = PropagationFailure | FreePropagationFailure
PropagationResult: TypeAlias = PropagationSuccess | PropagationFailure
FreePropagationResult: TypeAlias = FreePropagationSuccess | FreePropagationFailure
#: Any one arc's propagation, whatever its kind and outcome.
AnyPropagation: TypeAlias = ArcPropagation | ArcFailure


@dataclass(frozen=True, eq=False)
class BatchPropagation:
    """``propagate_batch``: :class:`FreePropagationSuccess` per row, events padded with
    NaN and -1 (``n_switches`` and ``n_crossings`` of them valid), and each row's
    ``status`` (0, or a :class:`PropagationFailureReason`). ``stm``, ``dz_dp`` and
    ``cost`` are None unless asked for."""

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

    @property
    def succeeded(self) -> NDArray[np.bool_]:
        """Which rows reached their end."""
        return self.status == 0


class DynamicsType(Protocol):
    def __call__(self, params: ArrayLike | None = None) -> OdeSystem:
        """The free dynamics at ``params``."""
        ...


class ArcDynamicsType(Protocol):
    def __call__(
        self, params: ArrayLike | None = None, arc: ArrayLike | None = None, stm: bool = False,
        param_sensitivity: bool = False,
    ) -> OdeSystem:
        """The dynamics on the arc with flags ``arc``."""
        ...


class HeldDynamicsType(Protocol):
    """``BoundaryDynamics(c, params)`` and ``SingularDynamics(k, params)``."""

    def __call__(self, c: int, params: ArrayLike | None = None) -> OdeSystem:
        """The dynamics of arc ``c`` at ``params``."""
        ...


class EventType(Protocol):
    """``Switching(k, ...)`` and ``Constraint(c, ...)``."""

    def __call__(
        self, c: int, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> EventFunction:
        """The event of function ``c``."""
        ...


class ArcEventType(Protocol):
    """``ConstraintRate(c, ...)`` and ``Kink(k, ...)``, on a given arc."""

    def __call__(
        self, c: int, params: ArrayLike | None = None, arc: ArrayLike | None = None, terminal: bool = False,
        direction: float = 0.0,
    ) -> EventFunction:
        """The event of function ``c`` on the arc with flags ``arc``."""
        ...


@overload
def expect_success(r: FreePropagationResult) -> FreePropagationSuccess: ...
@overload
def expect_success(r: PropagationResult) -> PropagationSuccess: ...
def expect_success(r: PropagationResult | FreePropagationResult) -> PropagationSuccess | FreePropagationSuccess:
    """A propagation that must have succeeded.

    Parameters
    ----------
    r : PropagationResult | FreePropagationResult
        The propagation.

    Returns
    -------
    PropagationSuccess | FreePropagationSuccess
        The propagation.

    Raises
    ------
    RuntimeError
        If it failed; the message gives the reason.
    """
    if isinstance(r, ArcFailure):
        raise RuntimeError(f"propagation failed at t = {r.t}: {r.reason.name}")
    return r
