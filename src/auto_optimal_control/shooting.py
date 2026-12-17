"""Single shooting on the compiled kernels: residuals, exact Jacobians, and a solver.

This module is an optional layer over :class:`~auto_optimal_control.build.Kernels`.
The rest of the package does not depend on it. The forward map,
``Kernels.propagate``, stays the primitive: give it initial costates and it
returns the extremal. :class:`SingleShooting` wraps that map as a square
nonlinear system ``R(v) = 0``.

Any root finder or sampler can drive it. :meth:`SingleShooting.residual` and
:meth:`SingleShooting.residual_jacobian` need only NumPy, and
:meth:`SingleShooting.solve` adds SciPy's MINPACK. Install SciPy with the
``shooting`` extra: ``pip install auto-optimal-control[shooting]``.

The unknowns ``v`` are, in order:

- the free components of the initial state;
- the initial costates ``lam0``;
- the terminal multipliers ``nu``;
- ``t_f``, if the final time is free.

The fixed initial states are eliminated, so their residual rows are dropped
and the system stays square. The Jacobian is exact. It chains the generated
boundary-condition Jacobians with the STM that ``propagate`` integrates,
switching jumps included, and with ``dz/dt_f`` when the final time is free.

Path constraints enter in two ways. A penalty weight is a runtime parameter,
so :func:`parameter_continuation` can raise it from solve to solve. And
``terminate`` makes any propagation that violates a constraint fail with
:class:`ShootingError`, which :meth:`SingleShooting.solve` reports to the
root finder as a large residual.

:class:`MultiArcShooting` solves for exact constrained and singular extremals
instead: given the sequence of boundary arcs, touch points and singular arcs,
its unknowns add the junction times and the costate-jump multipliers, and its
Jacobian chains the STM across the arcs. :meth:`MultiArcShooting.from_penalty`
seeds it from a penalty solution, :meth:`MultiArcShooting.from_smoothed` from
a smoothed problem, given the structure.
:mod:`auto_optimal_control.homotopy` finds the structure itself.
"""

from auto_optimal_control.arcs.continuation import (
    ContinuationOptions,
    ShootingOptions,
    SolveOptions,
    continuation,
    parameter_continuation,
)
from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import (
    ArcDiagnostics,
    ArcEntry,
    ArcTrajectory,
    HybrBudget,
    Integrator,
    LmBudget,
    MultiArcOptions,
    RidingFailedError,
    RootBudget,
    Sampler,
    ShootingError,
    ShootingSolution,
    SolveScope,
    SwitchOptions,
    Tolerances,
)
from auto_optimal_control.arcs.single import SingleShooting

__all__ = [
    "ArcDiagnostics",
    "ArcEntry",
    "ArcTrajectory",
    "ContinuationOptions",
    "HybrBudget",
    "Integrator",
    "LmBudget",
    "MultiArcOptions",
    "MultiArcShooting",
    "RidingFailedError",
    "RootBudget",
    "Sampler",
    "ShootingError",
    "ShootingOptions",
    "ShootingSolution",
    "SingleShooting",
    "SolveOptions",
    "SolveScope",
    "SwitchOptions",
    "Tolerances",
    "continuation",
    "parameter_continuation",
]


