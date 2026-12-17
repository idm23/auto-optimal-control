"""Extremals without a boundary-value problem: integrate the canonical system from one end.

A solve fixes both ends of the motion and searches for the costates that join
them. Generation fixes only the start. From ``x0`` and any costates ``lam0``
(on ``H = 0`` when the final time is free) the state and costate equations
integrate to *some* end ``x(T)``, and the extremal found is exact for the
problem from ``x0`` to that end: when both ends are fixed states, the costates
are free at both ends, so nothing else has to hold there. Many extremals, from
any starts to wherever they lead, are the data of
:mod:`~auto_optimal_control.embedding`.

Path constraints are what make this more than one integration. A trajectory
from arbitrary costates either stays inside its limits (then it is a valid
extremal as it stands) or breaks one, and then it is not an extremal of the
constrained problem at all. :class:`ExtremalGenerator` turns each violation
into a boundary arc and moves the unknowns ``(lam0, t_in, t_out, pi)`` by the
smallest step (minimum-norm Newton) that makes every junction condition hold:
the same rows :class:`~auto_optimal_control.shooting.MultiArcShooting`
imposes, tangency (``dg/dt = 0``) at an order-1 entry where ``H`` is regular
and ``H`` continuity where a control may jump, and ``mu = 0`` at an exit. The
end conditions are not among them, so this projection is not a solve: the end
is whatever the extremal reaches. All the junctions are local conditions;
none couples to the far end.

Only order-1 limits are supported, and arcs must lie strictly inside the
motion (a sample whose limit is violated at either end is rejected).
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Unpack

import numpy as np
from numpy.typing import ArrayLike

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Tolerances
from auto_optimal_control.backward import anchored, anchors, certificates, growth, projection
from auto_optimal_control.backward.records import Arc, Checks, Extremal, GeneratorOptions, RejectedError
from auto_optimal_control.route.constants import OFF

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.kernels.library import Kernels

__all__ = [
    "Arc",
    "Checks",
    "Extremal",
    "ExtremalGenerator",
    "GeneratorOptions",
    "RejectedError",
    "from_homotopy",
]


def from_homotopy(
    cls: "type[ExtremalGenerator]", homotopy: "Homotopy", params: Sequence[float], **kwargs: Unpack[GeneratorOptions],
) -> "ExtremalGenerator":
    """The generator of the problem ``homotopy`` solves (its policy applied).

    Parameters
    ----------
    homotopy : Homotopy
        The solver whose problem is taken.
    params : Sequence[float]
        Parameter values.
    **kwargs : Unpack[GeneratorOptions]
        Options of :class:`ExtremalGenerator`.

    Returns
    -------
    ExtremalGenerator
        The generator.
    """
    family = homotopy.family
    return cls(family.exact_kernels, family.exact_params(np.asarray(params, dtype=float)), **kwargs)


class ExtremalGenerator:
    """Generate exact extremals of one problem by integrating from the start.

    Parameters
    ----------
    kernels, params
        The exact problem's kernels and runtime parameters, as a solve uses
        them (:meth:`from_homotopy` takes both from a
        :class:`~auto_optimal_control.homotopy.Homotopy`). Only the dynamics,
        cost and limits matter here: the problem's end conditions are not used.
    n_points : int
        Samples per motion when looking for violated limits; each local peak
        is then refined to its exact height.
    tol : float
        The junction conditions are met to this (absolute) level.
    """

    #: The random draws of the motion being generated.
    _rng: np.random.Generator

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike,
        *,
        rtol: float = 1e-12,
        atol: float = 1e-12,
        n_points: int = 1201,
        tol: float = 1e-10,
        max_rounds: int | None = None,
        max_newton: int = 60,
        truncate: bool = True,
        vary_start: str = "none",
        start_scale: float = 1e-2,
    ) -> None:
        self.kernels = k = kernels
        self.params = np.asarray(params, dtype=float)
        self.options = Tolerances(rtol=rtol, atol=atol)
        # Right-hand-side evaluations allowed per integration: past this a stiff or
        # stalled integration fails instead of running on (the shooting has its own).
        self.max_nfev = 200000
        self.n_points = n_points
        self.tol = tol
        self.max_rounds = max_rounds or 4 * max(k.N_CONSTRAINTS, 1) + 8
        self.max_newton = max_newton
        # When an arc cannot be made valid, end the motion just before it instead.
        self.truncate = truncate
        # Which parts of the start the projection may move: "none", "positions" (the
        # first third of the states, for a jerk-controlled chain: rest stays rest) or "all".
        n = k.N_STATES
        self._vary = {"none": np.zeros(0, dtype=int), "positions": np.arange(n // 3),
                      "all": np.arange(n)}[vary_start]
        self.start_scale = start_scale
        self.debug = False
        # The states an anchor may move to reach its limit (None: all). For a torque limit
        # under jerk control the accelerations reach it with the least disturbance.
        self.anchor_states = None
        # Seconds one draw may take before it is rejected (None: no limit).
        self.max_seconds = None
        self._deadline = np.inf
        bad = [k.CONSTRAINT_NAMES[c] for c in range(k.N_CONSTRAINTS)
               if k.CONSTRAINT_ORDERS[c] != 1 or not k.EXACT_ARCS[c]]
        self.unsupported = bad
        # Regular H (no bang-bang control): an order-1 entry is tangential even
        # with a control at its bound, since the clipped law is continuous.
        self.regular = not k.N_SWITCHING
        self.free_time = bool(k.FREE_FINAL_TIME)
        probe = MultiArcShooting(k, self.params)
        self.t0 = probe.t0
        self.fixed_tf = probe.fixed_tf
        # Offsets of the limits (g - off <= 0) among the parameters, when the kernels have
        # them (the regularized kernels a regular problem is solved on): an arc is then born
        # at the peak of its violation, with the limit raised to it, and grown as the offset
        # falls back to zero.
        names = list(k.param_names)
        self._offsets = {c: names.index(OFF + k.CONSTRAINT_NAMES[c])
                         for c in range(k.N_CONSTRAINTS) if OFF + k.CONSTRAINT_NAMES[c] in names}
        self.birth_steps = 200
        # A new arc's length, as a fraction of the motion, is drawn from this range.
        self.arc_fraction = (0.02, 0.3)
        # How far past the drawn duration a motion may be extended to reach a peak.
        self.extend = 3.0

    _out_of_time = growth.out_of_time
    from_homotopy = classmethod(from_homotopy)

    # -- the shooting of one structure -----------------------------------------

    _shooting = projection.shooting
    _pack = projection.pack
    _rows = projection.rows
    _arc_columns = staticmethod(projection.arc_columns)
    _settle_exits = projection.settle_exits
    _project = projection.project

    # -- violations ------------------------------------------------------------

    _state_at = certificates.state_at
    _violations = certificates.violations
    _negative_multiplier = certificates.negative_multiplier
    _refine_peak = certificates.refine_peak

    # -- generation ------------------------------------------------------------

    on_level_set = growth.on_level_set
    generate = growth.generate
    _grow = growth.grow

    # -- anchored at a junction ----------------------------------------------------

    _entry_rows = anchors.entry_rows
    _limit_gradient = anchors.limit_gradient
    _rate_gradient = anchors.rate_gradient
    _entry_jacobian = anchors.entry_jacobian
    _construct_anchor = anchors.construct_anchor
    _curvature = anchors.curvature
    anchor = anchors.anchor
    _start_at = anchors.start_at
    generate_anchored = anchored.generate_anchored
    _generate_anchored = anchored.anchored_on_level
    _birth = growth.birth
    _jump_for_length = growth.jump_for_length
    _truncated = growth.truncated
    _finish = growth.finish

    # -- checks ----------------------------------------------------------------

    shooting_of = certificates.shooting_of
    check = certificates.check
    conjugate_points = certificates.conjugate_points
