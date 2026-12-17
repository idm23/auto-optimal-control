"""Tolerances, budgets and parameter names of the solver's routes."""

import numpy as np

from auto_optimal_control.arcs.records import ShootingError

# The path of the continuation is followed to 1e-6: a rough Jacobian steers Newton as well.
PATH_JACOBIAN_RTOL = 1e-7
SEED_ACCEPT = 100.0                # a seed is a guess: how far above tol a stalled Newton may stop
#: Where the smoothing starts for a bang-bang control with a cost of its own, ``a u``:
#: this fraction of ``|a| half`` (:meth:`.ProblemFamily.first_eps`), so that at zero
#: costates the control is past its bound (below 1 is enough). On nine minimum-fuel
#: raises of the orbit census, 0.06 solved all nine and 0.5 seven (Observation O14).
FIRST_EPS_FRACTION = 0.06
#: A reading is ready for exact candidates when the stretches of a bang-bang control
#: strictly between its bounds, other than those read as singular, take at most this
#: share of the horizon; READY_EARLY with rule R91 (Lemma FX: what such a candidate
#: converges to is an extremal however early it is tried).
READY_RAMPS = 0.05
READY_EARLY = 0.3
#: The tolerance of a continuation's intermediate steps from a neighbour
#: (:func:`neighbours.from_neighbour`); its last step is solved to the solve's own.
NEIGHBOUR_PATH_TOL = 1e-8
#: An exact answer with bang-bang controls is rejected when its residual, evaluated
#: again without the STM, exceeds this (or a hundred times the solve's own).
REPLAY_TOLERANCE = 1e-6
#: The barrier route (rule R104, Lemma IP): each limit's interior penalty is
#: ``delta (off - g)^(-BARRIER_POWER)`` (:data:`~auto_optimal_control.pontryagin.BARRIER_POWER`).
#: Where the route starts: each limit's offset this share of its scale above the
#: unconstrained solution's peak, and its barrier weight this share of the cost there.
BARRIER_CLEARANCE = 0.1
BARRIER_START = 1e-2
#: Shooting nodes of the barrier route's multiple shooting (segments of the horizon).
BARRIER_NODES = 24
#: The barrier weights are brought up to BARRIER_START over this many decades, from
#: where they hardly act (a step that fails holds them where they got to).
BARRIER_RAMP = 6.0
#: How a barrier solution is read: a limit whose smallest margin is within BARRIER_NEAR
#: of its scale is on its limit where the margin is within BARRIER_BAND times that
#: smallest margin.
BARRIER_NEAR = 5e-2
BARRIER_BAND = 3.0
EPS = "eps_reg"
RHO = "rho_reg_"
OFF = "off_reg_"
BAR = "bar_reg_"
WEIGHT = "w_secondary"
FAILURES = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)
