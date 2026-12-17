"""From a costate distribution to the exact extremal, with no other input.

:func:`solve` (or :class:`Homotopy`, to keep the compiled kernels for several
solves) takes the problem, its parameter values and a distribution of
initial costates (and of ``t_f`` when it is free). Everything else is found:
how, step by step, is described in :mod:`auto_optimal_control.route.extremals`.

The solver's parts are in :mod:`auto_optimal_control.route`, one topic per module;
:class:`Homotopy` holds the settings and binds them as its methods.
"""

import warnings
from typing import TYPE_CHECKING, Unpack

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import MemoKey, Segment, SegmentStart, Tolerances
from auto_optimal_control.arcs.unknowns import chains_of
from auto_optimal_control.build import build_kernels
from auto_optimal_control.policy import Lexicographic, SecondaryCost, analyze, resolve
from auto_optimal_control.pontryagin import OUTLINE_ABOVE_OPS, derive
from auto_optimal_control.problem import OptimalControlProblem
from auto_optimal_control.route import (
    barriers,
    births,
    event_margins,
    exact_candidates,
    exact_solves,
    extremals,
    folds,
    junctions,
    neighbours,
    portfolio,
    reading,
    regularization,
    reports,
    reversal,
    rises,
    sampling,
    seeding,
    splits,
    structures,
    tangents,
    touches,
    widths,
)
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.pipeline import default_pipelines
from auto_optimal_control.route.regularization import barrier, exact, regularize
from auto_optimal_control.route.results import (
    Costates,
    EndFn,
    FinalTime,
    HomotopyFailure,
    HomotopyResult,
    HomotopySuccess,
    Regularized,
    Rejected,
    SolveOptions,
    Step,
    reached,
)
from auto_optimal_control.route.rules import Route
from auto_optimal_control.symbolic.control_laws import bang_bang_controls

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.symbolic.certificates import Certificates

__all__ = [
    "Costates", "FinalTime", "Homotopy", "HomotopyFailure", "HomotopyResult", "HomotopySuccess", "Regularized",
    "SolveOptions", "Step", "barrier", "exact", "reached", "regularize", "solve",
]


class Homotopy:
    """The regularized and exact kernels of one problem, and the automatic solve.

    The kernels do not depend on the parameter values, so one instance
    serves every :meth:`solve`.

    Parameters
    ----------
    problem : OptimalControlProblem
    cache_dir : path, optional
        Where the compiled kernels are cached.
    rtol, atol : float
        Integration tolerances of the shooting.
    verbose : bool or int
        Print each step; 2 also prints every solve of the active-set route.
    policy : str or policy object
        What to do when the problem's optimal motion is not unique as stated
        (:mod:`~auto_optimal_control.policy`): ``"auto"`` (a
        :class:`~auto_optimal_control.policy.SecondaryCost` when needed),
        ``"as_stated"``, ``"strict"`` (raise), or a ``SecondaryCost`` or
        ``Lexicographic``. ``analysis`` holds what was found and
        ``problem`` the problem actually solved.
    outline_above : int or None
        Path constraints with more operations than this go on a tape and
        their arcs are solved at run time (:func:`~auto_optimal_control.pontryagin.derive`).
    """

    #: The route's integration tolerance (Rule R74), None for the shooting's own.
    path_rtol: float | None = None

    # What the route's rules keep between steps, each set where it is first needed.
    _route_scale: NDArray[np.float64]
    _crossed: set[tuple[tuple[str, int], tuple[str, int]]]
    _meetings_decided: set[tuple[tuple[str, int], tuple[str, int], float]]
    _carried: dict[tuple[str, int], NDArray[np.float64]]
    _split_limit: int
    _split_memo: tuple[int, float, float] | None
    _jac_eval: tuple[MemoKey, list[Segment], list[SegmentStart]]

    # The rules' switches below are off or on as noted; ``rules.RULES`` specifies each rule.
    def __init__(
        self,
        problem: OptimalControlProblem,
        *,
        cache_dir: "Path | None" = None,
        rtol: float = 1e-12,
        atol: float = 1e-12,
        verbose: bool = False,
        policy: str | Lexicographic | SecondaryCost = "auto",
        outline_above: int = OUTLINE_ABOVE_OPS,
    ) -> None:
        self.stated = problem
        self.analysis = analyze(problem)
        self.policy = resolve(policy, self.analysis)
        self.policy_text = "" if self.policy is None else self.policy.describe(self.analysis)
        self._stages: list[tuple[Homotopy, list[int]]] | None = None
        if isinstance(self.policy, SecondaryCost):
            problem = self.policy.apply(problem, self.analysis)
        elif isinstance(self.policy, Lexicographic):
            parts, problem = self.policy.stages(problem, self.analysis)
            self._stages = [(Homotopy(sub, cache_dir=cache_dir, rtol=rtol, atol=atol,
                                      verbose=verbose, policy="as_stated",
                                      outline_above=outline_above), idx)
                            for sub, idx in parts]
        if self.policy is not None and policy == "auto":
            name = self.stated.name or "problem"
            warnings.warn(f"{name}: {self.analysis}\nApplied the default policy, "
                          f"{self.policy_text}. Pass policy= to choose another.", stacklevel=2)
        self.problem = problem
        #: The problem's parameters of the current solve (none before one).
        self.params: NDArray[np.float64] = np.zeros(0)
        self.cache_dir = cache_dir
        self.options = Tolerances(rtol=rtol, atol=atol)
        self.verbose = verbose
        self.attempt_evaluations = 60      # MINPACK evaluations per exact attempt
        self.attempt_nfev = 50000          # right-hand-side evaluations per arc
        #: Right-hand-side evaluations per boundary arc solved at run time. A riding that can be held needed at most
        #: 3914 on the census's arm (610 with the STM); one that cannot takes ever shorter steps until a cap stops it.
        self.riding_nfev = 10000
        #: The same with the STM, where each evaluation is dearer (about 0.1 ms).
        self.riding_stm_nfev = 2000
        self.active_set_seconds = 60.0     # time budget of the active-set route (see below)
        #: Wall-clock budget of a whole solve, the reversed problem (rule R4) and the parallel routes' grace included;
        #: None leaves each route its own budget.
        self.solve_seconds: float | None = None
        self._solve_end: float | None = None
        self.active_set_backtracks = 8     # structures the active-set route may back out of
        # Where the limit offsets start: "together" (just above every peak) or "staggered" (rule R1: a random head start
        # per limit, drawn with offset_seed).
        self.offset_start = "together"
        self.offset_seed = 0
        # Rule R4: when a solve fails and the problem is certified time-reversible, solve the reversed problem and map
        # its extremal back (Lemma F).
        self.reversal = True
        self.split_rising = True
        self.holdable_births = True
        self.width_steps = False
        self.merge_touching = True
        self.offset_order = "joint"
        #: Rule R15: routes to try after the first fails, as attribute settings (each gets an equal share of the time
        #: left); empty for one route.
        self.portfolio: list[Route] = []
        self.stall_seconds = 60.0
        #: The path step's rules at each hook (``pipeline.py``): a hook's behaviour is the composition of its pipeline's
        #: rules that are on.
        self.pipelines = default_pipelines()
        #: Run the portfolio's routes at once in forked processes (one core each).
        self.parallel_routes = False
        #: Rule R72 (Observation O7): with parallel routes, the first ``route_width`` start at once and the rest join
        #: after ``route_delay`` seconds.
        self.staged_routes = False
        #: Rule R75 (Lemma DT): riding arcs' STMs in path problems from FNI's decoupled tangent propagator at this
        #: tolerance (None: integrated with the state).
        self.tangent_rtol = None
        #: Rule R78 (Lemma HE): held-set guards also tested at this many points inside each step of a riding arc (0: at
        #: the step's end only).
        self.held_interior = 0
        #: With parallel routes, the answer a route accepted is taken as it is (its exact shooting rebuilt here), not
        #: solved again in the parent.
        self.trust_routes = True
        #: Rule R74 (Lemma TB): the active-set route integrates to this tolerance (None: path_options as given); 1e-10
        #: when the rule is on.
        self.path_rtol = None
        self.route_width = 4
        self.route_delay = 6.0
        #: R72: which routes (1-based) start first (None: the first ``route_width``); chosen by Observation O7's
        #: schedule model on the routes measured with R74 and R75.
        self.route_first = (1, 2, 5, 6)
        self.corner_touches = False         # rule R12: refuted by Lemma L (see the note)
        self.corner_rel = 1e-2              # R12: how near the edge a peak must be
        #: Rule R16: after a step that overshoots a birth, place the next at it by a secant on the peak (Lemma N).
        self.locate_births = False
        #: Rule R25: after a step that crosses a split, place the next one at the split by a secant on the density (V2).
        self.locate_splits = False
        #: How large an event inside a step may be and still be repaired where the step landed (relative: a birth's peak
        #: excess to the limit's scale, a split's rise to max(1, abs(mu))); a larger one is located first (R16, R25).
        self.locate_tol = 1e-3
        #: Rule R26: a violation near an arc of its limit is born as a new arc when the limit is strictly below
        #: its level somewhere between them (event E1, Lemma E).
        self.separate_births = False
        #: Rule R27: R5's split is offered first with the gap of Lemma E3's moment conditions: mu equal at its ends, and
        #: D (mu - mu(a)) integrating to zero.
        self.split_normal_form = False
        #: Rule R28: a split R5 or R27 offers is taken only if the limit's multiplier no longer rises on the solution
        #: and no piece or gap has zero width (V4).
        self.split_must_resolve = False
        #: Rule R29 (Lemma U): when an arc's multiplier starts to rise where the limit's own control joins the held set,
        #: the piece is offered first leaving just before that moment.
        self.exit_before_saturation = False
        #: Rule R30 (V1's order monitor on the route): a solution whose junctions have crossed is not accepted: a large
        #: crossing means a shorter step, a small one a reorder (E5).
        self.watch_order = False
        #: Rule R38: junctions of different limits that cross by less than ``coincide_tol`` of T are coincident, not
        #: crossed (symmetry makes events coincide exactly, and rounding then leaves them crossed).
        self.coincident_junctions = False
        self.coincide_tol = 1e-8
        #: Rule R39 (a hand-over, Lemma K's forced exit): junctions whose reorder crosses back are tied.
        self.handover_ties = False
        self._ties = set()
        #: Rule R31 (V1's jump monitor): an order-1 arc whose entry multiplier pi is negative goes (Lemma H).
        self.retire_negative = False
        #: Rule R33: R5 splits the arc whose multiplier rises most relative to its own largest value on the arc.
        self.relative_rise = False
        #: Rule R34: R5's split is also offered seeded by continuity, and with wider gaps.
        self.wide_gaps = False
        #: Rule R35 (Bonnans & Hermant): an order-2 touch with ``g'' > 0`` becomes a short arc with its jump.
        self.touch_curvature = False
        #: Rule R36 (Lemma H2): on an order-2 arc the multiplier of ``g''`` must not rise either: acceptance checks it,
        #: and R5 splits the arc where it does.
        self.order2_rise = False
        #: Rule R37 (Deuflhard's adaptive pathfollowing): Newton's first contraction theta sets the step: above
        #: ``contraction_reject`` the solve ends, and the next step aims at ``contraction_target``. Below
        #: ``contraction_floor`` (in the leg's fraction) a step is solved as without the rule.
        self.contraction_steps = False
        self.contraction_target = 0.25
        self.contraction_reject = 0.5
        self.contraction_floor = 1e-3
        #: Rule R44: a fold of Lemma X is passed by arclength: the route turns back on the other order's branch until
        #: the structure changes, then goes on to its target.
        self.fold_turns = False
        self.fold_condition = 1e8          # the largest equilibrated condition of J taken as regular
        self.fold_turn_limit = 4           # turn-backs per route
        #: Rule R45: "corner" tightens the limits at R24's larger weight and then lowers the weight; "diagonal" lowers
        #: it together with the offsets.
        self.weight_path = "corner"
        #: Rule R47: when R24's walk of the weight stalls within ``walk_exact_gap`` decades, solve the exact problem.
        self.walk_exact = False
        self.walk_exact_gap = 0.3
        #: Rule R48: a quadratic predictor through the last three solutions of one structure, tried before the secant.
        self.quadratic_predictor = False
        #: Rule R46 (Lemma S): after a failed step, the steps grow to at most 0.9 of it for three successes before
        #: probing larger again.
        self.step_memory = False
        #: Rule R41: an exact solution rejected because junctions of different limits crossed is solved again with the
        #: events in the order of their times (E5).
        self.exact_reorders = False
        #: Rule R17: when a step fails while an arc shrinks, extrapolate w^2 (linear in s by Lemma E) to the arc's death
        #: and step past it without the arc.
        self.locate_deaths = False
        #: Rule R54: R25's location is not repeated at a density that jumps (Lemma P).
        self.density_jumps = False
        #: Rule R55 (Lemma AC): path solves judge Newton's steps by the natural monotonicity test.
        self.natural_monotonicity = False
        #: Rule R61 (Lemma AC): a path solve's chord starts from the last Jacobian of the same structure.
        self.carry_jacobian = False
        #: Rule R63 (Lemma AC 5): a path solve whose first Newton step contracts by more than 12 ends at once.
        self.hopeless_newton = False
        #: Rule R64 (Lemma V6): an accepted step's successor ends just past the predicted birth of a limit (the secant
        #: of its margin).
        self.births_ahead = False
        #: Rule R65 (Lemma S): after a step cut for an event, resume half the step before.
        self.resume_steps = False
        #: Rule R66 (Lemma IT): a touch point of a limit on an arc of that limit is absorbed into the arc.
        self.absorb_touches = False
        #: The free-violation checks read the densities' trajectory instead of sampling the solution again.
        self.one_sampling = True
        #: Rule R50: an order-2 arc whose width crosses zero inside a step dies there into a touch (Lemmas E'' and Z):
        #: the death is located by the secant and the touch solved just past it.
        self.order2_deaths = False
        #: Rule R18: an arc whose multiplier rises from its entry (to its exit) is trimmed before any split is tried.
        self.trim_rising = False
        #: Rule R20: an order-1 arc that collapses to zero width with a positive jump is carried on as an order-1 touch
        #: point: a stand-in for an arc too short to solve, not an extremal (Jacobson, Lele & Speyer).
        self.collapsed_touches = False
        #: Rule R90: a path solve whose chord fails close to the solution (below ``path_fallback``) tries Newton with
        #: fresh Jacobians and a line search before MINPACK.
        self.path_newton = False
        #: R90 also tries its Newton on chords that fail with a residual below this (MINPACK still only below
        #: ``path_fallback``).
        self.path_newton_reach = 0.0
        #: Rule R93: after a change of structure, the Euler predictor along the tangent.
        self.tangent_predictor = False
        #: Rule R94: a settle that reaches one structure a third time stops.
        self.settle_cycles = False
        #: Rule R95 (Lemma WS): the predictor from exact tangents dv/ds (Hermite through the last two solutions of a
        #: structure, Euler after a change).
        self.exact_tangents = False
        #: Rule R96 (Kantorovich, with R95): R37's contraction steps with the order of R95's predictor, steering down to
        #: ``contraction_floor``.
        self.kantorovich_steps = False
        #: Rule R97 (with R95): an accepted step's successor ends just past the first junction coincidence, arc death or
        #: birth that the exact tangent puts inside it.
        self.events_ahead = False
        #: R97 also predicts births by the envelope theorem (an extra sampling per step; R64's secant does without).
        self.events_ahead_births = False
        #: Rule R98: a settle whose rounds alternate two orders of adjacent junctions of different limits ties them to
        #: one instant (R39's rows).
        self.cycle_ties = False
        #: Rule R99: a step whose guess converged and overshot an event is shortened without trying its other guesses.
        self.one_converged = False
        #: Rule R100: the continuation from a neighbour predicts each step from exact tangents in the parameters.
        self.neighbour_tangents = False
        #: Rule R101: two junctions the exact tangent brings together within the next step are decided at their meeting,
        #: from first-order conditions: the swapped order where its gap opens, else one instant (tied, R39's rows).
        self.degenerate_points = False
        #: Rule R102: given a neighbour's answer whose limits are looser, the active-set route starts from it and lowers
        #: the offsets to zero: a continuation that may change the structure.
        self.neighbour_route = False
        self._route_start: HomotopyResult | None = None
        #: The contraction above which the current step's chord gives up (R37), while a steered step is being solved.
        self._reject_theta: float | None = None
        #: The exact solve starts with Newton steps (fresh Jacobians) from the path solution, and falls back to MINPACK
        #: only if they do not reach the tolerance.
        self.exact_newton = True
        #: The separate seed traces all moving components at once (one integration per step) rather than one at a time.
        self.joint_seed = True
        #: Rules R21 and R103: an exact solution rejected because an order-1 arc's multiplier rises (Lemma H) is split
        #: there, with the route's candidates, settled at the end of the offsets, and solved exactly again.
        self.exact_splits = False
        #: Rule R32: an exact solution rejected because a limit is violated off its arcs gets the birth there (E1).
        self.exact_births = False
        self._last_rejected: Rejected | None = None
        #: Diagnostics of the last solve; snapshots of failed steps go to ``snapshot_dir`` (None: none), named by
        #: ``snapshot_tag``; ``check_lemmas`` runs the lemma oracles on every path solution (slow: for development).
        self.diagnostics = Diagnostics()
        self.snapshot_dir: str | None = None
        self.snapshot_tag: str | None = None
        self.check_lemmas = False
        #: Path solves the active-set route may make (``active_set_seconds`` is the wall-clock budget).
        self.max_path_solves = 1500        # rule R2: neutral on the census (see the note)
        self.edge_exits = False         # rule R8: tried, no gain (see the note)
        self._certificates: Certificates | None = None
        self.penalty_seconds = 300.0       # time budget of the penalty route
        #: Rule R104 (Lemma IP): the barrier route goes first, with the other routes as its fallback, within this
        #: budget.
        self.barrier_route = False
        self.barrier_seconds = 60.0
        self.path_options = Tolerances(rtol=rtol, atol=atol)    # along the active-set route
        self.path_evaluations = 240        # MINPACK evaluations per solve on that route
        self.path_fallback = 1e-2          # a chord step that ends below this earns MINPACK
        # With parallel > 1, each candidate structure and `variants` jittered copies of it are solved at once in forked
        # processes, each stopped after candidate_seconds; the first (in order) that converged is taken.
        self.parallel = 0
        self.variants = 3
        self.candidate_seconds = 2.0
        #: Rule R91: exact candidates from readings whose ramps take up to READY_EARLY of the horizon, not READY_RAMPS
        #: (see :meth:`_candidates`).
        self.early_candidates = False
        #: The shortest continuation step from a neighbour (:meth:`_from_neighbour`), as a share of the way.
        self.neighbour_min_step = 1.0 / 64
        self.bang_bang = bang_bang_controls(problem)
        kernel_problem, self.weight_symbol, self.weight_value = regularization.weighted(
            self.stated, problem, self.policy, self.analysis)
        #: Lemma WS: the running cost is L0 + w L1 with L0 free of the states and the controls (and w nowhere else), so
        #: with the costates and multipliers scaled by 1/w the extremal field does not depend on w (rule R95's exact
        #: tangent in w).
        primary = sp.sympify(self.stated.running_cost)
        self.weight_scales = (self.weight_symbol is not None and not self.bang_bang
                              and not (primary.free_symbols
                                       & (set(self.stated.states) | set(self.stated.controls))))
        #: Rule R24: the active-set route brings the limits in with the secondary weight this many times its value, then
        #: walks it down to its value (Lemma W); None or 1: at its value throughout.
        self.weight_start: int | None = None
        self.regularized_source = kernel_problem
        self.regularized, self.eps_symbol, self.rho_symbols = regularize(kernel_problem,
                                                                        self.bang_bang)
        # Limits ridden at run time have no penalty route, whose tapes would take most of the compile.
        self.outline_above = outline_above
        self.kr = build_kernels(derive(self.regularized, penalties_when_riding=False,
                                       outline_above=outline_above), cache_dir=cache_dir)
        if self.kr.system.riding is not None:
            self.active_set_seconds = 300.0     # many arcs, and no penalty route to fall back on
        self.nc = len(problem.path_constraints)
        self._kx: Kernels | None = None
        self._kb: Kernels | None = None
        self._ends: tuple[EndFn | None, EndFn | None] | None = None
        self._seed_key: tuple[float, ...] | None = None
        self._seed: NDArray[np.float64] | None = None
        t, x, p = problem.time, problem.states, problem.params
        self._terminal = sp.lambdify((t, x, p), problem.terminal_cost, "numpy")
        # Symbolic work that depends on the problem alone is done here, so the first solve does not pay for it: the
        # ends' functions, and R23's closed-form certificate of the free arcs (Lemma T).
        self._end_functions()
        if MultiArcShooting.closed_free_default:
            chains_of(self.kr)

    # the whole solve
    _active_set = extremals.active_set
    solve = extremals.solve_problem
    certificates = property(extremals.certificates)
    _lexicographic = extremals.lexicographic
    _extremal = extremals.extremal
    _solve = extremals.find_extremal
    # kernels and parameters of the regularized, exact and barrier problems
    exact_kernels = property(regularization.exact_kernels)
    barrier_kernels = property(regularization.barrier_kernels)
    exact_params = regularization.exact_params
    regularized_params = regularization.regularized_params
    _weight_route = regularization.weight_route
    _eps_at = regularization.eps_at
    _weight_moved = regularization.weight_moved
    _smoothed = regularization.smoothed
    _first_eps = regularization.first_eps
    _regularized_cost = regularization.regularized_cost
    # the first solution
    objective = seeding.objective
    _end_functions = seeding.end_functions
    _limits_broken_at_the_ends = seeding.limits_broken_at_the_ends
    _free_arc_params = seeding.free_arc_params
    _separate_blocks = seeding.separate_blocks
    _block_system = seeding.block_system
    _separate_seed = seeding.separate_seed
    _common_time = staticmethod(seeding.common_time)
    _shrink = seeding.shrink
    _sampler = seeding.sampler
    _first_solution = seeding.first_solution
    # several routes
    _routes_in_parallel = portfolio.routes_in_parallel
    _speculate = portfolio.speculate
    _active_routes = portfolio.active_routes
    # the route's exact tangents
    _costate_mask = tangents.costate_mask
    _moved = tangents.moved
    _offset_rows = tangents.offset_rows
    _route_dq = tangents.route_dq
    _route_rows_p = tangents.route_rows_p
    _route_rows = tangents.route_rows
    _exact_tangent = tangents.exact_tangent
    _params_at = tangents.params_at
    # a solution sampled
    _free_samples = sampling.free_samples
    _samples_of = staticmethod(sampling.samples_of)
    _sample_segments = sampling.sample_segments
    _densities = sampling.densities
    _segment_sample = sampling.segment_sample
    _free_violations = sampling.free_violations
    # the distance to the next event
    _birth_fraction = event_margins.birth_fraction
    _split_fraction = event_margins.split_fraction
    _margins = event_margins.margins
    _margin_rates = event_margins.margin_rates
    _peak_value = event_margins.peak_value
    # limits brought in
    _activate = births.activate
    _corner_peak = births.corner_peak
    _holdable = births.holdable
    # changes of structure
    _merge_touching = structures.merge_touching
    _absorb_touches = touches.absorb_touches
    _mas_entries = structures.mas_entries
    _arcs_of = staticmethod(structures.arcs_of)
    _touch_arcs = touches.touch_arcs
    _touches_as_arcs = touches.touches_as_arcs
    _touch_curvatures = touches.touch_curvatures
    _peak_time = structures.peak_time
    _on_limit = structures.on_limit
    _end_structure = structures.end_structure
    _bound_options = structures.bound_options
    _jittered = structures.jittered
    _retire = structures.retire
    # the order of junctions
    _event_labels = staticmethod(junctions.event_labels)
    _swapped_pairs = junctions.swapped_pairs
    _tied_events = junctions.tied_events
    _tie_locked = junctions.tie_locked
    _event_time_gradient = junctions.event_time_gradient
    _event_near = junctions.event_near
    _gap_rate = junctions.gap_rate
    _land_on_meeting = junctions.land_on_meeting
    _tie_group = junctions.tie_group
    _crossing_evidence = junctions.crossing_evidence
    _degenerate_point = junctions.degenerate_point
    _tie_crossing = junctions.tie_crossing
    _coincide = junctions.coincide
    _event_column = staticmethod(junctions.event_column)
    _order_crossing = staticmethod(junctions.order_crossing)
    # folds
    _turn_back = folds.turn_back
    _fold_rates = folds.fold_rates
    _fold_hypotheses = folds.fold_hypotheses
    _fold_check = folds.fold_check
    # steps in an arc's width
    _solve_structure = widths.solve_structure
    _width_step = widths.width_step
    _order2_death = widths.order2_death
    _death_points = widths.death_points
    _width_moves = widths.width_moves
    # splits
    _split_rising_order2 = splits.split_rising_order2
    _jump_splits = splits.jump_splits
    _split_rising = splits.split_rising
    _split_gap = staticmethod(splits.split_gap)
    # rising multipliers
    _rise_report = rises.rise_report
    _own_saturation = rises.own_saturation
    _split_resolved = rises.split_resolved
    _split_weights = rises.split_weights
    # exact solves and their acceptance
    _accept = exact_solves.accept
    _verdict = exact_solves.verdict
    _multi_arc = exact_solves.multi_arc
    _rebuilt = exact_solves.rebuilt
    _exact_jump = exact_solves.exact_jump
    _rejection = exact_solves.rejection
    _entries = staticmethod(exact_solves.entries)
    # candidate structures solved exactly
    _assemble = exact_candidates.assemble
    _fit_jumps = exact_candidates.fit_jumps
    _attempt = exact_candidates.attempt
    # reading a regularized solution
    _read = reading.read
    _runs = staticmethod(reading.runs)
    _candidates = reading.candidates
    _structure = reading.structure
    # the barrier route
    _barrier = barriers.barrier_route
    # a neighbour's answer
    _neighbour_state = neighbours.neighbour_state
    _from_neighbour = neighbours.from_neighbour
    # time reversal
    _reversed_params = reversal.reversed_params
    _reflected = staticmethod(reversal.reflected)
    _through_reversal = reversal.through_reversal
    # the log
    _say = reports.say
    _detail = reports.detail
    _junction_text = reports.junction_text
    _junction_text_plain = reports.junction_text_plain
    _names = reports.names


def solve(
    problem: OptimalControlProblem,
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None = None,
    *,
    cache_dir: "Path | None" = None,
    verbose: bool = False,
    policy: str | Lexicographic | SecondaryCost = "auto",
    **options: Unpack[SolveOptions],
) -> HomotopyResult:
    """:meth:`Homotopy.solve` in one call: see :class:`Homotopy` and the module docs.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem to solve.
    params : ArrayLike
        Its parameter values.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None, default None
        Distribution of the final time, when that is free.
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    verbose : bool, default False
        Log each step.
    policy : str | Lexicographic | SecondaryCost, default 'auto'
        What to do when the optimal motion is not unique (:mod:`~auto_optimal_control.policy`).
    **options : Unpack[SolveOptions]
        Options of :meth:`Homotopy.solve`.

    Returns
    -------
    HomotopyResult
        The extremal found, or why none was.
    """
    return Homotopy(problem, cache_dir=cache_dir, verbose=verbose, policy=policy).solve(
        params, costates, final_time, **options)
