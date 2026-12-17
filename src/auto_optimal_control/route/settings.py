"""The solver's settings: its budgets, and the switch of every rule.

``rules.RULES`` specifies each rule and names its switch here; a path rule whose
switch is off never acts (:mod:`auto_optimal_control.route.pipeline`).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from auto_optimal_control.arcs.records import Tolerances

if TYPE_CHECKING:
    from auto_optimal_control.route.rules import Route


@dataclass
class Settings:
    """Budgets and rule switches of a :class:`~auto_optimal_control.homotopy.Homotopy`.

    They may be changed between solves. A solve that needs its own (a route of rule R15's
    portfolio, a budget cut short) works on a copy, so these stay as they were set.
    """

    #: MINPACK evaluations per exact attempt.
    attempt_evaluations: int = 60
    #: Right-hand-side evaluations per arc.
    attempt_nfev: int = 50000
    #: Right-hand-side evaluations per boundary arc solved at run time. A riding that can be held needed at most
    #: 3914 on the census's arm (610 with the STM); one that cannot takes ever shorter steps until a cap stops it.
    riding_nfev: int = 10000
    #: The same with the STM, where each evaluation is dearer (about 0.1 ms).
    riding_stm_nfev: int = 2000
    #: Time budget of the active-set route.
    active_set_seconds: float = 60.0
    #: Wall-clock budget of a whole solve, the reversed problem (rule R4) and the parallel routes' grace included;
    #: None leaves each route its own budget.
    solve_seconds: float | None = None
    #: Structures the active-set route may back out of.
    active_set_backtracks: int = 8
    #: Where the limit offsets start: "together" (just above every peak) or "staggered" (rule R1: a random head start
    #: per limit, drawn with offset_seed).
    offset_start: str = "together"
    offset_seed: int = 0
    #: Rule R4: when a solve fails and the problem is certified time-reversible, solve the reversed problem and map
    #: its extremal back (Lemma F).
    reversal: bool = True
    #: Rule R5: an arc whose multiplier rises is split there (Lemma H).
    split_rising: bool = True
    #: Rule R6: an arc is born only as wide as its limit can be held (Lemma I).
    holdable_births: bool = True
    #: Rule R2: where a step stalls beside a young arc, step in the arc's width instead.
    width_steps: bool = False
    #: Rule R11: arcs of one limit that touch or overlap are one arc.
    merge_touching: bool = True
    #: Rule R13: the limits' offsets fall together ("joint") or one at a time ("sequential").
    offset_order: str = "joint"
    #: Rule R15: routes to try after the first fails, as attribute settings (each gets an equal share of the time
    #: left); empty for one route.
    portfolio: "list[Route]" = field(default_factory=list)
    #: With a portfolio, a route without a new low of its offsets for this long yields to the next.
    stall_seconds: float = 60.0
    #: Run the portfolio's routes at once in forked processes (one core each).
    parallel_routes: bool = False
    #: Rule R72 (Observation O7): with parallel routes, the first ``route_width`` start at once and the rest join
    #: after ``route_delay`` seconds.
    staged_routes: bool = False
    #: Rule R75 (Lemma DT): riding arcs' STMs in path problems from FNI's decoupled tangent propagator at this
    #: tolerance (None: integrated with the state).
    tangent_rtol: float | None = None
    #: Rule R78 (Lemma HE): held-set guards also tested at this many points inside each step of a riding arc (0: at
    #: the step's end only).
    held_interior: int = 0
    #: With parallel routes, the answer a route accepted is taken as it is (its exact shooting rebuilt here), not
    #: solved again in the parent.
    trust_routes: bool = True
    #: Rule R74 (Lemma TB): the active-set route integrates to this tolerance (None: path_options as given); 1e-10
    #: when the rule is on.
    path_rtol: float | None = None
    route_width: int = 4
    route_delay: float = 6.0
    #: R72: which routes (1-based) start first (None: the first ``route_width``); chosen by Observation O7's
    #: schedule model on the routes measured with R74 and R75.
    route_first: tuple[int, ...] | None = (1, 2, 5, 6)
    #: Rule R12: a peak near the holdable set's edge is born as a touch; refuted by Lemma L (see the note).
    corner_touches: bool = False
    #: R12: how near the edge a peak must be.
    corner_rel: float = 1e-2
    #: Rule R16: after a step that overshoots a birth, place the next at it by a secant on the peak (Lemma N).
    locate_births: bool = False
    #: Rule R25: after a step that crosses a split, place the next one at the split by a secant on the density (V2).
    locate_splits: bool = False
    #: How large an event inside a step may be and still be repaired where the step landed (relative: a birth's peak
    #: excess to the limit's scale, a split's rise to max(1, abs(mu))); a larger one is located first (R16, R25).
    locate_tol: float = 1e-3
    #: Rule R26: a violation near an arc of its limit is born as a new arc when the limit is strictly below
    #: its level somewhere between them (event E1, Lemma E).
    separate_births: bool = False
    #: Rule R27: R5's split is offered first with the gap of Lemma E3's moment conditions: mu equal at its ends, and
    #: D (mu - mu(a)) integrating to zero.
    split_normal_form: bool = False
    #: Rule R28: a split R5 or R27 offers is taken only if the limit's multiplier no longer rises on the solution
    #: and no piece or gap has zero width (V4).
    split_must_resolve: bool = False
    #: Rule R29 (Lemma U): when an arc's multiplier starts to rise where the limit's own control joins the held set,
    #: the piece is offered first leaving just before that moment.
    exit_before_saturation: bool = False
    #: Rule R30 (V1's order monitor on the route): a solution whose junctions have crossed is not accepted: a large
    #: crossing means a shorter step, a small one a reorder (E5).
    watch_order: bool = False
    #: Rule R38: junctions of different limits that cross by less than ``coincide_tol`` of T are coincident, not
    #: crossed (symmetry makes events coincide exactly, and rounding then leaves them crossed).
    coincident_junctions: bool = False
    coincide_tol: float = 1e-8
    #: Rule R39 (a hand-over, Lemma K's forced exit): junctions whose reorder crosses back are tied.
    handover_ties: bool = False
    #: Rule R31 (V1's jump monitor): an order-1 arc whose entry multiplier pi is negative goes (Lemma H).
    retire_negative: bool = False
    #: Rule R33: R5 splits the arc whose multiplier rises most relative to its own largest value on the arc.
    relative_rise: bool = False
    #: Rule R34: R5's split is also offered seeded by continuity, and with wider gaps.
    wide_gaps: bool = False
    #: Rule R35 (Bonnans & Hermant): an order-2 touch with ``g'' > 0`` becomes a short arc with its jump.
    touch_curvature: bool = False
    #: Rule R36 (Lemma H2): on an order-2 arc the multiplier of ``g''`` must not rise either: acceptance checks it,
    #: and R5 splits the arc where it does.
    order2_rise: bool = False
    #: Rule R37 (Deuflhard's adaptive pathfollowing): Newton's first contraction theta sets the step: above
    #: ``contraction_reject`` the solve ends, and the next step aims at ``contraction_target``. Below
    #: ``contraction_floor`` (in the leg's fraction) a step is solved as without the rule.
    contraction_steps: bool = False
    contraction_target: float = 0.25
    contraction_reject: float = 0.5
    contraction_floor: float = 1e-3
    #: Rule R44: a fold of Lemma X is passed by arclength: the route turns back on the other order's branch until
    #: the structure changes, then goes on to its target.
    fold_turns: bool = False
    #: The largest equilibrated condition of J taken as regular.
    fold_condition: float = 1e8
    #: Turn-backs per route.
    fold_turn_limit: int = 4
    #: Rule R45: "corner" tightens the limits at R24's larger weight and then lowers the weight; "diagonal" lowers
    #: it together with the offsets.
    weight_path: str = "corner"
    #: Rule R47: when R24's walk of the weight stalls within ``walk_exact_gap`` decades, solve the exact problem.
    walk_exact: bool = False
    walk_exact_gap: float = 0.3
    #: Rule R48: a quadratic predictor through the last three solutions of one structure, tried before the secant.
    quadratic_predictor: bool = False
    #: Rule R46 (Lemma S): after a failed step, the steps grow to at most 0.9 of it for three successes before
    #: probing larger again.
    step_memory: bool = False
    #: Rule R41: an exact solution rejected because junctions of different limits crossed is solved again with the
    #: events in the order of their times (E5).
    exact_reorders: bool = False
    #: Rule R17: when a step fails while an arc shrinks, extrapolate w^2 (linear in s by Lemma E) to the arc's death
    #: and step past it without the arc.
    locate_deaths: bool = False
    #: Rule R54: R25's location is not repeated at a density that jumps (Lemma P).
    density_jumps: bool = False
    #: Rule R55 (Lemma AC): path solves judge Newton's steps by the natural monotonicity test.
    natural_monotonicity: bool = False
    #: Rule R61 (Lemma AC): a path solve's chord starts from the last Jacobian of the same structure.
    carry_jacobian: bool = False
    #: Rule R63 (Lemma AC 5): a path solve whose first Newton step contracts by more than 12 ends at once.
    hopeless_newton: bool = False
    #: Rule R64 (Lemma V6): an accepted step's successor ends just past the predicted birth of a limit (the secant
    #: of its margin).
    births_ahead: bool = False
    #: Rule R65 (Lemma S): after a step cut for an event, resume half the step before.
    resume_steps: bool = False
    #: Rule R66 (Lemma IT): a touch point of a limit on an arc of that limit is absorbed into the arc.
    absorb_touches: bool = False
    #: The free-violation checks read the densities' trajectory instead of sampling the solution again.
    one_sampling: bool = True
    #: Rule R50: an order-2 arc whose width crosses zero inside a step dies there into a touch (Lemmas E'' and Z):
    #: the death is located by the secant and the touch solved just past it.
    order2_deaths: bool = False
    #: Rule R18: an arc whose multiplier rises from its entry (to its exit) is trimmed before any split is tried.
    trim_rising: bool = False
    #: Rule R20: an order-1 arc that collapses to zero width with a positive jump is carried on as an order-1 touch
    #: point: a stand-in for an arc too short to solve, not an extremal (Jacobson, Lele & Speyer).
    collapsed_touches: bool = False
    #: Rule R90: a path solve whose chord fails close to the solution (below ``path_fallback``) tries Newton with
    #: fresh Jacobians and a line search before MINPACK.
    path_newton: bool = False
    #: R90 also tries its Newton on chords that fail with a residual below this (MINPACK still only below
    #: ``path_fallback``).
    path_newton_reach: float = 0.0
    #: Rule R93: after a change of structure, the Euler predictor along the tangent.
    tangent_predictor: bool = False
    #: Rule R94: a settle that reaches one structure a third time stops.
    settle_cycles: bool = False
    #: Rule R95 (Lemma WS): the predictor from exact tangents dv/ds (Hermite through the last two solutions of a
    #: structure, Euler after a change).
    exact_tangents: bool = False
    #: Rule R96 (Kantorovich, with R95): R37's contraction steps with the order of R95's predictor, steering down to
    #: ``contraction_floor``.
    kantorovich_steps: bool = False
    #: Rule R97 (with R95): an accepted step's successor ends just past the first junction coincidence, arc death or
    #: birth that the exact tangent puts inside it.
    events_ahead: bool = False
    #: R97 also predicts births by the envelope theorem (an extra sampling per step; R64's secant does without).
    events_ahead_births: bool = False
    #: Rule R98: a settle whose rounds alternate two orders of adjacent junctions of different limits ties them to
    #: one instant (R39's rows).
    cycle_ties: bool = False
    #: Rule R99: a step whose guess converged and overshot an event is shortened without trying its other guesses.
    one_converged: bool = False
    #: Rule R100: the continuation from a neighbour predicts each step from exact tangents in the parameters.
    neighbour_tangents: bool = False
    #: Rule R101: two junctions the exact tangent brings together within the next step are decided at their meeting,
    #: from first-order conditions: the swapped order where its gap opens, else one instant (tied, R39's rows).
    degenerate_points: bool = False
    #: Rule R102: given a neighbour's answer whose limits are looser, the active-set route starts from it and lowers
    #: the offsets to zero: a continuation that may change the structure.
    neighbour_route: bool = False
    #: The exact solve starts with Newton steps (fresh Jacobians) from the path solution, and falls back to MINPACK
    #: only if they do not reach the tolerance.
    exact_newton: bool = True
    #: The separate seed traces all moving components at once (one integration per step) rather than one at a time.
    joint_seed: bool = True
    #: Rules R21 and R103: an exact solution rejected because an order-1 arc's multiplier rises (Lemma H) is split
    #: there, with the route's candidates, settled at the end of the offsets, and solved exactly again.
    exact_splits: bool = False
    #: Rule R32: an exact solution rejected because a limit is violated off its arcs gets the birth there (E1).
    exact_births: bool = False
    #: Where snapshots of failed steps go (None: none), and the tag they are named by.
    snapshot_dir: str | None = None
    snapshot_tag: str | None = None
    #: Run the lemma oracles on every path solution (slow: for development).
    check_lemmas: bool = False
    #: Path solves the active-set route may make (``active_set_seconds`` is the wall-clock budget).
    max_path_solves: int = 1500
    #: Rule R8: an exit past the edge of the holdable set is pulled back to it; tried, no gain (see the note).
    edge_exits: bool = False
    #: Time budget of the penalty route.
    penalty_seconds: float = 300.0
    #: Rule R104 (Lemma IP): the barrier route goes first, with the other routes as its fallback, within this
    #: budget.
    barrier_route: bool = False
    barrier_seconds: float = 60.0
    #: MINPACK evaluations per solve along the active-set route.
    path_evaluations: int = 240
    #: A chord step that ends below this earns MINPACK.
    path_fallback: float = 1e-2
    #: With parallel > 1, each candidate structure and `variants` jittered copies of it are solved at once in forked
    #: processes, each stopped after candidate_seconds; the first (in order) that converged is taken.
    parallel: int = 0
    variants: int = 3
    candidate_seconds: float = 2.0
    #: Rule R91: exact candidates from readings whose ramps take up to READY_EARLY of the horizon, not READY_RAMPS
    #: (see :func:`~auto_optimal_control.route.reading.candidates`).
    early_candidates: bool = False
    #: The shortest continuation step from a neighbour, as a share of the way.
    neighbour_min_step: float = 1.0 / 64
    #: Rule R24: the active-set route brings the limits in with the secondary weight this many times its value, then
    #: walks it down to its value (Lemma W); None or 1: at its value throughout.
    weight_start: float | None = None
    #: Tolerances along the active-set route.
    path_options: Tolerances = field(default_factory=lambda: Tolerances(rtol=1e-12, atol=1e-12))
