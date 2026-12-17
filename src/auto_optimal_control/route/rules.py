"""The solver's rules, each with its specification (``docs/notes/structure_certificates.md``,
"How a rule is specified").

A rule acts at one *hook* of the active-set route, on a *trigger*. Its *soundness*
is what it provably preserves (always: the answers accepted), from the lemma named.
Its *effectiveness* is either a lemma about the solver's own problem (that the path
is regular in some parameter, that Newton converges from the seed) or the word
``"heuristic"``. ``targets`` names the failure class of
:class:`~auto_optimal_control.route.diagnostics.Diagnostics` the rule should reduce; it
is judged on that class first and on the number of cases solved second.

``switch`` is where the rule is turned on: a field of the solver's
:class:`~auto_optimal_control.route.settings.Settings` (``"offset_start=staggered"`` for
a value) or a class default of :class:`~auto_optimal_control.shooting.MultiArcShooting` or
:class:`~auto_optimal_control.shooting.SingleShooting` (``"Class.attribute"``).
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.route.settings import Settings


@dataclass(frozen=True)
class Rule:
    name: str
    hook: str
    trigger: str
    action: str
    lemmas: tuple[str, ...]
    effectiveness: str
    targets: str
    switch: str


RULES = (
    Rule("R1", "route start", "every solve", "stagger the offsets' starting values at random",
         ("C", "D"), "Lemma D (births separate with probability one)", "coincident births",
         "offset_start=staggered"),
    Rule("R2", "step stalled", "a step fails with ds < 1e-3 beside a young order-1 arc",
         "step in the arc's width with the route parameter solved for (the route's column dR/ds exact by Lemmas WS and "
         "OF where they apply)", ("E", "WS", "OF"),
         "Lemma E (the branch is smooth in the width)", "stalled",
         "width_steps"),
    Rule("R4", "solve failed", "the forward solve is not exact and C6 holds",
         "solve the time-reversed problem and map its answer back", ("F",), "heuristic",
         "not exact", "reversal"),
    Rule("R5", "consistent step", "an order-1 arc's multiplier rises",
         "split the arc around the rise", ("H",), "heuristic", "mu rises (Lemma H)",
         "split_rising"),
    Rule("R6", "newborn arc", "a violation is to be brought in as an order-1 arc",
         "pull the arc's ends in to the holdable stretch about the peak", ("I",), "heuristic",
         "seed failed: riding_failed", "holdable_births"),
    Rule("R7", "junction rows", "every order-1 junction under C2",
         "use dg/dt = 0 under the far side's control", ("J",), "heuristic",
         "converged off the edge", "MultiArcShooting.rate_junctions_default"),
    Rule("R8", "seed failed", "a seed's riding fails partway",
         "pull the arc's exit in to the edge", ("I", "J"), "heuristic",
         "seed failed: riding_failed", "edge_exits"),
    Rule("R10", "evaluation", "a segment ends before it starts (an arc's width < 0)",
         "integrate it backward instead of failing", ("E",),
         "Lemma E, step 1 (the rows are smooth in the width through zero)", "negative_width",
         "MultiArcShooting.backward_default"),
    Rule("R10b", "evaluation", "riding backward through a negative-width arc fails",
         "continue it on the free law (continuous at zero width)", ("E",),
         "continuity is enough for Newton to step back; never an answer", "riding_failed backward",
         "MultiArcShooting.backward_fallback_default"),
    Rule("R11", "structure", "two arcs of one limit touch or overlap",
         "merge them into one arc whose jump carries both", (), "by construction",
         "'entered twice' failures", "merge_touching"),
    Rule("R12", "newborn arc", "a violation's peak lies on the edge of the holdable set",
         "bring the limit in as an order-1 touch point, not an arc", ("I'", "L"), "heuristic",
         "settle failed: no structure converged", "corner_touches"),
    Rule("R13", "route start", "every solve",
         "bring the limits in one at a time, the most violated first", ("I'",), "heuristic",
         "seed failed: riding_failed", "offset_order=sequential"),
    Rule("R14", "riding", "the riding problem is infeasible only by rounding (margin ~ 0)",
         "ride the corner, with mu from the last interior control", ("I", "B"),
         "continuity from the holdable side", "riding_failed", "always"),
    Rule("R15", "route failed", "the active-set route fails",
         "try the next route of a portfolio in the time left", ("D",), "heuristic",
         "not exact", "portfolio"),
    Rule("R16", "step failed", "a converged step overshoots a birth (violation too large)",
         "shorten the step to the birth by a secant on the peak excess; with R95, by the quadratic through the start's "
         "value and exact rate (Lemma MR) and the end's value", ("N", "MR"),
         "Lemma N (the peak excess is C^1 in the route parameter before a birth); Lemma MR (its rate is the envelope "
         "theorem's, exact from the STM at the peak)",
         "settle failed: violation too large", "locate_births"),
    Rule("R17", "step failed", "a step fails while a finite order-1 arc shrinks",
         "extrapolate w^2 to the arc's death and step past it without the arc", ("E",),
         "Lemma E (w^2 is C^1 in s with a nonzero slope at a death)", "not converged",
         "locate_deaths"),
    Rule("R18", "consistent step", "an order-1 arc's multiplier rises from its entry or to its exit",
         "trim the arc to where the rise ends (starts)", ("H",), "heuristic",
         "mu rises (Lemma H)", "trim_rising"),
    Rule("R20", "structure", "an order-1 arc collapses with a positive jump, or an order-1 limit is born",
         "carry it as an order-1 touch point (offered after the arc at a birth)", ("E", "Q"),
         "a stand-in on the route only; it grows back into an arc beside a violation",
         "settle failed: no structure converged", "collapsed_touches"),
    Rule("R21", "exact rejected", "an exact solution's order-1 multiplier rises (Lemma H)",
         "split the arc there, settle on the route at the end of the offsets, solve again",
         ("H",), "the split's own exact solve is judged as any other",
         "rejected: mu rises (Lemma H)", "exact_splits"),
    Rule("R22", "evaluation", "a boundary arc ridden at run time changes its held set",
         "stop the step there and flip the held set; a fixed set rides by one linear solve",
         ("R", "B"), "Lemma R (the flow is continuous there, so the STM carries through)",
         "riding cost (evaluations per arc)", "MultiArcShooting.held_events_default"),
    Rule("R23", "evaluation", "a free arc of a problem certified as integrator chains",
         "evaluate it, its STM and its cost in closed form instead of integrating",
         ("T",), "Lemma T (the closed form is the flow; the STM is exact)",
         "free-arc cost (integration time)", "MultiArcShooting.closed_free_default"),
    Rule("R60", "evaluation", "a boundary arc whose ridden limits each bound one state of an integrator chain (a rate "
                              "or a position limit of the jerk chain), of a problem certified for R23",
         "evaluate it, its STM and its cost in closed form: the free flow with those chains' controls held at 0",
         ("T", "T''"), "Lemma T'' (riding g = a s - b holds the chain's control at 0 and adds nothing to the costates' "
                       "equations, so the arc is the free flow with that control fixed; the STM is exact)",
         "riding cost (integration time)", "MultiArcShooting.pinned_riding"),
    Rule("R24", "route start", "the policy's secondary cost has a numeric weight w",
         "bring the limits in at k w, then walk the weight down to w along the route",
         ("W", "N"), "Lemma W (the flow's curvature is O(1/w), so Newton's radius is O(w))",
         "not converged", "weight_start=10"),
    Rule("R25", "consistent step", "an order-1 arc's density turns negative inside a step",
         "shorten the step to the split by a secant on the density", ("H", "V"),
         "V2 (the density at a fixed time is C^1 in the route parameter on a fixed structure)",
         "rejected: mu rises (Lemma H)", "locate_splits"),
    Rule("R26", "newborn arc", "a violation lies near an arc of its limit, with the limit strictly below its level "
                               "between them",
         "bring it in as a new arc (a birth), not by widening the arc over it", ("E", "V"),
         "Lemma E (a birth is a new arc at an interior peak; widening covers a free stretch)",
         "rejected: mu rises (Lemma H)", "separate_births"),
    Rule("R27", "consistent step", "an order-1 arc's multiplier rises inside it (R5 fires)",
         "offer first the gap of the moment conditions: mu(a) = mu(b), int_a^b D (mu - mu(a)) = 0", ("H", "E3", "P"),
         "Lemma E3 (the released motion returns to the limit tangentially)",
         "rejected: mu rises (Lemma H)", "split_normal_form"),
    Rule("R28", "consistent step", "a split R5 or R27 offers solves",
         "take it only if the limit's multiplier no longer rises and no piece or gap has zero width", ("H", "V", "E4"),
         "V4 (a transition continues the event only if it restores the event's monitor)",
         "rejected: mu rises (Lemma H)", "split_must_resolve"),
    Rule("R29", "consistent step", "an order-1 arc's multiplier starts to rise where the held set changes in a control "
                                   "that moves the limit's rate (joining or leaving)",
         "offer first the piece leaving just before that moment (a gap to the rise's end, or a trim)", ("U", "P", "J"),
         "Lemma U (riding through violates H; an exit there needs mu = 0)",
         "rejected: mu rises (Lemma H)", "exit_before_saturation"),
    Rule("R30", "consistent step", "a step's solution has junctions out of the structure's order",
         "not accepted: a crossing above locate_tol of T takes a shorter step; a smaller one is re-sorted (E5), at "
         "most twice", ("V",),
         "V1 (acceptance is the monitors; order is one of them)",
         "rejected: junctions out of order", "watch_order"),
    Rule("R31", "consistent step", "an order-1 arc's entry multiplier pi is negative",
         "retire the arc", ("H", "V"),
         "Lemma H (0 <= mu <= pi on the arc: at pi = 0 the arc carries no multiplier, and goes without moving the "
         "motion)",
         "rejected: mu negative (Lemma H)", "retire_negative"),
    Rule("R33", "consistent step", "R5 finds more than one order-1 arc whose multiplier rises",
         "split the arc whose rise is largest relative to its multiplier's largest value on the arc", ("H", "P"),
         "scale invariance (g_c -> k g_c sends mu_c -> mu_c / k); Lemma P (a rise induced at another arc's held-set "
         "change)",
         "rejected: mu rises (Lemma H)", "relative_rise"),
    Rule("R34", "consistent step", "R5 or R27 splits an arc",
         "also offer it seeded by continuity (the first piece keeps the entry jump), with the gap wider by half and "
         "twice the rise's stretch on each side", ("E3",),
         "seed only (Lemma E3's gap contains the window; acceptance judges the result)",
         "rejected: mu rises (Lemma H)", "wide_gaps"),
    Rule("R35", "consistent step", "an order-2 touch point where the limit is convex (g'' > 0)",
         "the touch becomes a short arc about it, its jump the arc's entry jump; offered first when it is violated "
         "beside", ("E",),
         "a touch is a local maximum of g, so g'' <= 0 there with a continuous control; Bonnans & Hermant 2008 (a "
         "touch becomes an arc)",
         "rejected: limit violated off its arcs", "touch_curvature"),
    Rule("R36", "consistent step", "an order-2 arc's multiplier rises (and acceptance at order 2)",
         "split the arc around the rise, the second piece entering with the jump that continues the costate; a rise "
         "from the entry or to the exit trims it", ("H2",),
         "Lemma H2 (on an order-2 arc mu is convex and ends at 0 with slope <= 0, so it does not rise)",
         "rejected: mu negative (Lemma H)", "order2_rise"),
    Rule("R37", "path step", "Newton's first contraction theta from the step's predictor (the chord's first step)",
         "theta > 1/2: end the solve and cut the step to h (1/4 / theta)^(1/p); after a success, the next step is h "
         "(1/4 / theta)^(1/p) (clipped), p = 2 from the secant predictor, 1 without", ("V",),
         "steers only (Deuflhard 2004, adaptive pathfollowing: theta estimates half the Kantorovich quantity omega "
         "||dv0||, which grows like h^p); acceptance is unchanged. Tried: the census page falls from 69 to 67, since "
         "the route's residual is only piecewise smooth (held-set events) and a kink reads as distance",
         "not converged", "contraction_steps"),
    Rule("R41", "exact rejected", "the exact solution converges with junctions of different limits crossed (past the "
                                  "coincidence tolerance)",
         "sort the events by their times and solve the exact problem again from that solution (twice at most)", ("D",),
         "E5 (two limits' junctions cross transversally: the swapped order is the structure beyond the crossing); "
         "acceptance judges the result",
         "rejected: junctions out of order", "exact_reorders"),
    Rule("R43", "junction rows", "a junction of an order-2 arc (where H continuity is the row)",
         "the multiplier rows of Lemma H2: mu(t_out-) = 0 at the exit, mu(t_in+) = pi_2 at the entry", ("H2", "J"),
         "Lemma H2 (both rows are necessary where lambda is continuous at the exit); H continuity is quadratic in the "
         "control's mismatch at a tangential junction (Lemma J), a double root, where these are simple",
         "not converged", "MultiArcShooting.order2_rows_default"),
    Rule("R44", "consistent step", "a crossed pair of events of different limits whose two orders both come out "
                                   "crossed at one step, at a regular point (interior riding controls, B's rank, J "
                                   "nonsingular) with gap rates of opposite signs",
         "turn back on the other order's branch at the last accepted point, follow it backward until the structure "
         "changes, then go on to the target", ("X",),
         "steers only: Lemma X (iii), a fold, where the solution curve continues with the step decreasing; arclength "
         "continuation (Allgower and Georg)",
         "settle failed: structure changes did not settle", "fold_turns"),
    Rule("R45", "route start", "R24 starts the route at a larger secondary weight",
         "lower the weight together with the offsets (the diagonal of the plane), not after them", ("W",),
         "steers only: Lemma W (3), every point of the plane is a real problem of the family",
         "not exact", "weight_path=diagonal"),
    Rule("R46", "step failed", "a path step fails for want of convergence (not a located birth or split)",
         "the next three successful steps grow to at most 0.9 of the failed one, then probe larger again", ("S",),
         "steers only: Lemma S (a controller growing by g and halving fails ln g / ln 2g of its steps where the "
         "largest convergent step is constant)",
         "not converged", "step_memory"),
    Rule("R47", "route failed", "R24's walk of the weight stalls within walk_exact_gap decades of the policy's weight",
         "solve the exact problem from the walk's last solution", ("W",),
         "steers only: Lemma W (1), the exact problem is the same family's; acceptance judges it",
         "not exact", "walk_exact"),
    Rule("R48", "consistent step", "on a leg that moves the weight, the last three path solutions have one structure",
         "predict the next by the quadratic through them, before the secant", ("S", "W"),
         "steers only: Lemma S (a predictor of order p allows steps of (rho / C)^(1/p) under Newton's radius rho), and "
         "W (2) (rho shrinks with the weight)",
         "not converged", "quadratic_predictor"),
    Rule("R54", "settle failed: density negative", "R25 located a split, and the shorter step's end density at the "
                                                   "same time is not smaller by half",
         "locate no more: the density jumps at the base, and R5 splits from there", ("P", "V2"),
         "certified: P (the density jumps where a held-set change sweeps through t*), so V2's continuity of eta(t*) in "
         "s fails there; under continuity the located step's end density is a tenth of the last, under a jump it is "
         "unchanged",
         "settle failed", "density_jumps"),
    Rule("R55", "not converged", "a chord step of a path solve contracts Newton's correction (natural monotonicity) "
                                 "but not the residual's norm",
         "accept it: the chord goes on, where the residual test would backtrack and hand the solve to MINPACK", ("AC",),
         "steers only: Lemma AC (Newton's iterates are affine covariant, the natural norm ||J^-1 R|| is invariant "
         "under a rescaling of the equations and the residual's norm is not; ||R(v1)|| <= cond(J) theta ||R(v0)||); "
         "every solve still ends at the path tolerance in the residual",
         "not converged", "natural_monotonicity"),
    Rule("R61", "not converged", "a path solve of the structure just solved",
         "start the chord from the last solve's Jacobian; the chord's own tests refresh it (a contraction above 1/4, "
         "or none)", ("AC",),
         "steers only: Lemma AC (4), a chord whose Jacobian is off by dJ contracts by about ||J^-1 dJ||, O(omega ds) "
         "along a path, and the natural monotonicity test measures it; every solve still ends at the path tolerance in "
         "the residual",
         "not converged", "carry_jacobian"),
    Rule("R63", "not converged", "the first Newton step of a path solve (fresh Jacobian) contracts by Theta > 12",
         "end the solve there, without backtracking", ("AC",),
         "steers only: Lemma AC (5), a damping lambda passes the restricted monotonicity test only if lambda <= 3/(2h) "
         "with h >= 2 Theta, so none of the chord's dampings (down to 1/16) can; the solve fails as it would have, "
         "without the Jacobians of its backtracking",
         "not converged", "hopeless_newton"),
    Rule("R64", "step accepted: cap", "after two accepted steps of one structure, a limit's margin (its largest g off "
                                      "its arcs, in its scale) is negative and rising",
         "cap the next step to end at the secant's zero of the margin plus half the settle's window (locate_tol); with "
         "R95, the zero of the margin's exact rate at the step's own solution (Lemma MR), with no earlier step needed",
         ("V", "MR"),
         "steers only: Lemma MR (the margin's rate is g_x dx*/ds at its peak, exact) and Lemma V6 (a non-ridden "
         "limit's margin is Lipschitz along the branch and C1 where its peak is unique and nondegenerate, so the "
         "secant's zero is within O(ds^2) of the birth); a wrong prediction fails as the uncapped step would, and the "
         "answers are accepted only by the usual monitors",
         "violation too large", "births_ahead"),
    Rule("R65", "step accepted: size", "the accepted step was cut short for an event (R16's located birth, or R64's "
                                       "cap)",
         "make the next step at least half the step planned before the cut", ("S",),
         "steers only: Lemma S (the cut measures the event's place, not Newton's radius, which the steps before it "
         "measured); a step too long fails and is halved as any other",
         "stalled", "resume_steps"),
    Rule("R66", "structure", "a touch point of a limit lies on an arc of that limit (or at its end)",
         "absorb it into the arc, its jump carried to the entry: pi_1 += nu, and at order 2 pi_2 += nu (t_c - t_in)",
         ("IT", "E4"),
         "certified: Lemma IT (on the arc the touch's two conditions hold identically, so its rows vanish and its time "
         "is free, and the Jacobian is singular; the jump at an interior time is E4's shift of the arc's multiplier, "
         "so the structure without the touch has the same residual, proved at order 1 and sketched at order 2); arcs "
         "ridden from the start keep their touches",
         "not converged", "absorb_touches"),
    Rule("R74", "route start", "the active-set route integrates its path problems",
         "to rtol = atol = 1e-10 instead of the exact problem's 1e-12", ("TB",),
         "certified: Lemma TB (the path's solves stop at 1e-6 and its monitors judge at 1e-6 of a scale; DOP853's "
         "error at 1e-10 stays two orders below both, and the exact solve and its acceptance keep 1e-12)",
         "not exact", "path_rtol=1e-10"),
    Rule("R75", "route start", "a path problem's Jacobian rides an arc (the riding kernels, solved at run time)",
         "take the arc's STM from FNI's decoupled tangent propagator: z integrated alone, and one sixth-order step of "
         "Phi' = (dF_b/dz) Phi per accepted step, at tangent_rtol 1e-4", ("AC", "DT"),
         "certified: Lemma AC 4 (the chord converges with an approximate Jacobian) with Lemma DT's budget (the route "
         "tolerates relative Jacobian errors of 1e-6; the propagator's error on riding arcs is at most 6e-7 at this "
         "tolerance); z, the residuals and the exact solve are unchanged",
         "not converged", "tangent_rtol=1e-4"),
    Rule("R78", "riding", "a boundary arc is ridden with held-set events (R22)",
         "test the held-set guards at 4 points inside each step on the interpolant, as well as at the step's end",
         ("HE",),
         "certified: Lemma HE (a control that reaches its bound and leaves it within one step gives its guard two "
         "roots there, which the step's ends cancel; the held set then stays fixed and the flow leaves the riding law, "
         "so the residual and its Jacobian, which steps more finely, integrate different flows)",
         "limit violated off its arcs", "held_interior=4"),
    Rule("R72", "route start", "the portfolio's routes run in parallel",
         "start four routes at once (the first, second, fifth and sixth) and the rest after 6 s, or when one of the "
         "four ends", ("O4", "O7"),
         "heuristic, from Observations O4 (fewer busy cores run faster) and O7 (each route alone on every case: "
         "simulated schedules)",
         "not exact", "staged_routes"),
    Rule("R50", "consistent step", "an order-2 arc's width, positive at the base, crosses zero in the step",
         "locate the death by the secant in the width and solve the touch just past it, from the solution interpolated "
         "there", ("E''", "Z"),
         "certified: E'' (the width is linear in s near the death, so the secant is exact to O(ds^2)) and Z (at zero "
         "width the arc is the touch with jump pi_1); the touch is accepted only by the usual settle",
         "settle failed", "order2_deaths"),
    Rule("R38", "consistent step", "junctions of different limits cross by less than coincide_tol (1e-8) of T",
         "read them as coincident, in order: no reorder (R30), no re-sorting (retire), and acceptance takes them",
         ("D", "V"),
         "below the junction times' own resolution the two orders give the same motion; symmetry makes such "
         "coincidences exact (Lemma D's genericity does not hold there)",
         "reorder did not settle", "coincident_junctions"),
    Rule("R39", "consistent step", "R30's reorder of two junctions of different limits crosses back (neither a touch)",
         "tie them: the earlier event's own row gives way to its time equal to the next one's (a hair apart), wherever "
         "the two are adjacent", ("K", "D"),
         "unsound as a rule: the row it drops is a necessary condition (Lemma J's tangency, the multiplier's "
         "continuity, or H continuity); only symmetry or Lemma K's corner makes such a coincidence, and it checks for "
         "neither. Kept off; acceptance rejects what it makes",
         "reorder did not settle", "handover_ties"),
    Rule("R32", "exact rejected", "the exact solution is rejected for a violation off the arcs that the route's "
                                  "threshold does not see",
         "bring it in as the route does (birth or widening), settle at the end of the offsets, solve exactly again (as "
         "R21)", ("E", "V"),
         "Lemma E (a birth is a new arc at the peak); V1 (the exact check's violation monitor)",
         "rejected: limit violated off its arcs", "exact_births"),
    Rule("R93", "predict", "a step with no earlier solution of the current structure (it just changed)",
         "predict along the tangent dv/ds = -J^{-1} dR/ds at the last solution, dR/ds exact (R95's: Lemmas WS, OF and "
         "PM)", ("S", "WS", "PM"),
         "the implicit function theorem (Davidenko's equation): the Euler predictor's error is O(h^2), as the "
         "secant's, where the last solution alone is O(h)",
         "not converged", "tangent_predictor"),
    Rule("R94", "consistent step", "a settle reaches one structure (its events in one order) a third time",
         "stop the settle; the step is shortened, as when the structure changes do not settle", ("V",),
         "the settle is deterministic: from a structure it reached before, the same repairs follow, so the rounds left "
         "repeat the cycle (the two orders of crossed junctions, a birth and its merge)",
         "structure changes did not settle", "settle_cycles"),
    Rule("R95", "predict", "a path step on a problem whose running cost is a constant plus w times a cost of its own "
                           "(Lemma WS)",
         "predict from exact tangents dv/ds = -J^{-1} dR/ds at the solutions: the cubic Hermite through the last two "
         "of one structure, the quadratic with one tangent, the Euler step after a change", ("WS", "OF", "PM", "S"),
         "Lemma WS (with the costates and multipliers scaled by 1/w the extremal field is w-free, so dR/dw at a "
         "solution is -(J P v + c)/w, c the constant of H(t_f)'s row: exact, no integration); the offsets move only "
         "the rows holding a limit's value (Lemma OF), so their part is a sparse vector and the boundary kernel's "
         "dR/dp, again with no integration; the Hermite's error is O(h^4), the secant's O(h^2); where Lemma WS does "
         "not apply (a bang-bang problem's smoothing weight, a secondary cost of the states), dR/ds = dR/dp dq/ds from "
         "the exact parameter Jacobian (Lemma PM)",
         "not converged", "exact_tangents"),
    Rule("R96", "path step", "R95 predicts the step (its order p: 4 Hermite, 3 quadratic, 2 Euler)",
         "R37's contraction steps with p = R95's order, down to three halvings of ds_min (not contraction_floor)",
         ("S", "WS"),
         "steers only (Deuflhard 2004: theta estimates half the Kantorovich quantity omega ||dv0||, and ||dv0|| is the "
         "predictor's error, O(h^p)); acceptance is unchanged",
         "not converged", "kantorovich_steps"),
    Rule("R97", "step accepted: cap", "R95's tangent at an accepted solution puts an event inside the next step: two "
                                      "consecutive events meeting, or a limit's margin reaching zero",
         "cap the next step to end just past the first: 1e-6 of T past a meeting, R64's 0.2 locate_tol past a birth",
         ("E5", "V6", "WS"),
         "steers only: an event time is an unknown, so its rate is the tangent's; a margin's rate is the envelope "
         "theorem's along the tangent (Lemma V6's C1 branch); the structure changes at the event instead of after an "
         "overshoot (crossed junctions leave a backward segment whose violations the repairs undo in turn); a wrong "
         "prediction fails as the uncapped step would",
         "structure changes did not settle", "events_ahead"),
    Rule("R98", "consistent step", "a settle's last three rounds alternate two event orders that differ only by "
                                   "adjacent junctions of different limits (neither a touch) trading places",
         "tie each such pair to one instant (R39's rows: the earlier event's own row gives way to its time equal to "
         "the next one's) and solve the structure again; the ties hold for the rest of the solve", ("K", "E5"),
         "each order's solution puts the pair the other way round, so neither order is consistent and the junctions "
         "are one instant (Lemma K's forced hand-over, here for two entries); the repairs of the backward segment "
         "between them (a birth, then the re-sort) otherwise undo each other until the settle's rounds run out; "
         "acceptance judges the result",
         "structure changes did not settle", "cycle_ties"),
    Rule("R99", "path step", "a step's guess converges and the settle rejects the solution as past an event (violation "
                             "too large, junctions crossed)",
         "shorten the step at once, without trying the step's other guesses", ("S",),
         "steers only: the path's solution at the step's end is isolated where J is regular (the implicit function "
         "theorem), so another guess converges to the same solution, with the same verdict, or not at all; each such "
         "guess costs a solve and a settle's sampling",
         "violation too large", "one_converged"),
    Rule("R101", "step accepted: cap", "R95's tangent brings two adjacent junctions of different limits (neither a "
                                       "touch) together within the next step",
         "land on the meeting (Newton on [R; t_b - t_a] in (v, s), exact); there compare the two orders' exact "
         "tangents: the swapped order where its gap opens (Lemma E5), else tie the pair (one instant, R39's rows); the "
         "step ends just past the meeting; a meeting is decided once", ("E5", "WS", "PM"),
         "at a meeting both orders solve (the gap has zero width), and the path's one-sided derivative beyond it is "
         "the order whose linearization is consistent (Jittorntrum, Robinson's strong regularity): the swapped order "
         "if its gap's rate is positive; where neither order's gap opens, each order's solution puts the junctions the "
         "other way, which is one instant; decided by first-order conditions instead of trial and repair, so it cannot "
         "cycle",
         "structure changes did not settle", "degenerate_points"),
    Rule("R102", "solve", "a solve given a neighbour's answer (solve(start=)) that the fixed-structure continuation "
                          "does not reach, the neighbour's limits looser by constants",
         "start the active-set route from the neighbour's answer: its structure, at the offsets that make this problem "
         "the neighbour's (g here - g there), and lower them to zero with every rule of the route", ("C", "D"),
         "the route's offsets are the limits' values: at off0 this problem is the neighbour's exactly, so its answer "
         "solves the route's shooting there, and lowering the offsets is the ordinary route from a better start; every "
         "step is solved and judged as on the route",
         "no exact structure", "neighbour_route"),
    Rule("R103", "exact solve", "the exact answer's only fault is a multiplier rising on an order-1 arc (no violation, "
                                "no control past its bound)",
         "offer that arc's splits (R5, R27's gap, R18's trim) to the exact problem, each solved from the answer and "
         "judged as any other", ("H", "E3"),
         "Lemma H (on an order-1 arc mu is nonincreasing): a rise is a stretch the limit must leave; the split's "
         "answer is accepted only by the usual checks",
         "exact not accepted", "exact_splits"),
    Rule("R100", "neighbour step", "the continuation from a neighbour's answer (solve(start=)) on one arc (single "
                                   "shooting)",
         "predict each step from exact tangents in the parameters, dv/ds = -J^{-1} (dR/dp) dp/ds: the cubic Hermite "
         "through the last two answers and their tangents, Euler from the first; then the secant, then the last answer",
         ("PS", "S"),
         "the implicit function theorem with dR/dp exact: the generated parameter sensitivities (Psi' = A Psi + dF/dp, "
         "the switches' saltation with dS/dp), the boundary kernel's dR/dp and the symbolic start and final time "
         "(Kernels.start_gradients); steers only, every step is solved and the end judged as before",
         "not converged", "neighbour_tangents"),
    Rule("R90", "not converged", "a path solve's chord fails with its residual below path_fallback (1e-2)",
         "Newton with a fresh Jacobian at each iterate and a backtracking line search on ||R||, before MINPACK (which "
         "follows if it fails)", ("AC",),
         "Lemma AC (the chord fails on its carried Jacobian's contraction, not on the guess: a fresh Jacobian restores "
         "Newton's rate inside its radius, and its direction descends ||R||^2, so the line search globalizes it); "
         "MINPACK's Broyden updates of a stiff shooting map take 80 to 240 evaluations for the same solve",
         "not converged", "path_newton"),
    Rule("R91", "candidates", "a bang-bang control's ramps (its stretches strictly between its bounds, not read as "
                              "singular) take more than 5% of the horizon",
         "read the exact candidates once the ramps take at most 30% of it", ("FX",),
         "heuristic: on the nine two-body minimum-fuel raises of the orbit census, 9 of 9 solve in 67 s on average "
         "against 7 of 9 in 83 s (Observation O14); a candidate tried too early costs its exact solve's evaluations",
         "no exact structure", "early_candidates"),
    Rule("R104", "route start", "every solve with path constraints",
         "the barrier route first: the interior-penalty problem delta (off - g)^-2 from loose offsets, tightened to "
         "the true limits, then delta and eps lowered together; the structure read where the margins are small and its "
         "candidates solved exactly; the other routes are its fallback", ("IP",),
         "Lemma IP (Malisani, Chaplais and Petit 2014, Theorem 1: with alpha gamma(alpha) -> oo every finite-cost "
         "trajectory is interior, so no step of the route violates a limit and none needs a structure); heuristic "
         "beyond that: the reading is a guess the exact acceptance judges",
         "no exact structure", "barrier_route"),
    Rule("R105", "evaluation", "a state transition matrix's integration stops with steps below round-off, "
                               "on a problem with kinks of its own (single shooting)",
         "integrate the matrix again at a looser tolerance (1e-9, then 1e-7); the residual stays exact", ("SE",),
         "Lemma SE (at a tangency guard, a shadow's edge, the variational equation's coefficient grows as "
         "|t - t_g|^(-1/2): the matrix is continuous but no step above round-off meets 1e-12, while the flow is "
         "smooth) and inexact Newton (a Jacobian of relative error e moves a step by at most cond(J) e of itself; "
         "the root is the residual's); on the raise's step 2 every such failure passes at 1e-9",
         "free_failed", "SingleShooting.tangency_jacobians"),
    Rule("R9", "evaluation", "a single limit's riding fails before its exit",
         "continue past the edge on the free law", ("K",), "heuristic", "riding_failed",
         "MultiArcShooting.past_edge_default"),
)

BY_NAME = {r.name: r for r in RULES}

#: The rules the censuses turn on, the arm's (``benchmarks/arm_census.py
#: --census-rules``, the page of ``docs/census.md``) and the orbit's
#: (``benchmarks/orbit_census.py``): one configuration of one solver, so a rule is
#: judged on both. Rules not listed keep their defaults.
CENSUS_RULES = ("R1", "R2", "R15", "R16", "R20", "R25", "R26", "R29", "R32", "R41", "R43",
                "R48", "R50", "R54", "R55", "R60", "R61", "R63", "R64", "R65", "R66", "R28",
                "R72", "R74", "R75", "R78", "R90", "R91", "R95")

@dataclass(frozen=True)
class Route:
    """One route of rule R15's portfolio: the settings it changes (None: as the solver has it)."""

    offset_seed: int | None = None
    weight_start: float | None = None
    weight_path: str | None = None

    def applied_to(self, settings: "Settings") -> "Settings":
        """The settings this route runs with.

        Parameters
        ----------
        settings : Settings
            The solver's settings.

        Returns
        -------
        Settings
            A copy with this route's changes.
        """
        return replace(settings, **{f.name: v for f in fields(self) if (v := getattr(self, f.name)) is not None})


#: The portfolio rule R15 turns on: another draw of the offsets and sequential births,
#: and (Rule R24, for a policy with a numeric secondary weight) the first route and these
#: two again, started at 10 w.
DEFAULT_PORTFOLIO = (Route(offset_seed=1), Route(weight_start=10),
                     Route(weight_start=10, offset_seed=1), Route(weight_start=100),
                     Route(weight_start=100, weight_path="diagonal"),
                     Route(weight_start=300, weight_path="diagonal"))


def _shooting_class(switch: str) -> "type[MultiArcShooting] | type[SingleShooting] | None":
    """The shooting class whose default a switch ``Class.attr`` sets, or None (a
    field of the settings)."""
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.single import SingleShooting

    return {"MultiArcShooting": MultiArcShooting, "SingleShooting": SingleShooting}.get(switch.split(".", 1)[0]) \
        if "." in switch else None


def enabled(settings: "Settings") -> dict[str, bool]:
    """Which rules are on in ``settings``: ``{name: bool}``.

    Parameters
    ----------
    settings : Settings
        The solver's settings.

    Returns
    -------
    dict[str, bool]
        Whether each rule is on, by name.
    """
    out = {}
    for r in RULES:
        if r.switch == "always":
            out[r.name] = True
            continue
        name, _, value = r.switch.partition("=")
        cls = _shooting_class(name)
        cur = getattr(cls, name.split(".", 1)[1]) if cls is not None else getattr(settings, name)
        out[r.name] = (str(cur) == value) if value else bool(cur)
    return out


def set_rule(settings: "Settings", name: str, on: bool) -> None:
    """Turn rule ``name`` on or off in ``settings`` (class defaults for the shooting's).

    Parameters
    ----------
    settings : Settings
        The solver's settings.
    name : str
        The rule's name.
    on : bool
        Whether it is to be on.
    """
    if BY_NAME[name].switch == "always":
        if not on:
            raise ValueError(f"rule {name} is part of the generated code and cannot be turned off")
        return
    attr, _, value = BY_NAME[name].switch.partition("=")
    off_values = {"offset_start": "together", "offset_order": "joint", "weight_path": "corner"}
    new = (value if on else off_values.get(attr)) if value else bool(on)
    if attr == "portfolio":
        new = list(DEFAULT_PORTFOLIO) if on else []
    cls = _shooting_class(attr)
    if cls is not None:
        setattr(cls, attr.split(".", 1)[1], new)
    else:
        setattr(settings, attr, new)


def apply(settings: "Settings", names: Sequence[str] = CENSUS_RULES) -> None:
    """Turn on each rule in ``names`` in ``settings`` (the censuses' configuration by
    default).

    Parameters
    ----------
    settings : Settings
        The solver's settings.
    names : Sequence[str], default CENSUS_RULES
        The rules' names.
    """
    for name in names:
        set_rule(settings, name, True)
