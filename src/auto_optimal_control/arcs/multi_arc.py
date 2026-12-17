"""Shooting over a fixed sequence of arcs."""

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs import checks, edges, evaluations, guesses, minpack, newton, solves, unknowns
from auto_optimal_control.arcs.layout import arc_layout
from auto_optimal_control.arcs.records import (
    ArcEntry,
    Evaluation,
    Integrator,
    MemoKey,
    Observer,
    SwitchOptions,
    UnpackedArc,
)
from auto_optimal_control.arcs.structure import ArcStructure, read_structure
from auto_optimal_control.arcs.unknowns import chains_of, unknown_layout

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.kernels.library import Kernels


class MultiArcShooting:
    """Exact extremals with constrained and singular arcs: shooting over a fixed sequence of arcs.

    ``arcs`` lists the special arcs and junctions in time order. Free arcs,
    where no limit is active and every control follows its law, lie between
    them and at both ends. Each entry is one of:

    - ``("boundary", c)``: the extremal rides path constraint ``c`` (``g = 0``),
      for a constraint of order 1 to 3. Unknowns: the entry and exit times
      and the jump multipliers ``pi`` (one per order). Conditions:
      ``N = (g, ..., g^(q-1)) = 0`` at the entry, and ``H`` continuous at both
      junctions. The costates jump by ``-dN/dx^T pi`` at the entry and are
      continuous at the exit (indirect adjoining, Bryson, Denham & Dreyfus
      1963; Maurer 1977).
    - ``("start", c)``: the start is on order-1 limit ``c`` and the motion
      rides it from ``t0``; give an ``("exit", c)`` later, unless it is ridden
      to the end. Unknown: the exit time. There is no entry or jump.
    - ``("touch", c)``: an isolated contact with a constraint of order 2
      or more. Unknowns: the contact time and the jump ``nu`` (``lambda+ =
      lambda- - nu dg/dx``). Conditions: ``g = g' = 0`` there. ``nu >= 0`` is
      necessary for optimality; see :meth:`diagnostics`. With a smooth
      control law an odd-order constraint of order 3 or more has no boundary
      arcs, only touch points (Jacobson, Lele & Speyer 1971).
    - ``("singular", u, before, after)``: switching function ``S`` of the
      bang-bang control ``u`` vanishes on an interval, an order-1 singular
      arc (kernels from ``derive(problem, singular=True)``). ``before`` and
      ``after`` are ``"lower"`` or ``"upper"``: the bound ``u`` holds on the
      free arcs on either side. Unknowns: the entry and exit times.
      Conditions: ``S = S' = 0`` at the entry. The singular control keeps
      them at zero along the arc, and ``H`` is continuous at both junctions
      because ``S = 0`` there, so the exit time is fixed by the conditions
      downstream.
    - ``("singular", u, before, after, "joined")``: a singular arc that
      starts where the boundary arc just before it ends, with no free arc
      between (riding a limit, then singular). Unknown: the exit time.
      Conditions: ``S = S' = 0`` at the junction, which replace the
      boundary arc's ``H`` continuity at its exit (``H`` is linear in ``u``
      and ``S = 0``, so it holds already). ``before`` is still the bound
      held on the last free arc before.
    - ``("switch", u)``: a bang-bang switch of a control that has a
      singular arc. Unknown: the switch time. Condition: ``S = 0`` there.
    - ``("enter", c)`` and ``("exit", c)``: a boundary arc given by its two
      junctions, so that arcs of different limits can overlap or nest:
      ``[("enter", a), ("enter", b), ("exit", a), ("exit", b)]`` rides ``a``,
      then ``a`` and ``b`` together, then ``b``. While several limits are
      ridden the segment follows their set's kernels
      (``derive(problem, simultaneous=...)``; ``kernels.boundary_set``). The
      unknowns are each arc's ``(t_in, t_out, pi)``, in the order the arcs
      are entered. ``("boundary", c)`` is ``("enter", c), ("exit", c)``.

    At the junctions of an order-1 limit, when ``H`` is regular (no
    bang-bang controls) and the free side's controls are strictly inside
    their bounds there, the control and the costates are continuous
    (Jacobson, Lele & Speyer 1971). There ``H`` continuity is replaced by
    conditions with simple roots: ``dg/dt = 0`` just before the entry (the
    arrival is tangential) and ``mu = 0`` at the exit, which gives exact
    junction times where ``H`` continuity converges only linearly.
    ``junctions="hamiltonian"`` keeps ``H`` continuity everywhere.

    ``c`` is a constraint index or name, ``u`` a switching-function index or
    the control's name. ``max_nfev`` caps the right-hand-side evaluations
    of each arc's propagation, so unknowns whose trajectory runs into a
    singularity fail fast (0 for no cap). The unknowns are :class:`SingleShooting`'s,
    followed by each arc's in order. The path constraints are not watched on
    the free arcs (their penalties stay off), so a wrong structure shows up
    as a violation on a free arc, reported by :meth:`diagnostics` and in
    ``max_violation``.

    Bounded controls (:class:`~auto_optimal_control.problem.Box`) are
    supported. On the free arcs they follow their usual law: clipped where
    ``H`` is quadratic in them, bang-bang where it is linear, with the
    switches located (and the STM jumped) as in :class:`SingleShooting`. A
    control with a singular arc in the structure is the exception: on every
    free arc it holds the bound the structure gives it, and its switches are
    the ``"switch"`` entries. Its switching function is not watched there,
    since it touches zero at a singular junction (``S = S' = 0``), where
    event location is ill-conditioned; :meth:`diagnostics` reports whether
    its sign agrees with the bound held.

    On a boundary arc the control is the one that rides the limit, and on a
    singular arc the singular control; either must stay within its bounds,
    and how far it leaves them counts toward ``max_violation`` (see
    :meth:`diagnostics`). Unit-vector control sets are not supported.

    :meth:`from_penalty` builds the structure's initial guess from an
    exterior-penalty solution, and :meth:`from_smoothed` the times of
    singular arcs and switches from a smoothed problem (``eps u^2 / 2``
    added to the running cost) whose control approaches the bang-singular
    one as ``eps`` falls. A bang-bang problem with a path constraint has no
    useful penalty solution: there the penalized optimum rides the limit on
    a singular arc. Smooth it instead, solve that with exact arcs and lower
    ``eps`` by :func:`continuation`. The unknowns of the two problems match,
    so the smoothed ``v`` is a starting point for the bang-bang one.
    """

    #: Junction rows of order-1 arcs from the limit's rate (Lemma J): ``dg/dt = 0``
    #: under the arriving control at an entry and the departing control at an exit.
    rate_junctions_default = True
    junction_rows_default = "lemma J"
    #: Rule R43: an order-2 arc's junctions take Lemma H2's multiplier rows, simple
    #: roots, in place of H continuity (a double root at a tangential junction).
    order2_rows_default = False
    #: Touch points of order-1 limits, at the edge of the holdable set (Lemma L).
    order1_touches_default = False         # Lemma L: degenerate at the corner (see the note)
    #: Past the edge of the holdable set, continue an exit-bound arc on the free law
    #: (rule R9 of docs/notes/structure_certificates.md).
    past_edge_default = False
    #: A segment whose end comes before its start is integrated backward, so the
    #: residual is smooth across an arc's zero width (rule R10; Lemma E, step 1).
    backward_default = True
    #: Where riding backward fails, continue the negative-width arc on the free law
    #: (rule R10b): continuous, so Newton can step back.
    backward_fallback_default = False      # rule R10b: tried, no gain (see the note)
    #: On a boundary arc ridden at run time, stop the step where the riding's held set
    #: changes (an event per control) rather than step across the kink in the flow.
    #: The flow is continuous there, so the STM carries straight through.
    held_events_default = True
    #: Rule R78 (Lemma HE): test the held-set guards at this many points inside each
    #: step, on the interpolant, as well as at its end. A control that reaches its bound
    #: and leaves it within one step has two roots there, which the ends cancel; the
    #: held set then stays fixed and the flow leaves the riding law. 0: the ends only.
    held_interior = 0
    #: Free arcs of integrator chains in closed form, with an exact STM, where the
    #: problem is certified for it (rule R23, Lemma T; ``closed_form.py``).
    closed_free_default = True

    # SingleShooting's tunables, set per instance by the solver (see SingleShooting).
    jacobian_rtol: float | None = None
    tangent_rtol: float | None = None
    tangent_junctions = False
    fast_residuals = False
    chord_updates: str | None = None
    theta_abort: float | None = None
    natural_monotonicity = False
    observer: Observer | None = None

    #: Rule R60 (Lemma T''): boundary arcs whose limits all bound one chain state each
    #: are integrated in closed form (needs the closed-form free arcs, R23).
    pinned_riding = False
    #: The last evaluation without a Jacobian, and what it depended on.
    last_evaluation: tuple[MemoKey, Evaluation] | None = None

    # The methods, by topic: each module's functions take the shooting problem first.
    # (Those shared with SingleShooting:)
    pack = unknowns.pack
    unpack = unknowns.unpack
    with_params = unknowns.with_params
    solve_chord = newton.solve_chord
    solve_newton = newton.solve_newton
    solve_line_newton = newton.solve_line_newton
    multistart = minpack.multistart
    count_failure = evaluations.count_failure
    safe_evaluation = evaluations.safe_evaluation
    try_evaluation = evaluations.try_evaluation
    safe_residual = evaluations.safe_residual
    chord_result = evaluations.chord_result
    failed_start = evaluations.failed_start
    # The system and its solves.
    evaluate = solves.evaluate
    linearize = solves.linearize
    recent_segments = solves.recent_segments
    residual = solves.residual
    residual_jacobian = solves.residual_jacobian
    __call__ = solves.residual_jacobian
    parameter_jacobian = solves.parameter_jacobian
    solve = solves.solve_structure_rows
    solve_damped = solves.solve_damped
    # Starting points.
    from_penalty = classmethod(guesses.from_penalty)
    from_smoothed = classmethod(guesses.from_smoothed)
    guess_multipliers = solves.guess_multipliers
    with_nodes = solves.with_nodes
    pull_in_exits = edges.pull_in_exits
    # Results and checks.
    cost = solves.cost
    memo_key = solves.memo_key
    memoized = solves.memoized
    trajectory = checks.trajectory
    constraint_violation = checks.constraint_violation
    max_violation = checks.max_violation
    diagnostics = checks.diagnostics

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike = (),
        arcs: Sequence[ArcEntry] = (),
        *,
        x0: ArrayLike | None = None,
        method: "MethodName" = "DOP853",
        rtol: float = 1e-12,
        atol: float = 1e-12,
        max_nfev: int = 200000,
        junctions: str = "auto",
        open_end: bool = False,
        nodes: int = 1,
        order1_touches: bool | None = None,
    ) -> None:
        self.kernels = kernels
        self.failures: dict[str, int] = {}     # failed evaluations by class (ShootingError.failure)
        u = unknown_layout(kernels, params, x0)
        self.params, self.t0, self.fixed_tf, self.x0 = u.params, u.t0, u.fixed_tf, u.x0
        self.x0_given, self.free_states, self.n_free = u.x0_given, u.free_states, len(u.free_states)
        self.residual_rows = u.rows
        if order1_touches is None:
            order1_touches = MultiArcShooting.order1_touches_default
        self.nodes = int(nodes)
        if junctions not in ("auto", "hamiltonian"):
            raise ValueError("junctions must be 'auto' or 'hamiltonian'")
        self.junctions = junctions
        self.rate_junctions = MultiArcShooting.rate_junctions_default
        #: R7's rows (for experiments): "lemma J" (rate rows at the corner, multiplier
        #: rows elsewhere), "corner" (rate rows at the corner, the regular rows or H
        #: continuity elsewhere) or "rate" (rate rows at every order-1 junction).
        self.junction_rows = MultiArcShooting.junction_rows_default
        self.order2_rows = MultiArcShooting.order2_rows_default
        self.past_edge = MultiArcShooting.past_edge_default
        self.backward_segments = MultiArcShooting.backward_default
        self.backward_fallback = MultiArcShooting.backward_fallback_default
        self.held_events = MultiArcShooting.held_events_default
        self.closed_free = MultiArcShooting.closed_free_default
        self.chains = chains_of(kernels) if self.closed_free else None
        self.entries = tuple(arcs)
        #: Where each arc's unknowns are, after the base unknowns, and the nodes' after them.
        self.layout = arc_layout(
            read_structure(kernels, arcs, open_end=open_end, order1_touches=order1_touches),
            u.n_unknowns, kernels.N_STATES, self.nodes)
        self.n_base, self.n_unknowns = u.n_unknowns, self.layout.n_unknowns
        self.options = Integrator(rtol=rtol, atol=atol, method=method)
        self.switches = SwitchOptions()      # the arcs are given: the kernels' defaults
        self.max_nfev = int(max_nfev)
        #: A cap of its own on a boundary arc's right-hand-side evaluations (None: as
        #: ``max_nfev``). A riding that cannot hold its limits runs away with ever shorter
        #: steps, and only the cap ends it.
        self.boundary_max_nfev: int | None = None
        #: The same with the STM (None: as ``boundary_max_nfev``). Integrating the STM is
        #: the dear part, and its steps are those of the motion.
        self.boundary_stm_max_nfev: int | None = None
        #: Events whose time row is a tie to the next event instead (rule R39): indices
        #: into :attr:`events`. Two limits that hand over at one instant (one leaves
        #: where the other enters) share their junction; the tied event's own row
        #: (rate, multiplier or H continuity) gives way to ``t_next - t = tie_gap * T``.
        self.tied: set[int] = set()
        self.tie_gap = 1e-12

    def __repr__(self) -> str:
        k = self.kernels

        def name(kind: str, c: int) -> str:
            if kind in ("boundary", "touch"):
                return k.CONSTRAINT_NAMES[c]
            return k.system.switching_functions[c].control.name

        arcs = ", ".join(f"{kind.replace('_', ' ')} {name(kind, c)}"
                         for kind, c, _ in self.arcs)
        return (f"<MultiArcShooting {k.module.__name__}: [{arcs}], "
                f"{self.n_unknowns} unknowns, params={self.params.tolist()}>")

    # -- the structure ------------------------------------------------------

    @property
    def structure(self) -> ArcStructure:
        """The arcs and their events."""
        return self.layout.structure

    @property
    def arcs(self) -> list[tuple[str, int, int]]:
        """Per arc, its kind, its limit or switching function, and the limit's order."""
        return self.layout.structure.arcs

    @property
    def events(self) -> list[tuple[str, int]]:
        """The junctions in time order, each ``(kind, arc index)``."""
        return self.layout.structure.events

    def pack_arcs(self, base: ArrayLike, arc_values: Sequence[ArrayLike]) -> NDArray[np.float64]:
        """``v`` (without nodes) from the base unknowns and each arc's values (:meth:`.ArcLayout.pack_arcs`).

        Parameters
        ----------
        base : ArrayLike
            The unknowns without arcs.
        arc_values : Sequence[ArrayLike]
            The values of each arc, in the structure's order.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        return self.layout.pack_arcs(base, arc_values)

    def unpack_arcs(self, v: ArrayLike) -> list[UnpackedArc]:
        """Each arc's values in ``v`` (:meth:`.ArcLayout.unpack_arcs`).

        Parameters
        ----------
        v : ArrayLike
            The unknowns.

        Returns
        -------
        list[UnpackedArc]
            The values, in the structure's order.
        """
        return self.layout.unpack_arcs(v, self.t0)

    def event_times(self, v: NDArray[np.float64]) -> list[float]:
        """The junction times in ``v``, in the order of :attr:`events`.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.

        Returns
        -------
        list[float]
            The times.
        """
        return self.layout.event_times(v)

    def in_order(self, v: NDArray[np.float64], tol: float = 0.0) -> bool:
        """Whether ``v``'s junctions come in the order of the structure (with
        :attr:`backward_segments` the residual is defined either way), up to ``tol``
        of ``T``: junctions closer than that are coincident, in either order.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.
        tol : float, default 0.0
            How far, as a part of the duration, two junctions may cross.

        Returns
        -------
        bool
            Whether they do.
        """
        tf = self.unpack(v)[3]
        slack = tol * (tf - self.t0)
        return all(b >= a - slack for a, b in pairwise([self.t0, *self.event_times(v), tf]))
