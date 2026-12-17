"""The active-set route: limits tightened one event at a time, with exact arcs."""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import exact_tries, settling, stepping
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import RouteState
from auto_optimal_control.route.results import Solved, Step

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy


class ActiveSetRun:
    """One run of the active-set route: its state, its budget and what it has tried.

    The route starts from the unconstrained regularized solution, tightens every limit from
    just above that solution to its true value, bringing in arcs as limits come into play,
    then lowers ``eps`` with the structure following, trying the exact problem at each step.

    Each limit has its own offset, so the offsets form a vector annealed to zero. They first
    fall together; when that stalls, typically because several limits come into play at once,
    each moves on alone, which separates the events. When none can move, the route returns to
    the last change of structure and rules out the structure chosen there.

    Parameters
    ----------
    homotopy : Homotopy
        The solver whose problem, kernels and rules the run uses.
    sol : ShootingSolution
        The unconstrained regularized solution.
    eps0 : float or None
        The smoothing weight of ``sol`` (None without bang-bang controls).
    s_max : float
        How many decades ``eps`` may fall.
    steps : list of Step
        The solve's log, which the run appends to.
    tol : float
        Tolerance of the exact solves.
    max_solves : int
        Path solves the run may make.
    """

    def __init__(
        self,
        homotopy: "Homotopy",
        sol: "ShootingSolution",
        eps0: float | None,
        s_max: float,
        steps: list[Step],
        tol: float,
        max_solves: int,
    ) -> None:
        h = homotopy
        self.homotopy = homotopy
        self.s_max, self.steps, self.tol, self.max_solves = s_max, steps, tol, max_solves
        #: Exact solutions accepted.
        self.found: list[Solved] = []
        self.deadline = time.perf_counter() + h.active_set_seconds
        #: Structures ruled out by backing up, and the state and structure before each change.
        self.banned: set[tuple[ArcEntry, ...]] = set()
        self.checkpoints: list[tuple[RouteState, tuple[ArcEntry, ...]]] = []
        self.ended: set[tuple[ArcEntry, ...]] = set()
        #: How often each split structure was tried (at most 3 times).
        self.tried_splits: dict[tuple[ArcEntry, ...], int] = {}

        le_start = float(np.log10(eps0)) if h.bang_bang else 0.0
        self.le_target: float | None = None
        if h._weight_route():
            le_start = self.le_target = float(np.log10(h.weight_value))
            factor = float(h.weight_start) if h.weight_start else 1.0
            if factor != 1.0:
                # Rule R24: the unconstrained solution at the larger weight, by Newton
                # along log w from the one at its value (no arcs: a smooth path).
                moved = h._weight_moved(sol, self.le_target, self.le_target + float(np.log10(factor)))
                if moved is not None:
                    h.diagnostics.fired("R24")
                    sol, le_start = moved
        shoot = h._smoothed([], h._eps_at(le_start) if not h.bang_bang else eps0,
                            np.zeros(h.nc))
        (_, g, _), = h._free_samples(shoot, sol.v)
        # Violations are measured against how much each limit's g moves along the
        # unconstrained solution, or, when it hardly moves there (a joint the motion
        # barely uses), how far that solution is from the limit.
        self.scale = np.maximum(np.maximum(g.max(axis=0) - g.min(axis=0), np.abs(g.max(axis=0))), 1e-12)
        h._route_scale = self.scale
        off0 = np.maximum(g.max(axis=0), 0.0) + 1e-3 * self.scale
        if h.offset_start == "staggered":
            # Rule R1 (docs/notes/structure_certificates.md, Lemmas C and D): offsets that
            # all start just above their peaks bring every limit in at once; a random head
            # start per limit separates the births, with probability one.
            peaks = np.maximum(g.max(axis=0), 0.0)
            draw = np.random.default_rng(h.offset_seed).uniform(0.5, 1.5, h.nc)
            off0 = peaks * (1.0 + draw) + 1e-3 * self.scale
        self.peaks0 = g.max(axis=0)
        v_start = sol.v
        if h._route_start is not None:
            # Rule R102: the route from a neighbour's answer, at the offsets that make this
            # problem the neighbour's (its structure, its solution polished there).
            got = h._neighbour_state(h._route_start, le_start, self.scale)
            if got is not None:
                shoot, v_start, off0 = got
                h.diagnostics.fired("R102")
                h._say(f"  R102: the route starts from the neighbour's answer, offsets "
                       f"up to {float(np.max(off0 / self.scale)):.3g} of their scales")
        self.state = RouteState(shoot, v_start, le_start, off0.copy())
        self.log_eps_min = self.state.le - self.s_max
        self.state.progress_at = time.perf_counter()

        # The path only has to be followed closely, not solved to the last digit:
        # at an order-1 entry with a smooth control H continuity has a double
        # root, and Newton converges only linearly there. The exact jumps use ``tol``.
        self.path_tol = max(self.tol, 1e-6)
        self.offsets0 = off0

    def run(self) -> "tuple[float, MultiArcShooting | SingleShooting, ShootingSolution] | None":
        """Follow the route to the exact problem.

        Returns
        -------
        tuple or None
            The cost, the exact shooting and its solution, or None if the route failed.
        """
        h = self.homotopy
        h._say(f"active set: tightening the limits from offsets {np.round(self.offsets0, 6)}")
        if not self.anneal():
            h._say("active set: tightening stalled")
            return None
        if self.le_target is not None and self.state.le != self.le_target:
            # Rule R24: the limits are in at the larger weight; walk it down to its value
            # with the structure following, and solve the exact problem there.
            h._say(f"active set: secondary weight from {10.0 ** self.state.le:.3g} "
                   f"to {h.weight_value:.3g}")
            if not self.advance(self.le_target, np.zeros(h.nc), ds_min=1e-4):
                gap = self.state.le - self.le_target
                if not (getattr(h, "walk_exact", False) and gap < h.walk_exact_gap):
                    h._say("active set: lowering the secondary weight stalled")
                    return None
                # Rule R47 (Lemma W (1)): the walk stalled close to the policy's weight;
                # the exact problem there is the same family's, so its Newton solve is
                # tried from the walk's last solution, and acceptance judges it.
                h.diagnostics.fired("R47")
                h._say(f"active set: the walk stalled {gap:.2f} decades above the weight; "
                       f"the exact solve from there")
            self.state.le = self.le_target
        if self.try_exact():
            return self.found[0]
        converted = h._end_structure(self.state.shoot, self.state.v)
        if converted is not None:
            try:
                sh, r = self.solve_structure(*converted, self.state.v[:self.state.shoot.n_base], self.state.le,
                                            self.state.off)
            except FAILURES as exc:
                h._detail(f"  arcs run out to the ends: {exc}")
            else:
                h._detail(f"  arcs run out to the ends: residual {r.residual_norm:.1e}")
                if r.success:
                    self.state.shoot, self.state.v = sh, r.v
                    if self.try_exact():
                        return self.found[0]
        if not h.bang_bang:
            return None
        if self.advance(self.log_eps_min, np.zeros(h.nc), on_step=self.try_exact) and self.found:
            return self.found[0]
        return self.found[0] if self.found else None

    def key(
        self,
        arcs: Sequence[tuple[str, int]], values: Sequence[Sequence[float | NDArray[np.float64]]],
    ) -> tuple[ArcEntry, ...]:
        """What identifies a structure: its entries, with the limits by name.

        Parameters
        ----------
        arcs : Sequence[tuple[str, int]]
            The structure's arcs.
        values : Sequence[Sequence[float | NDArray[np.float64]]]
            The values of each arc.

        Returns
        -------
        tuple[ArcEntry, ...]
            The entries.
        """
        h = self.homotopy
        return tuple(h._mas_entries(arcs, values, True)[0])

    def stalled(self) -> bool:
        """Rule R15: no new low of the offsets for ``stall_seconds`` (with a portfolio,
        the next route gets the time that is left).

        Returns
        -------
        bool
            Whether it has stalled.
        """
        h = self.homotopy
        if not h.portfolio or self.state.best_tight <= 1e-12:
            return False               # one route, or offsets at zero: the last phase
        return time.perf_counter() - self.state.progress_at > h.stall_seconds

    def out_of_budget(self) -> bool:
        """Whether the run has used its solves or its time, or has stalled.

        Returns
        -------
        bool
            Whether it has.
        """
        return self.state.solves > self.max_solves or time.perf_counter() > self.deadline or self.stalled()

    def solve_structure(
        self,
        arcs: Sequence[tuple[str, int]],
        values: Sequence[Sequence[float | NDArray[np.float64]]],
        base: NDArray[np.float64],
        le: float,
        off: NDArray[np.float64],
    ) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution]":
        """Solve a structure at a point of the route, to the route's tolerance.

        Parameters
        ----------
        arcs : Sequence[tuple[str, int]]
            The structure's arcs.
        values : Sequence[Sequence[float | NDArray[np.float64]]]
            The values of each arc.
        base : NDArray[np.float64]
            The unknowns without arcs.
        le : float
            Log10 of the weight the route moves.
        off : NDArray[np.float64]
            Offset of each limit.

        Returns
        -------
        tuple[MultiArcShooting | SingleShooting, ShootingSolution]
            The shooting problem and the result.
        """
        h = self.homotopy
        sh_, r_ = h._solve_structure(arcs, values, base, le, off, self.path_tol, self.state)
        if getattr(h, "degenerate_points", False) and getattr(r_, "success", False):
            h._crossing_evidence(sh_, r_.v)       # Rule R101
        return sh_, r_

    def anneal(self) -> bool:
        """The vector of offsets to zero: together, then one by one, then back up.

        Returns
        -------
        bool
            Whether the offsets reached zero.
        """
        h = self.homotopy
        backtracks = 0
        if h.offset_order == "sequential":
            # Rule R13: the limits come in one at a time, the one the free motion
            # breaks most first. A limit that slows the motion is then tight before
            # the ones whose holdable set shrinks with speed are born (Lemma I'), so
            # their births happen off the edge, as on the true path.
            excess = np.maximum(self.peaks0, 0.0) / self.scale
            for c in np.argsort(-excess):
                if excess[c] <= 0 or self.out_of_budget():
                    continue
                target = self.state.off.copy()
                target[c] = 0.0
                h.diagnostics.fired("R13")
                self.advance(self.state.le, target, ds_min=1e-4)
        while True:
            # Rule R45: with a larger starting weight (R24), the weight comes down
            # together with the offsets, on the diagonal of the (log w, offsets)
            # plane, instead of after them (each point a real problem: Lemma W).
            le_leg = (self.le_target if getattr(h, "weight_path", "corner") == "diagonal"
                      and self.le_target is not None else self.state.le)
            if self.advance(le_leg, np.zeros(h.nc)):
                return True
            if self.out_of_budget():
                return False
            before = self.state.off.copy()
            order = np.argsort(-before / self.scale)
            for c in order:
                if before[c] <= 0 or self.out_of_budget():
                    continue
                target = self.state.off.copy()
                target[c] = 0.0
                self.advance(self.state.le, target, ds_min=1e-3)
            moved = np.max(np.abs(self.state.off - before) / self.scale)
            if moved > 1e-3:
                h._detail(f"    offsets moved one by one, by up to {moved:.1e} of their scale")
                continue
            if not self.checkpoints or backtracks >= h.active_set_backtracks or self.out_of_budget():
                return False
            saved, structure = self.checkpoints.pop()
            self.banned.add(structure)
            backtracks += 1
            self.state.restore(saved)
            h._detail(f"    backing up: ruling out {structure}")

    settle = settling.settle
    advance = stepping.advance
    try_exact = exact_tries.try_exact
    split_exact = exact_tries.split_exact
