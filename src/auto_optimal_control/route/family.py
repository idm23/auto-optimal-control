"""The versions of one problem that a solve moves between, and their compiled kernels."""

from collections.abc import Callable
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.unknowns import chains_of
from auto_optimal_control.build import build_kernels
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import Box
from auto_optimal_control.route.constants import FIRST_EPS_FRACTION
from auto_optimal_control.route.regularization import barrier, exact, regularize, weighted
from auto_optimal_control.route.results import EndFn
from auto_optimal_control.symbolic.control_laws import bang_bang_controls
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.policy import Analysis, Lexicographic, SecondaryCost
    from auto_optimal_control.problem import OptimalControlProblem
    from auto_optimal_control.symbolic.certificates import Certificates


class ProblemFamily:
    """The regularized, exact and barrier versions of a problem.

    Everything here depends on the problem alone, not on its parameters' values or on the
    solver's settings, so it is built once and serves every solve. The regularized kernels
    are built at once, the others on first use.

    Parameters
    ----------
    stated : OptimalControlProblem
        The problem as the user stated it.
    problem : OptimalControlProblem
        The problem with the policy applied: the one solved.
    policy : Lexicographic, SecondaryCost or None
        The resolved policy.
    analysis : Analysis
        What :func:`~auto_optimal_control.policy.analyze` found in ``stated``.
    cache_dir : Path or None
        Where the compiled kernels are kept.
    outline_above : int
        Path constraints with more operations than this are solved at run time.
    """

    def __init__(
        self,
        stated: "OptimalControlProblem",
        problem: "OptimalControlProblem",
        policy: "Lexicographic | SecondaryCost | None",
        analysis: "Analysis",
        cache_dir: "Path | None",
        outline_above: int,
    ) -> None:
        self.problem = problem
        self.analysis = analysis
        self.cache_dir = cache_dir
        self.outline_above = outline_above
        self.bang_bang = bang_bang_controls(problem)
        #: Number of path constraints.
        self.nc = len(problem.path_constraints)
        #: The problem the kernels are built for, with a numeric secondary weight (its
        #: symbol and value, None without one) as a parameter.
        self.source, self.weight_symbol, self.weight_value = weighted(stated, problem, policy, analysis)
        #: Lemma WS: the running cost is L0 + w L1 with L0 free of the states and the controls (and w nowhere else), so
        #: with the costates and multipliers scaled by 1/w the extremal field does not depend on w (rule R95's exact
        #: tangent in w).
        primary = sp.sympify(stated.running_cost)
        self.weight_scales = (self.weight_symbol is not None and not self.bang_bang
                              and not primary.free_symbols & (set(stated.states) | set(stated.controls)))
        self.regularized = regularize(self.source, self.bang_bang)[0]
        # Limits ridden at run time have no penalty route, whose tapes would take most of the compile.
        #: The regularized problem's kernels.
        self.kr = build_kernels(
            derive(self.regularized, penalties_when_riding=False, outline_above=outline_above), cache_dir=cache_dir)
        #: The terminal cost as a function of the time, the states and the parameters.
        self.terminal_cost: Callable[..., float] = sp.lambdify(
            (problem.time, problem.states, problem.params), problem.terminal_cost, "numpy")

    def prepare(self) -> None:
        """Do the symbolic work that depends on the problem alone, so that the first solve
        does not pay for it: the ends' functions, and rule R23's closed-form certificate of
        the free arcs (Lemma T)."""
        _ = self.ends
        if MultiArcShooting.closed_free_default:
            chains_of(self.kr)

    @cached_property
    def exact_kernels(self) -> "Kernels":
        """Kernels of the exact problem: singular arcs derived when there are bang-bang
        controls; otherwise the regularized kernels (at ``rho = 0`` they are the exact ones)."""
        if not self.bang_bang:
            return self.kr
        return build_kernels(derive(exact(self.problem), singular=True, outline_above=self.outline_above),
                             cache_dir=self.cache_dir)

    @cached_property
    def barrier_kernels(self) -> "Kernels":
        """Kernels of the barrier problem (:func:`~auto_optimal_control.route.regularization.barrier`),
        for the barrier route (rule R104)."""
        problem = barrier(self.source, self.bang_bang)[0]
        return build_kernels(derive(problem, penalties_when_riding=False, outline_above=self.outline_above),
                             cache_dir=self.cache_dir)

    @cached_property
    def certificates(self) -> "Certificates":
        """The certificates of the problem solved (:func:`~auto_optimal_control.symbolic.certificates.certify`)."""
        from auto_optimal_control.symbolic.certificates import certify
        return certify(self.problem)

    @cached_property
    def ends(self) -> tuple[EndFn | None, EndFn | None]:
        """The fixed initial and final states as functions of the parameters, each None where
        an end is not fixed in every state, or both None if some limit depends on time."""
        problem = self.problem
        t, x, p = problem.time, problem.states, problem.params
        if any(t in c.expr.free_symbols for c in problem.path_constraints):
            return None, None
        final = {}
        for psi in problem.terminal_constraints:
            involved = [s for s in x if s in psi.free_symbols]
            if len(involved) == 1 and sp.diff(psi, involved[0]) == 1:
                final[involved[0]] = involved[0] - psi
        at_end = None
        if len(final) == len(x) and not any(t in e.free_symbols for e in final.values()):
            at_end = sp.lambdify([p], [final[s] for s in x], "numpy")
        start = None
        if len(problem.initial_state) == len(x):
            start = sp.lambdify([p], [problem.initial_state[s] for s in x], "numpy")
        return start, at_end

    @property
    def weight_route(self) -> bool:
        """Whether rule R24 applies: a numeric secondary weight and no bang-bang smoothing (with
        smoothing the route walks eps, and a weight route would repeat the first)."""
        return self.weight_symbol is not None and not self.bang_bang

    def regularized_params(
        self,
        params: NDArray[np.float64],
        eps: float | None,
        rho: NDArray[np.float64],
        off: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """The regularized problem's parameter vector at smoothing ``eps``, penalty
        weights ``rho`` and limit offsets ``off`` (default zero: the exact limits).

        Parameters
        ----------
        params : NDArray[np.float64]
            The problem's own parameters.
        eps : float | None
            The smoothing weight, ``None`` without one.
        rho : NDArray[np.float64]
            The penalty weights.
        off : NDArray[np.float64] | None, default None
            The limits' offsets.

        Returns
        -------
        NDArray[np.float64]
            The parameter values.
        """
        p = list(params)
        if self.weight_symbol is not None:
            # On a problem without bang-bang controls ``eps`` is the secondary weight
            # (rule R24); None is its value.
            p.append(self.weight_value if self.bang_bang or eps is None else eps)
        if self.bang_bang:
            p.append(eps)
        off = np.zeros(self.nc) if off is None else off
        return np.array(p + list(rho) + list(off), dtype=float)

    def exact_params(self, params: NDArray[np.float64]) -> NDArray[np.float64]:
        """The parameter vector of :attr:`exact_kernels`.

        Parameters
        ----------
        params : NDArray[np.float64]
            The problem's own parameters.

        Returns
        -------
        NDArray[np.float64]
            The parameter values.
        """
        if self.bang_bang:
            return params.copy()
        return self.regularized_params(params, None, np.zeros(self.nc))

    def eps_at(self, le: float) -> np.float64 | None:
        """The ``eps`` argument of :meth:`regularized_params` at route coordinate ``le``:
        the smoothing weight, the secondary weight while rule R24 has it away from its
        value, else None.

        Parameters
        ----------
        le : float
            Log10 of the weight the route moves.

        Returns
        -------
        np.float64 | None
            The weight, or ``None``.
        """
        if self.bang_bang:
            return 10.0 ** le
        if self.weight_symbol is not None and abs(le - np.log10(self.weight_value)) > 1e-12:
            return 10.0 ** le
        return None

    def first_eps(self, params: ArrayLike) -> float:
        """The first smoothing weight: 1, or less where a bang-bang control's own cost asks.

        A control ``u`` in ``[lo, hi]`` whose running cost has a term ``a u`` is, with
        the costates at zero, held at ``mid - a half^2 / eps`` by the smoothing
        (:func:`regularize`). Far above ``|a| half`` that is ``mid`` whatever the
        costates, so the regularized problem barely sees its cost: when holding ``u``
        at ``mid`` already meets the ends, the costates shrink to zero and the
        extremal is degenerate. The continuation stalled there for every
        minimum-fuel transfer of the orbit census whose time to spare let a
        constant throttle reach the target (Observation O14). From
        ``FIRST_EPS_FRACTION |a| half``, ``u`` at zero costates is past its bound and
        the ends must be met through the costates. ``a`` is taken at the parameters
        and the initial state; a control without such a term leaves 1.

        Parameters
        ----------
        params : ArrayLike
            Parameter values.

        Returns
        -------
        float
            The weight.
        """
        cost = self.problem.running_cost
        values: dict[sp.Basic, sp.Basic | complex] = {
            s: float(x) for s, x in zip(self.problem.params, np.asarray(params, dtype=float).reshape(-1), strict=True)}
        values.update({s: substitute(sp.sympify(e), values)
                       for s, e in self.problem.initial_state.items()})
        values[self.problem.time] = substitute(sp.sympify(self.problem.initial_time), values)
        boxes = {cs.control: cs for cs in self.problem.control_sets if isinstance(cs, Box)}
        eps = 1.0
        for u in self.bang_bang:
            a = sp.diff(cost, u)
            if a == 0 or u in a.free_symbols:
                continue
            half = (boxes[u].upper - boxes[u].lower) / 2
            try:
                scale = abs(float(substitute(a * half, values)))
            except (TypeError, ValueError):
                continue
            if np.isfinite(scale) and scale > 0:
                eps = min(eps, FIRST_EPS_FRACTION * scale)
        return eps
