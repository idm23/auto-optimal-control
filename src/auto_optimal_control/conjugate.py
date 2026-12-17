"""Conjugate times: the second-order check of an extremal, from the STM the solver has.

An extremal satisfies the first-order conditions (Pontryagin's principle); whether it is
a local minimum is the second-order question. For a regular extremal (``H`` strictly
convex in the controls along it, no switches) with fixed ``t_f``, the answer is the
Jacobi condition: follow the Jacobi fields, the solutions of the variational equation

    d(dz)/dt = (dF/dz) dz,         dz = (dx, dlambda),

that start with ``dx(t_0) = 0`` on the fixed initial states (the free ones move, with
``dlambda = 0``: their natural condition ``lambda = 0`` holds along the variation). Their
``dx`` parts are the columns of ``X(t) = dx(t) / d(lambda_0, x0_free)``, the state rows
of the STM times the initial Lagrangian subspace. A time ``t_c`` where ``det X(t_c) = 0``
is *conjugate* to ``t_0``: a family of extremals from the same start refocuses on
``x(t_c)``. With the final state fixed, an extremal with a conjugate time inside
``(t_0, t_f)`` is not a local minimum, and one with none (and the strengthened Legendre
condition) is a strong local minimum (Bonnard, Caillau & Trelat 2007; Agrachev &
Sachkov 2004, ch. 21). With a free or partly free final state the test at ``t_f`` uses
the terminal manifold instead (a focal point); :func:`conjugate_times` reports the
fixed-endpoint conjugate times, which a minimum must still not have inside ``(t_0, t_f)``
when the final state is fixed, and which is a necessary condition only otherwise.

``X(t)`` comes from the STM the shooting already integrates: chained over a grid,
``Phi(t_k, t_0) = Phi(t_k, t_{k-1}) Phi(t_{k-1}, t_0)``. A sign change of ``det X``
between two grid times brackets a conjugate time, which the secant on ``det X`` refines.
This is the check of the Kupka notebooks of control-toolbox (``jacobi_flow`` by forward
differentiation of the flow), with the exact STM in place of the dual numbers.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import root_scalar

from auto_optimal_control.kernels.kernel_types import ArcFailure, FreePropagationResult

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.single import SingleShooting


@dataclass(frozen=True, eq=False)
class ConjugateTimes:
    """What :func:`conjugate_times` found where the test applies.

    ``times`` are the conjugate times found in ``(t_0, t_f]``, each to 1e-12 (Brent's
    method on ``det X`` between the grid times that bracket it); ``det`` samples
    ``det X(t)``, normalized by the product of its columns' norms, on the grid ``t``.
    ``fixed_final_state``: with a fixed final state, any time in ``times`` means the
    extremal is not a local minimum.
    """

    times: tuple[float, ...]
    t: NDArray[np.float64]
    det: NDArray[np.float64]
    fixed_final_state: bool

    @property
    def inside(self) -> tuple[float, ...]:
        """The conjugate times strictly inside ``(t_0, t_f)``."""
        tf = self.t[-1]
        return tuple(s for s in self.times if s < tf - 1e-9 * max(1.0, abs(tf)))

    @property
    def local_minimum_refuted(self) -> bool:
        """True when a conjugate time inside ``(t_0, t_f)`` refutes a local minimum."""
        return bool(self.fixed_final_state and self.inside)


@dataclass(frozen=True)
class ConjugateNotApplicable:
    """:func:`conjugate_times` could not run the test on this extremal, and why."""

    reason: str


ConjugateReport: TypeAlias = ConjugateTimes | ConjugateNotApplicable


def _normalized_det(x: NDArray[np.float64]) -> float:
    norms = np.linalg.norm(x, axis=0)
    norms[norms == 0] = 1.0
    return float(np.linalg.det(x / norms))


def conjugate_times(
    shooting: "SingleShooting | MultiArcShooting", v: NDArray[np.float64], n: int = 400,
) -> ConjugateReport:
    """The conjugate times of the extremal ``v`` of a single-arc ``shooting``.

    ``shooting`` is a :class:`~auto_optimal_control.shooting.SingleShooting` with a fixed
    final time and a free arc only (no switching functions: a bang-bang extremal's
    second-order conditions are on its switching times, not on Jacobi fields). ``n`` is
    the number of grid steps. Returns :class:`ConjugateTimes`, or :class:`ConjugateNotApplicable` with the reason.

    Parameters
    ----------
    shooting : SingleShooting | MultiArcShooting
        The single-arc shooting problem.
    v : NDArray[np.float64]
        Its solved unknowns.
    n : int, default 400
        Number of grid steps.

    Returns
    -------
    ConjugateReport
        The conjugate times, or why the test does not apply.
    """
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    k = shooting.kernels
    if k.FREE_FINAL_TIME:
        return ConjugateNotApplicable("free final time: the test needs the H = const "
                                      "reduction (not implemented)")
    if isinstance(shooting, MultiArcShooting) and shooting.arcs:
        return ConjugateNotApplicable("a multi-arc extremal (constrained or singular arcs)")
    if k.system.switching_functions:
        return ConjugateNotApplicable("bang-bang controls: second-order conditions are on "
                                      "the switching times")
    x0, lam0, _nu, tf = shooting.unpack(v)
    nx = k.N_STATES
    t0 = shooting.t0
    # The initial Lagrangian subspace: dlambda free on fixed states, dx free on free ones.
    free = set(np.atleast_1d(shooting.free_states).tolist()) if shooting.n_free else set()
    y0 = np.zeros((2 * nx, nx))
    for i in range(nx):
        y0[i if i in free else nx + i, i] = 1.0
    grid = np.linspace(t0, tf, n + 1)
    z = np.concatenate([x0, lam0])
    phi = np.eye(2 * nx)
    o, sw = shooting.options, shooting.switches

    def propagate(ta: float, za: NDArray[np.float64], tb: float) -> FreePropagationResult:
        # The shooting's integration, carried past a violation (no terminate).
        return k.propagate(ta, za, tb, shooting.params, stm=True, method=o.method, rtol=o.rtol,
                           atol=o.atol, max_switches=sw.max_switches, n_interior=sw.n_interior,
                           constraint_events=sw.constraint_events)

    dets, starts = [0.0], [(z, phi)]
    for a, b in pairwise(grid):
        r = propagate(a, z, b)
        if isinstance(r, ArcFailure):
            return ConjugateNotApplicable(f"propagation failed at t = {a} (status {int(r.reason)})")
        z = r.z
        phi = np.asarray(r.stm) @ phi
        dets.append(_normalized_det((phi @ y0)[:nx]))
        starts.append((z, phi))
    dets = np.array(dets)

    def det_at(s: float, j: int) -> float:
        # det X(s) for s in [grid[j - 1], grid[j]], from the grid point before it.
        za, pa = starts[j - 1]
        if s <= grid[j - 1]:
            return dets[j - 1]
        r = propagate(grid[j - 1], za, s)
        if isinstance(r, ArcFailure):
            raise RuntimeError(f"propagation failed at t = {s} (status {int(r.reason)})")
        return _normalized_det((np.asarray(r.stm) @ pa @ y0)[:nx])

    times = []
    for j in range(2, n + 1):      # (t_0, t_f]: the first point is 0 by construction
        if dets[j - 1] * dets[j] < 0:
            try:
                root = root_scalar(lambda s, j=j: det_at(s, j), bracket=(grid[j - 1], grid[j]), method="brentq",
                                   xtol=1e-12)
            except RuntimeError as exc:
                return ConjugateNotApplicable(str(exc))
            times.append(float(root.root))
        elif dets[j] == 0:
            times.append(float(grid[j]))
    # A conjugate time at t_f itself is reported too (the Jacobian of a fixed-end
    # shooting is singular there), but only those inside (t_0, t_f) refute a minimum.
    times = [s for s in times if s < tf - 1e-9 * max(1.0, abs(tf))] + \
        [s for s in times if s >= tf - 1e-9 * max(1.0, abs(tf))]
    fixed_final = _final_state_fixed(shooting)
    return ConjugateTimes(tuple(times), grid, dets, fixed_final)


def _final_state_fixed(shooting: "SingleShooting | MultiArcShooting") -> bool:
    """Whether the terminal constraints fix every state (``final_state`` for all)."""
    problem = shooting.kernels.system.problem
    fixed = {s for s in problem.states
             if any((c - s).free_symbols.isdisjoint(problem.states) for c in
                    problem.terminal_constraints)}
    return len(fixed) == len(problem.states)
