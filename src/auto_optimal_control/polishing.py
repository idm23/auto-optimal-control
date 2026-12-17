"""Exact extremals between two given states, polished from a stored extremal's arcs."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import HybrBudget, ShootingError, ShootingSolution, arc_values
from auto_optimal_control.backward.records import Extremal
from auto_optimal_control.embedding import ExtremalSet

if TYPE_CHECKING:
    from auto_optimal_control.generation import ExtremalGenerator
    from auto_optimal_control.homotopy import Homotopy

_FAILURES = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class PolishChecks:
    """What a polished solution must pass: the largest ``g`` off its arcs, the smallest
    ``mu`` on them and jump ``pi`` (both ``>= 0``), and how far a riding control leaves
    its bounds."""

    violation: float
    multiplier_min: float
    pi_min: float
    bound_violation: float

    @property
    def passed(self) -> bool:
        """Whether every condition holds to its tolerance."""
        return (self.violation < 1e-8 and self.multiplier_min > -1e-8 and self.pi_min > -1e-8
                and self.bound_violation < 1e-8)


@dataclass(frozen=True, eq=False)
class PolishSuccess:
    """A query's accepted answer: the exact solve converged and passed the checks, on the
    ``tried``-th guess, in ``seconds``."""

    solution: ShootingSolution
    shooting: MultiArcShooting
    arcs: tuple[tuple[str, int], ...]
    tf: float
    lam0: NDArray[np.float64]
    checks: PolishChecks
    seconds: float
    tried: int


@dataclass(frozen=True)
class PolishFailure:
    """No guess polished into an accepted answer: the last reason, after ``tried`` guesses."""

    message: str
    seconds: float
    tried: int


PolishResult: TypeAlias = PolishSuccess | PolishFailure


class Polisher:
    """Exact extremals between two given states, solved from a stored extremal's arcs.

    ``homotopy`` is a :class:`~auto_optimal_control.homotopy.Homotopy` of a
    problem whose ends are parameters (e.g.
    :func:`~auto_optimal_control.robot.jerk_limited_arm` with
    ``moving_ends=True``), and ``params_of(x0, xf)`` gives its parameters for
    a query.
    """

    def __init__(
        self,
        homotopy: "Homotopy",
        params_of: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
        *,
        tol: float = 1e-10,
        evaluations: int = 60,
        generator: "ExtremalGenerator | None" = None,
    ) -> None:
        self.h = homotopy
        self.params_of = params_of
        self.tol = tol
        self.evaluations = evaluations
        # With a generator, a guess that fails is regenerated from the query's own start
        # (its costates and time kept), which finds the arcs that start leads to.
        self.generator = generator
        # A guess that does not polish directly is continued from its own ends to the
        # query's, halving the step at most this many times.
        self.continuation = True
        self.max_halvings = 64
        # Pieces per stretch between events (multiple shooting); with more than one, a
        # stored extremal's own trajectory is the starting guess at its nodes.
        self.nodes = 1
        self.solve_seconds = 60.0        # per damped solve, when nodes > 1

    def _shooting(
        self, x0: NDArray[np.float64], xf: NDArray[np.float64], arcs: Sequence[tuple[str, int]],
    ) -> MultiArcShooting:
        h = self.h
        kx = h.family.exact_kernels
        px = h.family.exact_params(np.asarray(self.params_of(x0, xf), dtype=float))
        shoot = MultiArcShooting(kx, px, arcs, x0=x0, open_end=True, nodes=self.nodes,
                                 rtol=h.options.rtol, atol=h.options.atol)
        if not kx.N_SWITCHING:
            shoot.tangent_junctions = True
        shoot.max_nfev = h.settings.attempt_nfev
        return shoot

    def guess(self, shoot: MultiArcShooting, e: Extremal) -> NDArray[np.float64]:
        """``v`` from extremal ``e``, integrated forward through any nodes.

        Parameters
        ----------
        shoot : MultiArcShooting
            The shooting problem.
        e : Extremal
            The stored extremal.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        return shoot.with_nodes(self._base_guess(shoot, e))

    def _base_guess(self, shoot: MultiArcShooting, e: Extremal) -> NDArray[np.float64]:
        """``v`` from extremal ``e``, with the terminal multipliers fitted (they enter linearly)."""
        k = shoot.kernels
        base = shoot.pack(e.lam0, None, e.tf if k.FREE_FINAL_TIME else None)
        q = {i: shoot.arcs[i][2] for i in range(len(shoot.arcs))}
        v = shoot.pack_arcs(base, [(a, b, [p] * q[i]) for i, (a, b, p) in enumerate(e.values)])
        if k.N_MULTIPLIERS:
            res, jac = shoot.residual_jacobian(shoot.with_nodes(v))
            cols = slice(shoot.n_free + k.N_STATES, shoot.n_free + k.N_STATES + k.N_MULTIPLIERS)
            v[cols] += np.linalg.lstsq(jac[:, cols], -res, rcond=None)[0]
        return v

    def carried(
        self, shoot: MultiArcShooting, e: Extremal, x0: NDArray[np.float64], xf: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``v`` for a query's ``shoot`` from extremal ``e``: its costates, arcs and nodes.

        The nodes are ``e``'s own trajectory, solved at its own ends; their
        states shift by the change in the ends, blended along the motion. No
        integration of the guessed costates is involved, so a guess far from
        the query's costates still starts with small defects.

        Parameters
        ----------
        shoot : MultiArcShooting
            The query's shooting problem.
        e : Extremal
            The stored extremal.
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        if self.nodes == 1 or getattr(e, "xf", None) is None:
            return self.guess(shoot, e)
        own = self._shooting(e.x0, e.xf, e.arcs)
        v = own.with_nodes(self._base_guess(own, e))
        segs = own.evaluate(v).segments
        times = [sg.t_end for j, sg in enumerate(segs) if (j + 1) % self.nodes]
        z = own.layout.nodes_of(v).copy()
        n = own.kernels.N_STATES
        for i, t in enumerate(times):
            frac = (t - segs[0].t_start) / (segs[-1].t_end - segs[0].t_start)
            z[i, :n] += (1 - frac) * (x0 - e.x0) + frac * (xf - e.xf)
        return shoot.with_nodes(v, z)

    def extremal_of(
        self, polished: PolishSuccess, x0: NDArray[np.float64], xf: NDArray[np.float64],
    ) -> ExtremalSet:
        """An accepted answer as an :class:`ExtremalSet` of one, to add to the set it came from.

        Parameters
        ----------
        polished : PolishSuccess
            The accepted answer.
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.

        Returns
        -------
        ExtremalSet
            The set of one.
        """
        shoot, lam0 = polished.shooting, polished.lam0
        v = polished.solution.v
        zf = shoot.evaluate(v).z_end
        n = shoot.kernels.N_STATES
        return ExtremalSet(shoot.t0, np.atleast_2d(x0), lam0[None], np.array([polished.tf]),
                           np.atleast_2d(xf), zf[n:][None], np.array([polished.tf - shoot.t0]),
                           [tuple(polished.arcs)],
                           [tuple((float(a), float(b), float(np.atleast_1d(p)[0]))
                                  for a, b, p in map(arc_values, shoot.unpack_arcs(v)))])

    def checks(self, shoot: MultiArcShooting, v: NDArray[np.float64]) -> PolishChecks:
        """Measure how far a solution breaks the conditions an extremal must meet.

        Parameters
        ----------
        shoot : MultiArcShooting
            The shooting problem.
        v : NDArray[np.float64]
            Its solved unknowns.

        Returns
        -------
        PolishChecks
            The violation of the limits, the least multipliers and the violation of the controls' bounds.
        """
        d = shoot.diagnostics(v)
        return PolishChecks(violation=float(np.max(d.free_arc_violation, initial=0.0)),
                            multiplier_min=float(min([lo for lo, _ in d.boundary_mu], default=0.0)),
                            pi_min=float(min([float(np.min(p)) for p in d.boundary_pi], default=0.0)),
                            bound_violation=float(max(d.boundary_bound_violation, default=0.0)))

    def solve(self, x0: NDArray[np.float64], xf: NDArray[np.float64], guesses: Sequence[Extremal]) -> PolishResult:
        """The first guess that polishes into an accepted extremal from ``x0`` to ``xf``.

        Parameters
        ----------
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.
        guesses : Sequence[Extremal]
            Stored extremals, tried in order.

        Returns
        -------
        PolishResult
            The accepted extremal, or the last reason for a failure.
        """
        t_start = time.perf_counter()
        x0, xf = np.asarray(x0, dtype=float), np.asarray(xf, dtype=float)
        last, tried = "no guesses", 0
        for tried, e in enumerate(guesses, 1):
            attempts: list[Extremal | None] = [e]
            if self.generator is not None:
                attempts.append(None)            # regenerated from x0, if the stored one fails
            for e_try in attempts:
                if e_try is None:
                    assert self.generator is not None
                    try:
                        e_try = self.generator.generate(x0, e.lam0, e.tf)
                    except Exception as exc:     # a draw the generator rejects
                        last = f"guess {tried}: regenerating: {exc}"
                        continue
                out, last = self._attempt(x0, xf, e_try, tried)
                if out is not None:
                    return replace(out, seconds=time.perf_counter() - t_start)
        return PolishFailure(message=last, seconds=time.perf_counter() - t_start, tried=tried)

    def _solve_at(
        self, x0: NDArray[np.float64], xf: NDArray[np.float64], arcs: Sequence[tuple[str, int]], v: NDArray[np.float64],
    ) -> "tuple[MultiArcShooting, ShootingSolution]":
        shoot = self._shooting(x0, xf, arcs)
        if self.nodes > 1:
            return shoot, shoot.solve_damped(v, tol=self.tol, max_seconds=self.solve_seconds)
        budget = HybrBudget(maxfev=self.evaluations) if not shoot.kernels.N_SWITCHING else None
        return shoot, shoot.solve(v, tol=self.tol, budget=budget)

    def _continue(
        self,
        x0: NDArray[np.float64],
        xf: NDArray[np.float64],
        e: Extremal,
        shoot: MultiArcShooting,
        v: NDArray[np.float64],
    ) -> "tuple[MultiArcShooting | None, ShootingSolution | None]":
        """From extremal ``e``'s own ends (where ``v`` is exact) to the query's, in steps.

        The ends move along the segment between them; each solve starts from
        the last. Succeeds when the arcs need not change on the way."""
        s, ds = 0.0, 0.25
        sol: ShootingSolution | None = None
        while s < 1.0 and ds >= 1.0 / self.max_halvings:
            f = min(s + ds, 1.0)
            xs, xe = e.x0 + f * (x0 - e.x0), e.xf + f * (xf - e.xf)
            try:
                got = self._solve_at(xs, xe, e.arcs, v)
            except _FAILURES:
                got = None
            if got is None or not got[1].success:
                ds /= 2
                continue
            shoot, sol = got
            v, s, ds = sol.v, f, min(2 * ds, 0.5)
        return (shoot, sol) if s >= 1.0 else (None, None)

    def _attempt(
        self, x0: NDArray[np.float64], xf: NDArray[np.float64], e: Extremal, tried: int,
    ) -> tuple[PolishSuccess | None, str]:
        last = f"guess {tried}: failed"
        try:
            at_query = self._shooting(x0, xf, e.arcs)
            shoot, sol = self._solve_at(x0, xf, e.arcs, self.carried(at_query, e, x0, xf))
        except _FAILURES as exc:
            shoot, sol = None, None
            last = f"guess {tried}: {exc}"
        if (sol is None or not sol.success) and self.continuation:
            try:
                own = self._shooting(e.x0, e.xf, e.arcs)
                shoot_c, sol_c = self._continue(x0, xf, e, own, self.guess(own, e))
            except _FAILURES:
                shoot_c = sol_c = None
            if sol_c is not None:
                shoot, sol = shoot_c, sol_c
        if sol is None:
            return None, last
        if not sol.success:
            return None, f"guess {tried}: residual {sol.residual_norm:.1e}"
        assert shoot is not None, "a solution comes with its shooting"
        try:
            ch = self.checks(shoot, sol.v)
        except _FAILURES as exc:
            return None, f"guess {tried}: checks failed: {exc}"
        if not ch.passed:
            return None, f"guess {tried}: rejected {ch}"
        return PolishSuccess(solution=sol, shooting=shoot, arcs=tuple(e.arcs), tf=sol.tf, lam0=sol.lam0,
                             checks=ch, seconds=0.0, tried=tried), "accepted"
