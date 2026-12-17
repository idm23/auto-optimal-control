"""The penalty route: regularized solutions with the limits as penalties, read for structures."""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.results import PenaltyState, Solved, Step

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy

#: The penalty weights ramp from ``10^PENALTY_START`` to ``10^PENALTY_END`` of their reference.
PENALTY_START = -6.0
PENALTY_END = 4.0


class PenaltyRoute:
    """The penalty route: each violated limit's penalty ramps up, then ``eps`` falls.

    The penalty of a newly violated limit ramps up first, with ``eps`` held (from
    ``rho_ref 10^PENALTY_START`` to ``rho_ref 10^PENALTY_END``); then ``eps`` falls, with the
    penalties held. After each step the regularized solution is read, and the candidate
    structures of that reading are solved on the exact problem.

    Parameters
    ----------
    homotopy : Homotopy
        The solver whose problem and kernels the route uses.
    shoot : SingleShooting
        The regularized problem's shooting with every limit off.
    sol : ShootingSolution
        Its solution, where the route starts.
    eps0 : float or None
        The smoothing weight of ``sol`` (None without bang-bang controls).
    s_max : float
        How many decades ``eps`` may fall.
    steps : list of Step
        The solve's log, which the route appends to.
    tol : float
        Tolerance of the solves.
    n_jitter : int
        Extra seeds with perturbed junction times per candidate structure.
    rng : numpy.random.Generator
        Draws the perturbations.
    """

    def __init__(
        self,
        homotopy: "Homotopy",
        shoot: SingleShooting,
        sol: "ShootingSolution",
        eps0: float | None,
        s_max: float,
        steps: list[Step],
        tol: float,
        n_jitter: int,
        rng: "Generator",
    ) -> None:
        self.homotopy = homotopy
        self.steps, self.tol, self.n_jitter, self.rng = steps, tol, n_jitter, rng
        self.log_eps = 0.0 if eps0 is None else float(np.log10(eps0))
        self.log_eps_min = self.log_eps - s_max
        #: Per limit, the weight that makes its first violation cost as much as the motion.
        self.rho_ref = np.zeros(homotopy.nc)
        off = np.full(homotopy.nc, -np.inf)      # log10(rho / rho_ref); -inf: penalty off
        self.state = PenaltyState(self.log_eps, off, sol.v, sol)
        #: The last regularized shooting and solution reached.
        self.last: tuple[SingleShooting, ShootingSolution] = (shoot, sol)

    def run(self, max_steps: int) -> list[Solved]:
        """Follow the route until a candidate is accepted or nothing is left to try.

        Parameters
        ----------
        max_steps : int
            Steps of the whole solve, the other routes' included.

        Returns
        -------
        list of Solved
            The exact solutions accepted at the last step (empty: none).
        """
        h = self.homotopy
        self.state.deadline = time.perf_counter() + h.penalty_seconds
        shoot, sol = self.last
        new = self.activate(shoot, sol.v)
        if new is not False:
            self.state.m[new] = PENALTY_START
        shoot, accepted = self.record_and_attempt(self.state.le, self.state.m, self.state.v, self.state.sol)
        self.last = (shoot, self.state.sol)
        ds_rho, ds_eps = 0.5, 0.25
        done = np.zeros(h.nc, dtype=bool)
        while not accepted and len(self.steps) < max_steps and (
                time.perf_counter() < self.state.deadline):
            self.last = (shoot, self.state.sol)
            ramping = np.isfinite(self.state.m) & (self.state.m < PENALTY_END) & ~done
            if ramping.any():
                def ramp(ds: float, ramping: NDArray[np.bool_] = ramping) -> tuple[float, NDArray[np.float64]]:
                    mm = self.state.m.copy()
                    mm[ramping] = np.minimum(mm[ramping] + ds, PENALTY_END)
                    return self.state.le, mm
                nxt, ds = self.advance(ramp, ds_rho)
                if nxt is None:
                    # The penalty stalls: hold it where it is and go on lowering eps.
                    h._say("penalty continuation stalled")
                    done |= ramping
                    self.state.prev = None
                    continue
                ds_rho = min(ds * 1.5, 1.0)
            elif h.bang_bang and self.state.le > self.log_eps_min:
                def lower(ds: float) -> tuple[float, NDArray[np.float64]]:
                    return max(self.state.le - ds, self.log_eps_min), self.state.m
                nxt, ds = self.advance(lower, ds_eps)
                if nxt is None:
                    break
                ds_eps = min(ds * 1.5, 1.0)
            else:
                break
            new = self.activate(nxt, self.state.v)
            if new is not False:
                self.state.m[new] = PENALTY_START
                self.state.prev = None
            shoot, accepted = self.record_and_attempt(self.state.le, self.state.m, self.state.v,
                                                      self.state.sol)
        return accepted

    def params_at(
        self, le: float, mm: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], np.float64 | None, NDArray[np.float64]]:
        """The regularized problem's parameters at a point of the route.

        Parameters
        ----------
        le : float
            ``log10`` of the smoothing weight.
        mm : ndarray
            Per limit, ``log10`` of its penalty weight over the reference (-inf: off).

        Returns
        -------
        tuple
            The parameter vector, ``eps`` (None without bang-bang controls) and the penalty
            weights.
        """
        h = self.homotopy
        eps = 10.0 ** le if h.bang_bang else None
        rho = np.where(np.isfinite(mm), self.rho_ref * 10.0 ** mm, 0.0)
        return h.regularized_params(eps, rho), eps, rho

    def activate(self, shoot: SingleShooting, v: NDArray[np.float64]) -> bool | NDArray[np.bool_]:
        """Set the reference weight of every limit violated for the first time.

        Parameters
        ----------
        shoot : SingleShooting
            The regularized problem's shooting.
        v : ndarray
            Its solution.

        Returns
        -------
        ndarray of bool or False
            The limits to switch on, or False if there are none.
        """
        h = self.homotopy
        if not h.nc:
            return False
        viol = shoot.constraint_violation(v)
        new = (viol > 1e-9) & ~np.isfinite(self.state.m)
        if not new.any():
            return False
        x0, lam0, _, tf = shoot.unpack(v)
        tr = h.kr.trajectory(shoot.t0, np.concatenate([x0, lam0]), tf, shoot.params,
                             n_points=2001, rtol=h.options.rtol, atol=h.options.atol)
        cost = abs(h._regularized_cost(shoot, v)) or 1.0
        for c in np.flatnonzero(new):
            p_mat = np.trapezoid(np.maximum(tr.g[:, c], 0.0) ** 2 / 2, tr.t)
            self.rho_ref[c] = cost / max(p_mat, 1e-300)
            h._say(f"limit {h.kr.CONSTRAINT_NAMES[c]} violated: rho_ref = {self.rho_ref[c]:.3g}")
        return new

    def record_and_attempt(
        self, le: float, mm: NDArray[np.float64], v: NDArray[np.float64], sol: "ShootingSolution",
    ) -> "tuple[SingleShooting, list[Solved]]":
        """Log one solution, read its structure and try the candidates on the exact problem.

        Parameters
        ----------
        le : float
            ``log10`` of the smoothing weight.
        mm : ndarray
            Per limit, ``log10`` of its penalty weight over the reference.
        v : ndarray
            The solution's unknowns.
        sol : ShootingSolution
            The solution.

        Returns
        -------
        tuple
            The regularized shooting there, and the exact solutions accepted.
        """
        h = self.homotopy
        p, eps, rho = self.params_at(le, mm)
        shoot = SingleShooting(h.kr, p, rtol=h.options.rtol, atol=h.options.atol)
        step = Step(self.log_eps - le, eps if eps is not None else np.nan, rho.copy(),
                    sol.residual_norm)
        self.steps.append(step)
        read = h._read(shoot, v)
        accepted, tried, _ = h._attempt(read, v[:shoot.n_unknowns], self.n_jitter, self.rng, self.tol)
        step.candidates = tried
        h._say(f"eps = {eps}  rho = {rho}  candidates tried: {tried}, "
               f"accepted: {len(accepted)}")
        if accepted:
            step.accepted = True
        return shoot, accepted

    def advance(
        self, move: Callable[[float], tuple[float, NDArray[np.float64]]], size: float,
    ) -> tuple[SingleShooting | None, float]:
        """One adaptive step, halved until its solve succeeds; :attr:`state` moves with it.

        Parameters
        ----------
        move : callable
            ``move(ds) -> (le, m)``: the weights a step of length ``ds`` leads to.
        size : float
            The step tried first.

        Returns
        -------
        tuple
            The shooting at the new weights, or None when the step falls below its floor,
            and the length of the last step tried.
        """
        h = self.homotopy
        ds = size
        while ds >= 1e-3 and time.perf_counter() < self.state.deadline:
            le, mm = move(ds)
            p, _, _ = self.params_at(le, mm)
            nxt = SingleShooting(h.kr, p, rtol=h.options.rtol, atol=h.options.atol)
            v, prev = self.state.v, self.state.prev
            guesses = [v]
            if prev is not None and prev[1] > 0:
                guesses.insert(0, v + (v - prev[0]) * ds / prev[1])
            for g in guesses:
                try:
                    r = nxt.solve(g, tol=self.tol)
                except FAILURES:
                    continue
                if r.success:
                    self.state.le, self.state.m, self.state.prev, self.state.v, self.state.sol = le, mm, (v, ds), r.v, r
                    return nxt, ds
            ds *= 0.5
        return None, ds
