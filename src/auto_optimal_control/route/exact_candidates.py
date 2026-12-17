"""Candidate structures of a reading, seeded and solved on the exact problem."""

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, ArcValues
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.numerics import root_budget, scaled_tolerance
from auto_optimal_control.route.results import Event, Guess, Reading, Solved, control_of

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.homotopy import Homotopy


def assemble(
    self: "Homotopy",
    timeline: Sequence[tuple[float, Event]],
    sides_choice: Sequence[tuple[str, str]],
    read: Reading,
    base: NDArray[np.float64],
    jitter_rng: "Generator | None" = None,
) -> tuple[list[ArcEntry], list[Guess]] | None:
    """Arc entries and their values; ``jitter_rng`` perturbs the times.

    Parameters
    ----------
    timeline : Sequence[tuple[float, Event]]
        The candidate's events, by time.
    sides_choice : Sequence[tuple[str, str]]
        The bound held before and after each singular arc.
    read : Reading
        The regularized solution's reading.
    base : NDArray[np.float64]
        The unknowns without arcs.
    jitter_rng : Generator | None, default None
        Generator of the perturbations, ``None`` for none.

    Returns
    -------
    tuple[list[ArcEntry], list[Guess]] | None
        The entries and their values, or ``None`` if they do not fit together.
    """
    duration, t0, tf = read.T, read.t0, read.tf
    times = []
    for _, ev in timeline:
        if ev[0] in ("boundary", "touch"):
            times += [ev[2], ev[3]] if ev[0] == "boundary" else [0.5 * (ev[2] + ev[3])]
        elif ev[0] == "singular":
            times += [ev[3]] if ev[4] else [ev[2], ev[3]]
        else:
            times.append(ev[2])
    times = np.array(times, dtype=float)
    lo, hi = t0 + 0.01 * duration, tf - 0.01 * duration
    times = np.clip(times, lo, hi)
    if jitter_rng is not None and len(times):
        grid = np.concatenate([[t0], times, [tf]])
        gaps = np.minimum(np.diff(grid)[:-1], np.diff(grid)[1:])
        times = times + jitter_rng.uniform(-0.5, 0.5, len(times)) * np.maximum(gaps, 0.02 * duration)
        times = np.clip(times, lo, hi)
    if np.any(np.diff(times) <= 0):
        return None
    arcs, values, k = [], [], 0
    si = 0
    for _, ev in timeline:
        kind = ev[0]
        if kind == "boundary":
            a, b = times[k], times[k + 1]
            k += 2
            arcs.append(("boundary", ev[1]))
            values.append([a, b, None])
        elif kind == "touch":
            arcs.append(("touch", ev[1]))
            values.append([times[k], None])
            k += 1
        elif kind == "singular":
            before, after = sides_choice[si]
            si += 1
            name = control_of(ev[1]).name
            if ev[4]:
                arcs.append(("singular", name, before, after, "joined"))
                values.append(times[k])
                k += 1
            else:
                arcs.append(("singular", name, before, after))
                values.append((times[k], times[k + 1]))
                k += 2
        else:
            arcs.append(("switch", control_of(ev[1]).name))
            values.append(times[k])
            k += 1
    return arcs, values


def fit_jumps(
    self: "Homotopy", shoot: MultiArcShooting, values: Sequence[Guess], read: Reading,
) -> list[ArcValues | float]:
    """Fill in boundary ``pi`` and touch ``nu`` from the regularized costates.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    values : Sequence[Guess]
        The guesses of each arc, jumps missing.
    read : Reading
        The regularized solution's reading.

    Returns
    -------
    list[ArcValues | float]
        The values, with the jumps.
    """
    kx, p, n = shoot.kernels, shoot.params, shoot.kernels.N_STATES
    t, zs = read.t, read.z

    def z_at(ti: float) -> NDArray[np.float64]:
        return np.array([np.interp(ti, t, zs[:, i]) for i in range(zs.shape[1])])

    out: list[ArcValues | float] = []
    for (kind, c, _), val in zip(shoot.arcs, values, strict=True):
        if kind == "boundary":
            assert isinstance(val, list), "a boundary arc's guess is [t_in, t_out, None]"
            a, b, _ = val
            assert a is not None and b is not None, "a boundary arc's guess has its times"
            q = kx.CONSTRAINT_ORDERS[c]
            pi = np.zeros(q)
            try:
                za = z_at(a)
                back = kx.propagate_boundary(c, b, z_at(b), a, p, rtol=self.options.rtol, atol=self.options.atol).z
                _, n_x, _, _ = kx.tangency_gradient(c, a, za, p)
                pi = np.linalg.lstsq(n_x.T, za[n:] - back[n:], rcond=None)[0]
            except FAILURES:
                pass
            out.append((a, b, pi))
        elif kind == "touch":
            assert isinstance(val, list), "a touch's guess is [t_c, None]"
            tc = val[0]
            assert tc is not None, "a touch's guess has its time"
            nu = 0.0
            try:
                _, n_x, _, _ = kx.tangency_gradient(c, tc, z_at(tc), p)
                w = 0.02 * read.T
                jump = z_at(tc - w)[n:] - z_at(tc + w)[n:]
                nu = float(np.linalg.lstsq(n_x[:1].T, jump, rcond=None)[0][0])
            except FAILURES:
                pass
            out.append((tc, nu))
        else:
            assert not isinstance(val, list), "only a boundary arc or touch has its jump fitted"
            out.append(val)
    return out


def attempt(
    self: "Homotopy", read: Reading, base: NDArray[np.float64], n_jitter: int, rng: "Generator", tol: float,
) -> tuple[list[Solved], int, bool]:
    """Exact solves of every candidate from one reading: ``[(J, shoot, sol)]``.

    Parameters
    ----------
    read : Reading
        The regularized solution's reading.
    base : NDArray[np.float64]
        The unknowns without arcs.
    n_jitter : int
        How many times each candidate is retried with perturbed times.
    rng : Generator
        Generator of the random draws.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    tuple[list[Solved], int, bool]
        The solutions, the number of candidates, and whether any could be built.
    """
    kx, px = self.exact_kernels, self.exact_params()
    candidates, possible = self._candidates(read)
    tried, accepted = 0, []
    seen = set()
    for items in candidates:
        built = self._structure(items, read)
        if built is None:
            continue
        timeline, sides = built
        if any(before is None and after is None for before, after in sides):
            continue                   # the control never reaches a bound: not ready
        side_options = []
        for before, after in sides:
            b_opts = ["upper", "lower"] if before is None else [
                "upper" if before > 0 else "lower"]
            a_opts = ["lower", "upper"] if after is None else [
                "upper" if after > 0 else "lower"]
            side_options.append([(b, a) for b in b_opts for a in a_opts])
        for sides_choice in itertools.product(*side_options) if side_options else [()]:
            for j in range(n_jitter + 1):
                made = self._assemble(timeline, sides_choice, read, base,
                                      None if j == 0 else rng)
                if made is None:
                    continue
                arcs, values = made
                try:
                    if arcs:
                        shoot = self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev,
                                                 rtol=self.options.rtol, atol=self.options.atol)
                        vals = self._fit_jumps(shoot, values, read)
                        guess = shoot.pack_arcs(base, vals)
                        method = "lm" if kx.N_SWITCHING else "hybr"
                    else:
                        key = ("free",)
                        if key in seen:
                            continue
                        seen.add(key)
                        shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
                        guess = np.asarray(base, dtype=float)
                        method = "hybr"
                    sol = shoot.solve(guess, method=method, tol=scaled_tolerance(tol, guess),
                                      budget=root_budget(method, self.attempt_evaluations))
                except FAILURES:
                    continue
                tried += 1
                if self._accept(shoot, sol, scaled_tolerance(tol, guess)):
                    try:
                        cost = self.objective(shoot, sol.v)
                    except FAILURES:
                        continue
                    accepted.append((cost, shoot, sol))
                    break              # this structure is solved; next candidate
    return accepted, tried, possible
