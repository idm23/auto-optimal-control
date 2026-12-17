"""Solving the time-reversed problem and mapping its extremal back (rule R4)."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Unpack

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.numerics import scaled_tolerance
from auto_optimal_control.route.results import Costates, FinalTime, HomotopyResult, HomotopySuccess, SolveOptions

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy


def reversed_params(self: "Homotopy", params: ArrayLike) -> NDArray[np.float64] | None:
    """The parameters of the reversed problem (rule R4), or None if the ends do not
    map to parameters: each end value must be a number or a parameter symbol.

    Parameters
    ----------
    params : ArrayLike
        Parameter values.

    Returns
    -------
    NDArray[np.float64] | None
        Those of the reversed problem, or ``None``.
    """
    c = self.certificates.time_reversible
    if not c:
        return None
    p = self.problem
    state_signs = c.detail.state_signs
    if state_signs is None:
        return None
    signs = dict(zip(p.states, state_signs, strict=True))
    index: dict[sp.Basic, int] = {s: i for i, s in enumerate(p.params)}
    final: dict[sp.Symbol, sp.Expr] = {}
    for e in p.terminal_constraints:
        for s in p.states:
            rest = sp.expand(s - e)
            if not (rest.free_symbols & set(p.states)):
                final[s] = rest
    given = np.array(params, dtype=float).reshape(-1)
    out = given.copy()
    for s in p.states:
        if s not in p.initial_state or s not in final:
            return None
        e0, ef = sp.sympify(p.initial_state[s]), sp.sympify(final[s])
        r = signs[s]
        if e0.is_number and ef.is_number:
            if not (float(r * ef) == float(e0) and float(r * e0) == float(ef)):
                return None
        elif e0 in index and ef in index:
            out[index[e0]], out[index[ef]] = r * given[index[ef]], r * given[index[e0]]
        else:
            return None
    return out


def reflected(
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
    duration: float,
    limit_map: Sequence[int | None],
) -> tuple[list[tuple[str, int]], list[tuple[float | NDArray[np.float64], ...]]]:
    """Rule R4's map of a structure under ``t -> T - t`` (Lemmas F, F2).

    Each limit goes to its image, junction times reflect, and an arc's entry and
    exit swap. A jump is a functional of the arc's multiplier measure ``eta``:
    - order 1: ``pi`` is its mass, which reflection keeps (F);
    - order 2: ``(pi_1, pi_2)`` is its mass and its first moment about the entry,
      ``int (tau - t_in) d eta``. Reflection keeps the mass; the moment about the
      new entry is ``pi_1 (t_out - t_in) - pi_2`` (F2);
    - a touch: its atom, which reflection keeps.
    Returns ``(arcs, values)`` of the reflected structure; a ValueError if a limit has
    no image.

    Parameters
    ----------
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.
    duration : float
        The motion's duration ``T``.
    limit_map : Sequence[int | None]
        The limit each limit becomes, by index.

    Returns
    -------
    tuple[list[tuple[str, int]], list[tuple[float | NDArray[np.float64], ...]]]
        The reflected structure and its values.
    """
    f_arcs: list[tuple[str, int]] = []
    f_vals: list[tuple[float | NDArray[np.float64], ...]] = []
    for (kind, cc), val in zip(arcs, values, strict=True):
        image = limit_map[cc]
        if image is None:
            raise ValueError(f"limit {cc} has no image under the reversal")
        f_arcs.append((kind, image))
        if kind == "boundary":
            a_, b_, pi_ = val
            a, b = float(a_), float(b_)
            pi = np.atleast_1d(np.asarray(pi_, dtype=float)).copy()
            if pi.size == 2 and np.isfinite(a) and np.isfinite(b):
                pi = np.array([pi[0], pi[0] * (b - a) - pi[1]])
            f_vals.append((duration - b, duration - a, pi))
        else:
            f_vals.append((duration - val[0], *val[1:]))
    return f_arcs, f_vals


def through_reversal(
    self: "Homotopy",
    params: ArrayLike,
    costates: Costates,
    final_time: FinalTime | None,
    **options: Unpack[SolveOptions],
) -> HomotopyResult | None:
    """Rule R4 (Lemma F): solve the reversed problem and map its extremal back exactly.

    The reversed extremal's junction times reflect (t -> T - t), each arc keeps
    its jump and moves to the limit reversal maps it to, and the costates map
    as lambda(0) = -R lambda~(T); the exact problem is then solved from there.

    Parameters
    ----------
    params : ArrayLike
        Parameter values.
    costates : Costates
        Distribution of the initial costates.
    final_time : FinalTime | None
        Distribution of the final time, when that is free.
    **options : Unpack[SolveOptions]
        Options of :func:`~auto_optimal_control.route.extremals.find_extremal`.

    Returns
    -------
    HomotopyResult | None
        The result, or ``None`` if the problem cannot be reversed.
    """
    if self.bang_bang:
        return None
    rev = self._reversed_params(params)
    if rev is None:
        return None
    self._say("reversal: solving the reversed problem (rule R4)")
    rr = self._solve(rev, costates, final_time, **options)
    if not isinstance(rr, HomotopySuccess):
        self._say("reversal: the reversed problem was not solved either")
        return None
    c = self.certificates.time_reversible
    signs = np.array(c.detail.state_signs, dtype=float)
    limit_map = c.detail.limit_map
    if limit_map is None:
        self._say("reversal: the certificate maps no limits")
        return None
    sh, v = rr.shooting, rr.solution.v
    n = sh.kernels.N_STATES
    segs = sh._evaluate(np.asarray(v, dtype=float), jac=False)[2] if isinstance(sh, MultiArcShooting) \
        else None
    if segs is not None:
        z_t = segs[-1][-1].z
    else:
        x0, lam0, _, tf_ = sh.unpack(v)
        z_t = sh.kernels.propagate(sh.t0, np.concatenate([x0, lam0]), tf_, sh.params,
                                   rtol=self.options.rtol, atol=self.options.atol).z
    duration = rr.solution.tf
    lam0 = -signs * z_t[n:]
    arcs, values = self._arcs_of(sh, v)
    try:
        f_arcs, f_vals = self._reflected(arcs, values, duration, limit_map)
    except ValueError as exc:
        self._say(f"reversal: {exc}")
        return None
    self.params = np.asarray(params, dtype=float)
    kx, px = self.exact_kernels, self.exact_params()
    entries, f_vals = self._mas_entries(f_arcs, f_vals)
    if entries:
        shoot = self._multi_arc(kx, px, entries, max_nfev=self.attempt_nfev, open_end=True,
                                 rtol=self.options.rtol, atol=self.options.atol)
        base = shoot.pack(lam0, None, duration if kx.FREE_FINAL_TIME else None)
        guess = shoot.pack_arcs(base, f_vals)
    else:
        shoot = SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)
        guess = shoot.pack(lam0, None, duration if kx.FREE_FINAL_TIME else None)
    if kx.N_MULTIPLIERS:
        # The terminal multipliers enter linearly: fit them. A mapped extremal that does
        # not propagate forward has nothing to fit; the exact solve judges it as it is.
        try:
            rv, jv = shoot.residual_jacobian(guess)
            cols = slice(shoot.n_free + n, shoot.n_free + n + kx.N_MULTIPLIERS)
            guess[cols] += np.linalg.lstsq(jv[:, cols], -rv, rcond=None)[0]
        except FAILURES as exc:
            self._say(f"reversal: the mapped extremal does not propagate ({exc})")
    hit = self._exact_jump(entries, guess, scaled_tolerance(options.get("tol", 1e-10), guess))
    if hit is None:
        self._say("reversal: the mapped extremal was not accepted")
        return None
    cost, xs, xsol = hit
    return HomotopySuccess(
        solution=xsol,
        shooting=xs,
        arcs=self._entries(xs),
        objective=cost, params=xs.params,
        steps=rr.steps,
        tries=rr.tries,
        message=f"exact through the reversed problem (rule R4); {rr.message}",
    )
