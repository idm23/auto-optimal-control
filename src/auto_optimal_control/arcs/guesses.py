"""First guesses of a structure's unknowns from a penalty or a smoothed solution."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Unpack

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import ArcEntry, MultiArcOptions, ShootingSolution

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.kernels.library import Kernels


def from_penalty(
    cls: "type[MultiArcShooting]",
    kernels: "Kernels",
    params: Sequence[float],
    arcs: Sequence[ArcEntry],
    solution: ShootingSolution,
    penalty_params: Sequence[float],
    **options: Unpack[MultiArcOptions],
) -> "tuple[MultiArcShooting, NDArray[np.float64]]":
    """A :class:`MultiArcShooting` and an initial guess, from a penalty solution.

    ``solution`` solves :class:`SingleShooting` at ``penalty_params`` (the
    same problem with a large penalty weight). Its crossings of ``g = 0``
    give the junction times: a boundary arc runs from the first to the
    last crossing of its violated interval (the penalty solution may dip
    back below the limit in between), and a touch sits at its middle. The
    costates come from ``solution``. The entry jump ``pi`` is fitted to
    the costates: integrating the boundary arc back from the penalty
    state at the exit gives ``lambda`` just after the entry, and the jump
    from the penalty ``lambda`` just before it is fitted to
    ``-dN/dx^T pi``. Only boundary arcs and touches are supported.

    Returns ``(shooting, v0)``.

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    params : Sequence[float]
        Parameter values of the exact problem.
    arcs : Sequence[ArcEntry]
        The structure: its arcs, touches and switches.
    solution : ShootingSolution
        The penalty problem's solution.
    penalty_params : Sequence[float]
        The parameter values it was solved at.
    **options : Unpack[MultiArcOptions]
        Options of :class:`MultiArcShooting`.

    Returns
    -------
    tuple[Self, NDArray[np.float64]]
        The shooting problem and the guess.
    """
    shoot = cls(kernels, params, arcs, **options)
    if any(kind.startswith("singular") or kind == "switch" for kind, _, _ in shoot.arcs):
        raise ValueError("from_penalty supports boundary arcs and touches; for singular "
                         "arcs use from_smoothed")
    k = kernels
    z0 = solution.z0
    # The options given, else propagate's own defaults.
    r = k.propagate(solution.t0, z0, solution.tf, penalty_params, method=options.get("method", "DOP853"),
                    rtol=options.get("rtol", 1e-10), atol=options.get("atol", 1e-12))
    times, index = r.constraint_times, r.constraint_index
    n = k.N_STATES

    def state_at(t: float) -> NDArray[np.float64]:
        return k.propagate(solution.t0, z0, t, penalty_params).z

    # Per constraint, the violated intervals [entry, exit] of the penalty
    # solution, grouped into as many arcs as the structure has for it: a
    # penalized boundary arc can dip back below the limit, so separate
    # arcs at the longest feasible gaps.
    spans = {}
    for c in {c for _, c, _ in shoot.arcs}:
        mine = times[index == c]
        n_arcs = sum(1 for _, cc, _ in shoot.arcs if cc == c)
        if len(mine) < 2 * n_arcs or len(mine) % 2:
            raise ValueError(f"the penalty solution crosses {k.CONSTRAINT_NAMES[c]!r} "
                             f"{len(mine)} times; the structure needs {n_arcs} violated "
                             "intervals")
        entries, exits = mine[0::2], mine[1::2]
        gaps = entries[1:] - exits[:-1]
        cuts = np.sort(np.argsort(gaps)[::-1][:n_arcs - 1])
        bounds = np.concatenate([[-1], cuts, [len(entries) - 1]])
        spans[c] = [(entries[bounds[i] + 1], exits[bounds[i + 1]]) for i in range(n_arcs)]
    used = dict.fromkeys(spans, 0)

    values = []
    for kind, c, _q in shoot.arcs:
        a, b = spans[c][used[c]]
        used[c] += 1
        if kind == "touch":
            tc = 0.5 * (a + b)
            _, n_x, _, _ = k.tangency_gradient(c, tc, state_at(tc), params)
            jump = state_at(a)[n:] - state_at(b)[n:]
            nu = np.linalg.lstsq(n_x[:1].T, jump, rcond=None)[0][0]
            values.append((tc, nu))
            continue
        za = state_at(a)
        back = k.propagate_boundary(c, b, state_at(b), a, params).z
        _, n_x, _, _ = k.tangency_gradient(c, a, za, params)
        pi = np.linalg.lstsq(n_x.T, za[n:] - back[n:], rcond=None)[0]
        values.append((a, b, pi))
    return shoot, shoot.pack_arcs(solution.v, values)


def from_smoothed(
    cls: "type[MultiArcShooting]",
    kernels: "Kernels",
    params: Sequence[float],
    arcs: Sequence[ArcEntry],
    base: NDArray[np.float64],
    t: NDArray[np.float64],
    u: NDArray[np.float64],
    *,
    margin: float = 0.02,
    **options: Unpack[MultiArcOptions],
) -> "tuple[MultiArcShooting, NDArray[np.float64]]":
    """A :class:`MultiArcShooting` and an initial guess, from a smoothed control history.

    ``t`` and ``u`` (len, NU) sample the control of a smoothed version of
    the problem: ``eps u^2 / 2`` added to the running cost, with the same
    states, bounds and boundary conditions, so its control is clipped
    rather than bang-bang. ``base`` is its solution's
    :class:`SingleShooting` unknowns (``ShootingSolution.v``); the
    unknowns of the two problems match.

    Per control with a singular arc, each sample is at its upper bound,
    at its lower bound (within ``margin`` of the range) or between. The
    longest stretches between bounds, as many as the structure has
    singular arcs of that control, give their entry and exit times. The
    switches are where the control crosses mid-range outside them.
    Only singular arcs and switches are supported.

    Returns ``(shooting, v0)``.

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    params : Sequence[float]
        Parameter values of the exact problem.
    arcs : Sequence[ArcEntry]
        The structure: its arcs, touches and switches.
    base : NDArray[np.float64]
        The smoothed problem's unknowns.
    t : NDArray[np.float64]
        Times of its samples.
    u : NDArray[np.float64]
        Its control at those times, a row each.
    margin : float, default 0.02
        How near a bound a sample counts as at it, relative to the bounds' range.
    **options : Unpack[MultiArcOptions]
        Options of :class:`MultiArcShooting`.

    Returns
    -------
    tuple[Self, NDArray[np.float64]]
        The shooting problem and the guess.
    """
    shoot = cls(kernels, params, arcs, **options)
    if any(kind in ("boundary", "touch") for kind, _, _ in shoot.arcs):
        raise ValueError("from_smoothed supports singular arcs and switches; for boundary "
                         "arcs use from_penalty")
    k = kernels
    t = np.asarray(t, dtype=float).reshape(-1)
    u = np.asarray(u, dtype=float).reshape(len(t), -1)
    x = np.zeros(k.N_Z)
    found = {}
    for c in shoot.structure.frozen:
        sw = k.system.switching_functions[c]
        j = list(k.system.controls).index(sw.control)
        lo, hi = k.control_bounds(t[0], x, shoot.params)
        lo, hi = lo[j], hi[j]
        between = (u[:, j] > lo + margin * (hi - lo)) & (u[:, j] < hi - margin * (hi - lo))
        # Runs of samples between the bounds: [start, stop) index pairs.
        edges = np.flatnonzero(np.diff(np.concatenate([[0], between.astype(int), [0]])))
        runs = list(zip(edges[0::2], edges[1::2], strict=True))
        n_sing = sum(1 for kind, cc, _ in shoot.arcs if kind == "singular" and cc == c)
        if len(runs) < n_sing:
            raise ValueError(f"the smoothed control {sw.control} leaves its bounds "
                             f"{len(runs)} times; the structure has {n_sing} singular arcs")
        longest = sorted(sorted(runs, key=lambda r: t[r[1] - 1] - t[r[0]])[::-1][:n_sing])
        singular = [(t[max(a - 1, 0)], t[min(b, len(t) - 1)]) for a, b in longest]
        mid = 0.5 * (lo + hi)
        side = u[:, j] > mid
        crossings = []
        for i in np.flatnonzero(side[1:] != side[:-1]):
            if any(t[a] <= t[i] <= t[b - 1] for a, b in longest):
                continue
            s = (mid - u[i, j]) / (u[i + 1, j] - u[i, j])
            crossings.append(t[i] + s * (t[i + 1] - t[i]))
        found[c] = (singular, crossings)
    values = []
    used = {c: [0, 0] for c in found}
    for kind, c, _ in shoot.arcs:
        singular, crossings = found[c]
        if kind == "singular":
            values.append(singular[used[c][0]])
            used[c][0] += 1
        else:
            if used[c][1] >= len(crossings):
                name = k.system.switching_functions[c].control
                raise ValueError(f"the smoothed control {name} has {len(crossings)} "
                                 "switches outside its singular arcs; the structure "
                                 "needs more")
            values.append(crossings[used[c][1]])
            used[c][1] += 1
    return shoot, shoot.pack_arcs(base, values)
