"""Following a solution as a parameter changes."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import ShootingSolution
from auto_optimal_control.arcs.single import SingleShooting

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.arcs.records import RootBudget
    from auto_optimal_control.kernels.library import Kernels


@dataclass(frozen=True)
class ShootingOptions:
    """The options of :class:`SingleShooting` (its constructor's), with its defaults."""

    x0: ArrayLike | None = None
    method: "MethodName" = "DOP853"
    rtol: float = 1e-12
    atol: float = 1e-12
    max_switches: int = 10000
    terminate: bool = False
    n_interior: int = 4


@dataclass(frozen=True)
class SolveOptions:
    """The options of :meth:`SingleShooting.solve`, with its defaults."""

    method: str = "hybr"
    tol: float = 1e-10
    budget: "RootBudget | None" = None


class ContinuationOptions(TypedDict, total=False):
    """The keyword options of :func:`continuation`."""

    min_step: float
    shrink: float
    max_solves: int


def parameter_continuation(
    kernels: "Kernels",
    params: ArrayLike,
    name: str | int,
    values: NDArray[np.float64],
    v0: NDArray[np.float64],
    *,
    shooting_options: ShootingOptions | None = None,
    solve_options: SolveOptions | None = None,
    **continuation_options: Unpack[ContinuationOptions],
) -> list[tuple[float, ShootingSolution]]:
    """:func:`continuation` in one runtime parameter, such as a penalty weight.

    Builds a :class:`SingleShooting` at ``params`` with parameter ``name``
    (or index) set to each value in turn, solving from the previous solution.
    ``v0`` must solve the system at ``params`` as given. Returns the list of
    ``(value, ShootingSolution)``.

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    params : ArrayLike
        Parameter values at the start.
    name : str | int
        The parameter's name or index.
    values : NDArray[np.float64]
        Its values, in order.
    v0 : NDArray[np.float64]
        Solution at ``params``.
    shooting_options : ShootingOptions | None, default None
        Options of :class:`SingleShooting`.
    solve_options : SolveOptions | None, default None
        Options of each solve.
    **continuation_options : Unpack[ContinuationOptions]
        Options of :func:`continuation`.

    Returns
    -------
    list[tuple[float, ShootingSolution]]
        The solution at each value.
    """
    params = np.asarray(params, dtype=float).reshape(-1).copy()
    i = list(kernels.param_names).index(name) if isinstance(name, str) else int(name)
    so = shooting_options or ShootingOptions()
    solving = solve_options or SolveOptions()

    def solve_at(value: float, guess: NDArray[np.float64]) -> ShootingSolution:
        p = params.copy()
        p[i] = value
        shoot = SingleShooting(kernels, p, x0=so.x0, method=so.method, rtol=so.rtol, atol=so.atol,
                               max_switches=so.max_switches, terminate=so.terminate, n_interior=so.n_interior)
        return shoot.solve(guess, method=solving.method, tol=solving.tol, budget=solving.budget)

    return continuation(solve_at, params[i], values, v0, **continuation_options)


def continuation(
    solve_at: Callable[[float, NDArray[np.float64]], ShootingSolution],
    start: float,
    values: NDArray[np.float64] | Sequence[float],
    v0: NDArray[np.float64],
    *,
    min_step: float = 1e-7,
    shrink: float = 0.5,
    max_solves: int = 2000,
) -> list[tuple[float, ShootingSolution]]:
    """Natural-parameter continuation from a solution ``v0`` at ``start``.

    Each target in ``values`` is solved from the last solution. When a solve fails, a
    target partway (``shrink``) from the last solved value is inserted.

    Parameters
    ----------
    solve_at : Callable[[float, NDArray[np.float64]], ShootingSolution]
        Solves at a value from a guess.
    start : float
        The value ``v0`` solves.
    values : NDArray[np.float64] | Sequence[float]
        The targets, in order.
    v0 : NDArray[np.float64]
        The first solution.
    min_step : float, default 1e-07
        The least step, relative to ``max(1, |value|)``.
    shrink : float, default 0.5
        How far along a failed step the next one aims.
    max_solves : int, default 2000
        The most solves.

    Returns
    -------
    list[tuple[float, ShootingSolution]]
        The solution at each target.

    Raises
    ------
    RuntimeError
        If the step falls below ``min_step``, or after ``max_solves`` solves.
    """
    path = []
    v, current = np.asarray(v0, dtype=float), start
    targets = list(values)
    i = solves = 0
    while i < len(targets):
        target = targets[i]
        if solves >= max_solves:
            raise RuntimeError(f"continuation stalled at {current} after {solves} solves")
        solves += 1
        sol = solve_at(target, v)
        if sol.success:
            path.append((target, sol))
            v, current = sol.v, target
            i += 1
            continue
        mid = current + shrink * (target - current)
        if abs(mid - current) < min_step * max(1.0, abs(current)):
            raise RuntimeError(f"continuation stalled at {current} "
                               f"(residual {getattr(sol, 'residual_norm', float('nan')):.2e})")
        targets.insert(i, mid)
    return path
