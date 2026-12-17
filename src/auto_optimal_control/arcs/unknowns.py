"""The unknowns of a shooting: their layout, and packing them into a vector."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import TANGENCY_STM_RTOLS, S
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    import sympy as sp

    from auto_optimal_control.arcs.records import Shooting
    from auto_optimal_control.kernels.closed_form import IntegratorChains
    from auto_optimal_control.kernels.library import Kernels


def looser_stm_rtol(stm_rtol: float | None, rtol: float) -> float | None:
    """The next of :data:`TANGENCY_STM_RTOLS` looser than the STM's tolerance now
    (``stm_rtol``, None: the state's ``rtol``), or None past the last.

    Parameters
    ----------
    stm_rtol : float | None
        The STM's tolerance now.
    rtol : float
        The state's tolerance.

    Returns
    -------
    float | None
        The next tolerance, or ``None``.
    """
    now = rtol if stm_rtol is None else stm_rtol
    return next((x for x in TANGENCY_STM_RTOLS if x > now), None)


_CHAINS = {}


def chains_of(kernels: "Kernels") -> "IntegratorChains | None":
    """The closed-form free arcs of ``kernels``' problem, or ``None`` where its
    certificate fails (cached per kernels).

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.

    Returns
    -------
    IntegratorChains | None
        The closed form, or ``None``.
    """
    key = id(kernels)
    if key not in _CHAINS:
        from auto_optimal_control.kernels.closed_form import IntegratorChains
        system = getattr(kernels, "system", None)
        chains = IntegratorChains.certify(system)[0] if system is not None else None
        if chains is not None:
            path = getattr(kernels, "path", None)
            chains.use_compiled(Path(path).parent.parent if path is not None else None)
        _CHAINS[key] = (kernels, chains)
    return _CHAINS[key][1]


def fixed_final_time(final_time: "sp.Expr | None") -> "sp.Expr":
    """A problem's final time where it is fixed (the kernels say whether it is).

    Parameters
    ----------
    final_time : sp.Expr | None
        The problem's final time.

    Returns
    -------
    sp.Expr
        The final time.
    """
    if final_time is None:
        raise ValueError("the final time is fixed but not given")
    return final_time


@dataclass(frozen=True, eq=False)
class Unknowns:
    """What a shooting's parameters and fixed start set: the base unknowns' layout."""

    params: NDArray[np.float64]
    t0: float
    fixed_tf: float | None
    x0_given: bool
    free_states: NDArray[np.intp]
    x0: NDArray[np.float64]
    n_unknowns: int
    #: Residual rows kept: lambda_i(t0) = 0 for free initial states, then every terminal
    #: row (constraints, transversality, H(tf)).
    rows: NDArray[np.intp]
    #: Columns of the z0 derivative that are unknowns.
    zcols: NDArray[np.intp]
    transversality: slice


def fixed_times(kernels: "Kernels", params: NDArray[np.float64]) -> tuple[float, float | None]:
    """The initial time and a fixed final time (None if free) at ``params``.

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    params : NDArray[np.float64]
        Parameter values.

    Returns
    -------
    tuple[float, float | None]
        The initial time, and the final time or ``None``.
    """
    problem = kernels.system.problem
    values = dict(zip(kernels.system.params, params, strict=True))
    # A solve builds hundreds of these, and subs is slow even on a constant.
    def at(e: "sp.Expr") -> float:
        return float(e) if e.is_number else float(substitute(e, values))
    t0 = at(problem.initial_time)
    return t0, None if kernels.FREE_FINAL_TIME else at(fixed_final_time(problem.final_time))


def unknown_layout(kernels: "Kernels", params: ArrayLike, x0: ArrayLike | None) -> Unknowns:
    """The base unknowns of ``kernels`` at ``params``, from the fixed start ``x0`` (the
    problem's if None): what :class:`SingleShooting` and :class:`MultiArcShooting` share.

    Parameters
    ----------
    kernels : Kernels
        The compiled kernels.
    params : ArrayLike
        Parameter values.
    x0 : ArrayLike | None
        The fixed start, or ``None``.

    Returns
    -------
    Unknowns
        The unknowns' layout.
    """
    k = kernels
    p = np.asarray(params, dtype=float).reshape(-1)
    if len(p) != k.N_PARAMS:
        raise ValueError(f"expected {k.N_PARAMS} parameters {k.param_names}, got {len(p)}")
    t0, fixed_tf = fixed_times(k, p)
    n = k.N_STATES
    default = k.initial_state(p)
    free_states = np.flatnonzero(np.isnan(default))
    x = default if x0 is None else np.asarray(x0, dtype=float).reshape(-1).copy()
    if x.shape != (n,):
        raise ValueError(f"x0 must have {n} entries")
    x[free_states] = 0.0
    if np.isnan(x).any():
        raise ValueError("x0 is NaN at a fixed initial state")
    n_terminal = len(k.system.boundary.terminal)
    return Unknowns(
        params=p, t0=t0, fixed_tf=fixed_tf, x0_given=x0 is not None, free_states=free_states, x0=x,
        n_unknowns=len(free_states) + n + k.N_MULTIPLIERS + int(k.FREE_FINAL_TIME),
        rows=np.concatenate([free_states, np.arange(n, k.N_RESIDUALS)]),
        zcols=np.concatenate([free_states, np.arange(n, 2 * n)]),
        transversality=slice(n + n_terminal, 2 * n + n_terminal),
    )


def pack(
    shoot: "Shooting",
    lam0: ArrayLike,
    nu: ArrayLike | None = None,
    tf: float | None = None,
    x0_free: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Assemble ``v``. ``nu`` defaults to zeros; ``tf`` is required iff it is free.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    lam0 : ArrayLike
        Initial costates.
    nu : ArrayLike | None, default None
        Multipliers of the terminal constraints.
    tf : float | None, default None
        The final time, when it is free.
    x0_free : ArrayLike | None, default None
        The free initial states.

    Returns
    -------
    NDArray[np.float64]
        The unknowns.
    """
    k = shoot.kernels
    lam0 = np.asarray(lam0, dtype=float).reshape(-1)
    if lam0.shape != (k.N_STATES,):
        raise ValueError(f"lam0 must have {k.N_STATES} entries")
    nu = np.zeros(k.N_MULTIPLIERS) if nu is None else np.asarray(nu, dtype=float).reshape(-1)
    if nu.shape != (k.N_MULTIPLIERS,):
        raise ValueError(f"nu must have {k.N_MULTIPLIERS} entries")
    xf = np.zeros(shoot.n_free) if x0_free is None else np.asarray(x0_free, float).reshape(-1)
    if xf.shape != (shoot.n_free,):
        raise ValueError(f"x0_free must have {shoot.n_free} entries")
    parts = [xf, lam0, nu]
    if k.FREE_FINAL_TIME:
        if tf is None:
            raise ValueError("the final time is free: pass a guess for tf")
        parts.append([float(tf)])
    elif tf is not None:
        raise ValueError("the final time is fixed by the problem")
    return np.concatenate(parts)


def unpack(
    shoot: "Shooting", v: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """``(x0, lam0, nu, tf)`` from ``v``; ``x0`` is the full initial state.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : ArrayLike
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]
        The initial states, the initial costates, the multipliers and the final time.
    """
    k = shoot.kernels
    v = np.asarray(v, dtype=float).reshape(-1)
    if v.shape != (shoot.n_unknowns,):
        raise ValueError(f"v must have {shoot.n_unknowns} entries")
    m, n = shoot.n_free, k.N_STATES
    x0 = shoot.x0.copy()
    x0[shoot.free_states] = v[:m]
    lam0 = v[m:m + n]
    nu = v[m + n:m + n + k.N_MULTIPLIERS]
    if k.FREE_FINAL_TIME:
        return x0, lam0, nu, float(v[m + n + k.N_MULTIPLIERS])
    assert shoot.fixed_tf is not None, "a fixed final time is set with the parameters"
    return x0, lam0, nu, shoot.fixed_tf


def with_params(shoot: S, params: ArrayLike) -> S:
    """A copy at other parameters, with what they set computed again: the initial
    time, a fixed final time and the fixed initial state (unless it was given).

    Parameters
    ----------
    shoot : S
        The shooting problem.
    params : ArrayLike
        Parameter values.

    Returns
    -------
    S
        The copy.
    """
    import copy
    out = copy.copy(shoot)
    k = shoot.kernels
    out.params = np.asarray(params, dtype=float).reshape(-1)
    out.t0, out.fixed_tf = fixed_times(k, out.params)
    if not shoot._x0_given:
        x = k.initial_state(out.params)
        x[shoot.free_states] = 0.0
        out.x0 = x
    return out
