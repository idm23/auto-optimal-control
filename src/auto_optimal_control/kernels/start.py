"""Where a motion starts: its fixed states, how they move with the parameters, and ``z0``."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.kernels.lambdified import lambdify_values
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from auto_optimal_control.kernels.library import Kernels


def initial_state(self: "Kernels", params: ArrayLike = ()) -> NDArray[np.float64]:
    """The fixed initial state, with NaN for free components.

    Parameters
    ----------
    params : ArrayLike, default ()
        Parameter values.

    Returns
    -------
    NDArray[np.float64]
        The state.
    """
    # A solve asks often (every shooting built), and subs is slow even on a symbol,
    # so the expressions are compiled once, on first use.
    if self._initial_state_fn is None:
        problem = self.system.problem
        exprs = [substitute(sp.sympify(problem.initial_state[s]), {problem.time: problem.initial_time})
                 if s in problem.initial_state else sp.nan for s in self.system.states]
        self._initial_state_fn = lambdify_values(list(self.system.params), exprs)
    values = np.asarray(params, dtype=float).reshape(-1)
    return self._initial_state_fn(*values)


def start_gradients(
    self: "Kernels", params: ArrayLike = (),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """How the fixed initial state and the initial and final times move with the parameters.

    From the symbolic expressions: rows of zeros for free initial states, and zeros for a
    free final time.

    Parameters
    ----------
    params : ArrayLike, default ()
        Parameter values.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ``dx0/dp``, ``dt0/dp`` and ``dtf/dp``.
    """
    if self._start_gradients_fn is None:
        problem = self.system.problem
        ps = list(self.system.params)
        t0 = sp.sympify(problem.initial_time)
        rows = [substitute(sp.sympify(problem.initial_state[s]), {problem.time: t0})
                if s in problem.initial_state else sp.Integer(0) for s in self.system.states]
        tf = sp.Integer(0) if self.FREE_FINAL_TIME else sp.sympify(problem.final_time)
        # dx0/dp row by row, then dt0/dp and dtf/dp: one array, split below
        exprs = [*(sp.diff(e, q) for e in rows for q in ps), *(sp.diff(t0, q) for q in ps),
                 *(sp.diff(tf, q) for q in ps)]
        self._start_gradients_fn = lambdify_values(ps, exprs)
    n, np_ = len(self.system.states), len(self.system.params)
    values = np.asarray(params, dtype=float).reshape(-1)
    out = self._start_gradients_fn(*values) if np_ else np.zeros(0)
    return (out[:n * np_].reshape(n, np_), out[n * np_:(n + 1) * np_].copy(), out[(n + 1) * np_:].copy())


def full_start(
    self: "Kernels", lam0: NDArray[np.float64], params: Sequence[float] = (), x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """``[x0, lam0]``; ``x0`` defaults to the problem's fixed initial state.

    Parameters
    ----------
    lam0 : NDArray[np.float64]
        Initial costates.
    params : Sequence[float], default ()
        Parameter values.
    x0 : ArrayLike | None, default None
        Initial states (default: the problem's fixed ones).

    Returns
    -------
    NDArray[np.float64]
        ``[x0, lam0]``.

    Raises
    ------
    ValueError
        If ``x0`` has free components, or its length differs from ``lam0``'s.
    """
    x = self.initial_state(params) if x0 is None else np.asarray(x0, dtype=float)
    lam = np.asarray(lam0, dtype=float)
    if np.isnan(x).any():
        raise ValueError("x0 has free components; pass x0 explicitly")
    if x.shape != lam.shape:
        raise ValueError(f"x0 and lam0 must both have {len(self.system.states)} entries")
    return np.concatenate([x, lam])
