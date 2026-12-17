"""Evaluating and solving a structure."""

import time
from collections.abc import Callable, Hashable
from dataclasses import is_dataclass
from typing import (
    TYPE_CHECKING,
    Literal,
    NoReturn,
    overload,
)

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.evaluations import check_deadline
from auto_optimal_control.arcs.event_evaluation import evaluate_events
from auto_optimal_control.arcs.minpack import solve_root
from auto_optimal_control.arcs.records import M, MemoKey, RootBudget, Segment, ShootingError, ShootingSolution
from auto_optimal_control.arcs.sequence_evaluation import evaluate_in_sequence

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def parameter_jacobian(
    self: "MultiArcShooting", v: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(R(v), dR/dv, dR/dp)``, both derivatives exact.

    The parameters' columns are carried through the evaluation with the unknowns'
    (Lemmas RP and PS: ``Psi`` on every segment, the jumps' ``N_xp``, each junction
    row's own parameter gradient, the boundary kernel's ``dR/dp``, and the symbolic
    start, initial and fixed final times).

    Parameters
    ----------
    v : ArrayLike
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The residual and its two Jacobians.

    Raises
    ------
    ShootingError
        For what it does not cover: singular arcs, switches, held bang-bang controls, and riding past an edge.
    """
    saved = self.param_columns
    self.param_columns = True
    try:
        res, jac, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
    finally:
        self.param_columns = saved
        self._param_offset = None
    po = self.n_unknowns + len(self.start_columns)
    return res, jac[:, :self.n_unknowns], jac[:, po:]


@overload
def evaluate(
    self: "MultiArcShooting", v: NDArray[np.float64], jac: Literal[True], record: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Segment]]: ...
@overload
def evaluate(
    self: "MultiArcShooting", v: NDArray[np.float64], jac: Literal[False], record: bool = False,
) -> tuple[NDArray[np.float64], None, list[Segment]]: ...
@overload
def evaluate(
    self: "MultiArcShooting", v: NDArray[np.float64], jac: bool, record: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]: ...
def evaluate(
    self: "MultiArcShooting", v: NDArray[np.float64], jac: bool, record: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
    """``(R(v), dR/dv when jac else None, the segments)`` of one evaluation.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    jac : bool
        Compute the Jacobian.
    record : bool, default False
        Keep the segments' trajectories.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]
        The residual, the Jacobian and the segments.
    """
    check_deadline()
    if not self._legacy:
        return evaluate_events(self, v, jac, record)
    return evaluate_in_sequence(self, v, jac, record)


def residual(self: "MultiArcShooting", v: ArrayLike) -> NDArray[np.float64]:
    """The residual ``R(v)``.

    Parameters
    ----------
    v : ArrayLike
        The unknowns.

    Returns
    -------
    NDArray[np.float64]
        The residual.
    """
    return self._evaluate(np.asarray(v, dtype=float), jac=False)[0]


def residual_jacobian(self: "MultiArcShooting", v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The residual and its exact Jacobian; ``observer`` sees each evaluation.

    Parameters
    ----------
    v : ArrayLike
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The residual and its Jacobian.
    """
    res, jac, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
    if self.observer is not None:
        self.observer(np.asarray(v, dtype=float), res)
    return res, jac


def guess_multipliers(
    self: "MultiArcShooting", lam0: ArrayLike, tf: float | None = None, x0_free: ArrayLike | None = None,
) -> NoReturn:
    """Not available with arcs: :meth:`from_penalty` and :meth:`from_smoothed` give starting points.

    Parameters
    ----------
    lam0 : ArrayLike
        Initial costates.
    tf : float | None, default None
        The final time, when it is free.
    x0_free : ArrayLike | None, default None
        The free initial states.

    Raises
    ------
    NotImplementedError
        Always.
    """
    raise NotImplementedError("use MultiArcShooting.from_penalty or from_smoothed for a "
                              "starting point")


def solve_damped(
    self: "MultiArcShooting", guess: NDArray[np.float64], tol: float = 1e-10, max_steps: int = 80,
    max_seconds: float = np.inf,
) -> ShootingSolution:
    """Levenberg-Marquardt with the exact Jacobian and scaled columns: for node problems.

    A step counts only if it lowers ``||R||``; a step that fails to propagate
    or puts events out of order raises the damping instead. With hundreds of
    unknowns this is what keeps a guess with large defects from diverging,
    where ``"hybr"``'s Broyden updates do not. Returns a ``ShootingSolution``.

    Parameters
    ----------
    guess : NDArray[np.float64]
        The starting point.
    tol : float, default 1e-10
        The residual's norm at convergence.
    max_steps : int, default 80
        The most steps.
    max_seconds : float, default np.inf
        The longest time.

    Returns
    -------
    ShootingSolution
        The result.
    """
    v = np.asarray(guess, dtype=float).copy()
    failures = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)
    damping, steps = 1e-6, 0
    try:
        res, jac = self.residual_jacobian(v)
        err = float(np.linalg.norm(res))
    except failures:
        # no step is taken: the guess is returned, failed
        res, jac, err, max_steps = np.zeros(0), np.zeros((0, len(v))), float("inf"), 0
    if not np.isfinite(err):
        max_steps = 0
    deadline = time.perf_counter() + max_seconds
    for step in range(max_steps):
        steps = step
        if err < tol or time.perf_counter() > deadline:
            break
        scale = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        a = jac / scale
        # The minimum-norm Gauss-Newton step first: it converges fast even when the
        # rows are redundant (an arc riding into an end state on its limit).
        dv = np.zeros(len(v))
        try:
            dv = np.linalg.lstsq(a, -res, rcond=1e-8)[0] / scale
            r_t = self.residual(v + dv)
            trial = float(np.linalg.norm(r_t))
        except failures:
            trial = float("inf")
        if np.isfinite(trial) and trial < 0.5 * err:
            v = v + dv
            res, jac = self.residual_jacobian(v)
            err = float(np.linalg.norm(res))
            continue
        moved = False
        for _ in range(24):
            aug = np.vstack([a, np.sqrt(damping) * np.eye(a.shape[1])])
            dv = np.linalg.lstsq(aug, np.concatenate([-res, np.zeros(a.shape[1])]), rcond=None)[0] / scale
            try:
                r_t = self.residual(v + dv)
                trial = float(np.linalg.norm(r_t))
            except failures:
                damping *= 10
                continue
            if np.isfinite(trial) and trial < err:
                v, moved = v + dv, True
                damping = max(damping / 10, 1e-14)
                break
            damping *= 10
        if not moved:
            break
        res, jac = self.residual_jacobian(v)
        err = float(np.linalg.norm(res))
    x0, lam0, nu, tf = self.unpack(v)
    violation = 0.0
    if err < tol:
        try:
            violation = self._max_violation(v)
        except failures:
            err = violation = float("inf")
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                            residual_norm=err, success=err < tol, nfev=steps, result=None,
                            max_violation=violation)


def solve_structure_rows(
    self: "MultiArcShooting",
    guess: ArrayLike,
    method: str | None = None,
    tol: float = 1e-10,
    budget: RootBudget | None = None,
) -> ShootingSolution:
    """As :func:`solve_root` (:meth:`SingleShooting.solve`). ``method`` defaults to ``"hybr"``,
    or ``"lm"`` with bang-bang controls: there the control jumps at a
    junction, ``H`` continuity reads ``|S| = 0`` (a kink at the root) and
    the Broyden updates of ``"hybr"`` stall on it, while ``"lm"`` takes the
    exact Jacobian at every step. If MINPACK stops close to but short of
    ``tol`` (within 1e-3), plain Newton steps with the exact Jacobian finish
    the solve; with bang-bang controls the Jacobian carries the sign of
    ``S``, so each is Newton's step on the smooth ``S``.

    Parameters
    ----------
    guess : ArrayLike
        The starting point.
    method : str | None, default None
        ``"hybr"``, ``"lm"`` or ``None``.
    tol : float, default 1e-10
        The residual's norm at convergence.
    budget : RootBudget | None, default None
        The method's stopping rules.

    Returns
    -------
    ShootingSolution
        The result.
    """
    if method is None:
        method = "lm" if self.kernels.N_SWITCHING else "hybr"
    sol = solve_root(self, guess, method=method, tol=tol, budget=budget)
    if sol.success or not np.isfinite(sol.residual_norm) or sol.residual_norm > 1e-3:
        return sol
    v, best, steps = sol.v, sol.residual_norm, 0
    for step in range(1, 21):
        steps = step
        try:
            res, jac = self.residual_jacobian(v)
            w = v - np.linalg.lstsq(jac, res, rcond=None)[0]
            err = float(np.linalg.norm(self.residual(w)))
        except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self._failed(exc)
            break
        if not err < best:
            break
        v, best = w, err
        if best < tol:
            break
    if best >= sol.residual_norm:
        return sol
    x0, lam0, nu, tf = self.unpack(v)
    violation = 0.0
    if best < tol:
        try:
            violation = self._max_violation(v)
        except (ShootingError, RuntimeError, ValueError):
            best = violation = float("inf")
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                            residual_norm=best, success=best < tol,
                            nfev=sol.nfev + 2 * steps, result=sol.result,
                            max_violation=violation)


def cost(self: "MultiArcShooting", v: NDArray[np.float64]) -> float:
    """The running cost integrated over every arc.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    from auto_optimal_control.kernels.sampled import running_cost

    _, _, segs = self._evaluate(np.asarray(v, dtype=float), jac=False, record=True)
    return running_cost(r for *_, r in segs)


def memo_key(
    self: "MultiArcShooting", v: NDArray[np.float64], *extra: Hashable,
) -> MemoKey:
    """What an evaluation at ``v`` depends on: ``v``, the parameters, the
    instance's scalar settings and the class switches (``*_default``).

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    *extra : Hashable
        What else the value depends on.

    Returns
    -------
    MemoKey
        The key.
    """
    own = tuple(sorted((k, val) for k, val in vars(self).items()
                       if not k.startswith("_memo") and isinstance(val, (bool, int, float, str))))
    switches = tuple(sorted((k, val) for k, val in vars(type(self)).items()
                            if k.endswith("_default")))
    return (np.asarray(v, dtype=float).tobytes(), np.asarray(self.params, dtype=float).tobytes(), own, switches,
            *extra)


def memoized(
    self: "MultiArcShooting",
    name: str,
    key: MemoKey,
    compute: Callable[[], M],
    size: int = 4,
) -> M:
    """``compute()``, or its value from a recent call with the same ``key``. Arrays
    in the value are made read-only, so a caller cannot change it for the next.

    Parameters
    ----------
    name : str
        What is computed.
    key : MemoKey
        What it depends on (:meth:`_memo_key`).
    compute : Callable[[], M]
        Computes it.
    size : int, default 4
        How many values are kept.

    Returns
    -------
    M
        The value.
    """
    store: dict[MemoKey, M] = self.__dict__.setdefault("_memo_" + name, {})
    if key in store:
        return store[key]
    out = compute()
    for val in (vars(out).values() if is_dataclass(out) else
                [x for item in out for x in (item if isinstance(item, tuple) else (item,))]):
        if isinstance(val, np.ndarray):
            val.setflags(write=False)
    if len(store) >= size:
        store.pop(next(iter(store)))
    store[key] = out
    return out
