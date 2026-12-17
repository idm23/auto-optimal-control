"""Evaluating and solving a structure."""

import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, NoReturn

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.evaluations import check_deadline
from auto_optimal_control.arcs.event_evaluation import EventEvaluation
from auto_optimal_control.arcs.minpack import solve_root
from auto_optimal_control.arcs.records import (
    Columns,
    Evaluation,
    Linearization,
    M,
    MemoKey,
    RootBudget,
    Segment,
    SegmentStart,
    ShootingError,
    ShootingSolution,
)
from auto_optimal_control.arcs.sequence_evaluation import evaluate_in_sequence

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def evaluate(shoot: "MultiArcShooting", v: ArrayLike, *, record: bool = False) -> Evaluation:
    """One evaluation of the residual, with the arcs it integrates.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : ArrayLike
        The unknowns.
    record : bool, default False
        Integrate the running cost too.

    Returns
    -------
    Evaluation
        The residual and the segments.
    """
    check_deadline()
    v = np.asarray(v, dtype=float)
    if shoot.structure.in_sequence:
        return evaluate_in_sequence(shoot, v, None, record)[0]
    out, _ = EventEvaluation(shoot, v, None, record).run()
    if not record:
        # The checks sample the extremal at the iterate Newton stopped at, whose
        # residual was the last evaluated: they reuse its segments.
        shoot.last_evaluation = (shoot.memo_key(v), out)
    return out


def linearize(
    shoot: "MultiArcShooting", v: ArrayLike, *, start_states: Sequence[int] = (), with_params: bool = False,
) -> Linearization:
    """An evaluation with its exact Jacobian, and further columns after the unknowns'.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : ArrayLike
        The unknowns.
    start_states : Sequence[int], default ()
        Fixed initial states to differentiate in too (the STM has them: no integration).
    with_params : bool, default False
        Differentiate in the parameters too (``dz/dp`` on every segment, Lemmas RP and PS).

    Returns
    -------
    Linearization
        The evaluation, the Jacobian and the derivatives each segment starts from.
    """
    check_deadline()
    v = np.asarray(v, dtype=float)
    columns = Columns(shoot.n_unknowns, tuple(start_states), shoot.kernels.N_PARAMS if with_params else 0)
    starts: list[SegmentStart] = []
    if shoot.structure.in_sequence:
        evaluation, jac = evaluate_in_sequence(shoot, v, columns)
    else:
        walk = EventEvaluation(shoot, v, columns)
        evaluation, jac = walk.run()
        starts = walk.starts
    assert jac is not None, "evaluated with columns"
    return Linearization(evaluation, jac, starts)


def recent_segments(shoot: "MultiArcShooting", v: NDArray[np.float64]) -> list[Segment]:
    """The segments of an evaluation at ``v``: the last one's when that was at ``v``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    list[Segment]
        The segments.
    """
    last = shoot.last_evaluation
    if last is not None and not shoot.structure.in_sequence and last[0] == shoot.memo_key(v):
        return last[1].segments
    return evaluate(shoot, v).segments


def with_nodes(
    shoot: "MultiArcShooting", v: NDArray[np.float64], z_nodes: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``v`` (from :meth:`pack_arcs`, or with nodes already) with the node unknowns set.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    z_nodes : NDArray[np.float64] | None, default None
        The nodes' states and costates ``(n_nodes, 2 n)``, in time order; by default each
        node takes the value a forward sweep from ``v`` reaches there.

    Returns
    -------
    NDArray[np.float64]
        The unknowns.
    """
    at = shoot.layout
    full = np.concatenate([np.asarray(v, dtype=float).reshape(-1)[:at.n_arcs_end], np.zeros(at.n_nodes * at.n_node)])
    if not at.n_nodes:
        return full
    if z_nodes is None:
        sweep = EventEvaluation(shoot, full, None, sweep=True)
        sweep.run()
        z_nodes = np.array(sweep.reached)
    full[at.n_arcs_end:] = np.asarray(z_nodes, dtype=float).reshape(-1)
    return full


def parameter_jacobian(
    shoot: "MultiArcShooting", v: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(R(v), dR/dv, dR/dp)``, both derivatives exact.

    The parameters' columns are carried through the evaluation with the unknowns'
    (Lemmas RP and PS: ``Psi`` on every segment, the jumps' ``N_xp``, each junction
    row's own parameter gradient, the boundary kernel's ``dR/dp``, and the symbolic
    start, initial and fixed final times).

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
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
    at = shoot.linearize(v, with_params=True)
    n = shoot.n_unknowns
    return at.residual, at.jacobian[:, :n], at.jacobian[:, n:]


def residual(shoot: "MultiArcShooting", v: ArrayLike) -> NDArray[np.float64]:
    """The residual ``R(v)``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : ArrayLike
        The unknowns.

    Returns
    -------
    NDArray[np.float64]
        The residual.
    """
    return shoot.evaluate(v).residual


def residual_jacobian(shoot: "MultiArcShooting", v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The residual and its exact Jacobian; ``observer`` sees each evaluation.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : ArrayLike
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The residual and its Jacobian.
    """
    at = shoot.linearize(v)
    if shoot.observer is not None:
        shoot.observer(np.asarray(v, dtype=float), at.residual)
    return at.residual, at.jacobian


def guess_multipliers(
    shoot: "MultiArcShooting", lam0: ArrayLike, tf: float | None = None, x0_free: ArrayLike | None = None,
) -> NoReturn:
    """Not available with arcs: :meth:`from_penalty` and :meth:`from_smoothed` give starting points.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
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
    shoot: "MultiArcShooting", guess: NDArray[np.float64], tol: float = 1e-10, max_steps: int = 80,
    max_seconds: float = np.inf,
) -> ShootingSolution:
    """Levenberg-Marquardt with the exact Jacobian and scaled columns: for node problems.

    A step counts only if it lowers ``||R||``; a step that fails to propagate
    or puts events out of order raises the damping instead. With hundreds of
    unknowns this is what keeps a guess with large defects from diverging,
    where ``"hybr"``'s Broyden updates do not. Returns a ``ShootingSolution``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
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
        res, jac = shoot.residual_jacobian(v)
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
            r_t = shoot.residual(v + dv)
            trial = float(np.linalg.norm(r_t))
        except failures:
            trial = float("inf")
        if np.isfinite(trial) and trial < 0.5 * err:
            v = v + dv
            res, jac = shoot.residual_jacobian(v)
            err = float(np.linalg.norm(res))
            continue
        moved = False
        for _ in range(24):
            aug = np.vstack([a, np.sqrt(damping) * np.eye(a.shape[1])])
            dv = np.linalg.lstsq(aug, np.concatenate([-res, np.zeros(a.shape[1])]), rcond=None)[0] / scale
            try:
                r_t = shoot.residual(v + dv)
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
        res, jac = shoot.residual_jacobian(v)
        err = float(np.linalg.norm(res))
    x0, lam0, nu, tf = shoot.unpack(v)
    violation = 0.0
    if err < tol:
        try:
            violation = shoot.max_violation(v)
        except failures:
            err = violation = float("inf")
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=err, success=err < tol, nfev=steps, result=None,
                            max_violation=violation)


def solve_structure_rows(
    shoot: "MultiArcShooting",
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
    shoot : MultiArcShooting
        The shooting problem.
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
        method = "lm" if shoot.kernels.N_SWITCHING else "hybr"
    sol = solve_root(shoot, guess, method=method, tol=tol, budget=budget)
    if sol.success or not np.isfinite(sol.residual_norm) or sol.residual_norm > 1e-3:
        return sol
    v, best, steps = sol.v, sol.residual_norm, 0
    for step in range(1, 21):
        steps = step
        try:
            res, jac = shoot.residual_jacobian(v)
            w = v - np.linalg.lstsq(jac, res, rcond=None)[0]
            err = float(np.linalg.norm(shoot.residual(w)))
        except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            shoot.count_failure(exc)
            break
        if not err < best:
            break
        v, best = w, err
        if best < tol:
            break
    if best >= sol.residual_norm:
        return sol
    x0, lam0, nu, tf = shoot.unpack(v)
    violation = 0.0
    if best < tol:
        try:
            violation = shoot.max_violation(v)
        except (ShootingError, RuntimeError, ValueError):
            best = violation = float("inf")
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=best, success=best < tol,
                            nfev=sol.nfev + 2 * steps, result=sol.result,
                            max_violation=violation)


def cost(shoot: "MultiArcShooting", v: NDArray[np.float64]) -> float:
    """The running cost integrated over every arc.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    from auto_optimal_control.kernels.sampled import running_cost

    return running_cost(s.flow for s in shoot.evaluate(v, record=True).segments)


def memo_key(
    shoot: "MultiArcShooting", v: NDArray[np.float64], *extra: Hashable,
) -> MemoKey:
    """What an evaluation at ``v`` depends on: ``v``, the parameters, the
    instance's scalar settings and the class switches (``*_default``).

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    *extra : Hashable
        What else the value depends on.

    Returns
    -------
    MemoKey
        The key.
    """
    own = tuple(sorted((k, val) for k, val in vars(shoot).items()
                       if not k.startswith("_memo") and isinstance(val, (bool, int, float, str))))
    switches = tuple(sorted((k, val) for k, val in vars(type(shoot)).items()
                            if k.endswith("_default")))
    return (np.asarray(v, dtype=float).tobytes(), np.asarray(shoot.params, dtype=float).tobytes(), own, switches,
            *extra)


def memoized(
    shoot: "MultiArcShooting",
    name: str,
    key: MemoKey,
    compute: Callable[[], M],
    size: int = 4,
) -> M:
    """``compute()``, or its value from a recent call with the same ``key``. Arrays
    in the value are made read-only, so a caller cannot change it for the next.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    name : str
        What is computed.
    key : MemoKey
        What it depends on (:meth:`memo_key`).
    compute : Callable[[], M]
        Computes it.
    size : int, default 4
        How many values are kept.

    Returns
    -------
    M
        The value.
    """
    store: dict[MemoKey, M] = shoot.__dict__.setdefault("_memo_" + name, {})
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
