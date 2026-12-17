"""Root finding on a shooting's residual: MINPACK, the chord method, Newton, multistart."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import ShootingError, ShootingSolution

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import NewtonSystem


def solve_chord(
    shoot: "NewtonSystem",
    guess: NDArray[np.float64],
    tol: float = 1e-10,
    max_iterations: int = 12,
    contraction: float = 0.5,
    reject_theta: float | None = None,
    jacobian: NDArray[np.float64] | None = None,
) -> ShootingSolution:
    """Newton with one Jacobian reused while the residual falls by ``contraction``.

    On a path with a good predictor a step needs one Jacobian and a few
    residuals, and a hopeless one stops after a fresh Jacobian fails to
    contract, where a quasi-Newton iteration would use its whole budget.
    Returns a ``ShootingSolution`` (``max_violation`` is not computed).

    The solution carries ``contraction``: Newton's first contraction from the guess,
    ``theta = ||J^-1 R(v1)|| / ||J^-1 R(v0)||`` with the Jacobian at the guess (the
    affine-covariant estimate of half the Kantorovich quantity ``omega ||dv0||``;
    Deuflhard 2004, sec. 2.1). With ``reject_theta``, a first step that contracts
    less than that (or does not propagate) ends the iteration at the guess, with
    ``too_far`` set: a continuation reads this as a step too long for Newton.

    Rule R61 (Lemma AC, carried Jacobian): ``jacobian``, a Jacobian from a nearby
    point (the last solve of a path), starts the chord in place of a fresh one; the
    tests that refresh a chord's Jacobian (a contraction above 1/4, or none) refresh
    it. Not with ``reject_theta``, whose test needs Newton's own contraction. The
    solution carries ``jacobian``, the last Jacobian factored.

    Parameters
    ----------
    shoot : NewtonSystem
        The shooting problem.
    guess : NDArray[np.float64]
        The starting point.
    tol : float, default 1e-10
        The residual's norm at convergence.
    max_iterations : int, default 12
        The most Newton steps.
    contraction : float, default 0.5
        How much the residual must fall per step to keep the Jacobian.
    reject_theta : float | None, default None
        First contraction above which the solve ends at once.
    jacobian : NDArray[np.float64] | None, default None
        The Jacobian to start with (default: a fresh one).

    Returns
    -------
    ShootingSolution
        The result.
    """
    from scipy.linalg import lu_factor, lu_solve
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    fresh = True
    if (jacobian is not None and reject_theta is None
            and np.shape(jacobian) == (len(v), len(v))):
        try:
            res = shoot.residual(v)
        except (ShootingError, RuntimeError, ValueError) as exc:
            shoot.count_failure(exc)
            return shoot.failed_start(v, nfev)
        jac, fresh = jacobian, False
    else:
        start = shoot.try_evaluation(v)
        if start is None:
            return shoot.failed_start(v, nfev)
        res, jac = start
    err = float(np.linalg.norm(res))
    lu = None if not np.isfinite(err) else lu_factor(jac)
    theta, first = None, True
    for _ in range(max_iterations):
        if err < tol or lu is None:
            break
        dv = lu_solve(lu, -res)
        if not np.all(np.isfinite(dv)):
            break
        r_t = shoot.safe_residual(v + dv)
        nfev += 1
        trial = float(np.linalg.norm(r_t))
        if first:
            first = False
            size = float(np.linalg.norm(dv))
            if np.isfinite(trial) and trial < tol:
                # Converged in one step: the corrections are at the integration's
                # noise, where their ratio says nothing; the residuals' ratio is a
                # bound on theta's order.
                theta = trial / err
            elif np.isfinite(trial) and size > 0:
                theta = float(np.linalg.norm(lu_solve(lu, -r_t))) / size
            elif size > 0:
                theta = float("inf")
            if reject_theta is not None and theta is not None and not theta <= reject_theta:
                sol = shoot.chord_result(v, err, nfev)
                sol.contraction, sol.too_far, sol.jacobian = theta, True, jac
                return sol
            if (shoot.theta_abort is not None and fresh and theta is not None
                    and not theta <= shoot.theta_abort):
                # Rule R63 (Lemma AC 5): no damping the chord tries (down to 1/16) can
                # pass its monotonicity test at this contraction: the solve ends here.
                sol = shoot.chord_result(v, err, nfev)
                sol.contraction, sol.too_far, sol.jacobian = theta, False, jac
                sol.hopeless = True
                return sol
        ratio = natural_ratio(lu, r_t, dv) if shoot.natural_monotonicity else None
        contracts = ratio < contraction if ratio is not None else trial < contraction * err
        if np.isfinite(trial) and (trial < tol or contracts):
            if (ratio is not None and trial >= tol and ratio > 0.25
                    and not shoot.chord_updates):
                # Lemma AC (3): the chord contracts linearly, by about the ratio, so
                # above 1/4 it would not reach the tolerance in its iterations: a
                # fresh Jacobian at the accepted point, for Newton's quadratic rate.
                fresh_rj = shoot.try_evaluation(v + dv)
                nfev += 1
                if fresh_rj is None:
                    break
                v, fresh = v + dv, True
                res, jac = fresh_rj
                err = float(np.linalg.norm(res))
                lu = lu_factor(jac)
                continue
            if shoot.chord_updates == "broyden":
                # Broyden's update: the secant condition J dv = dR at the cost of one
                # rank-one correction and a small LU, where a fresh Jacobian costs a
                # sensitivity integration (most of it on boundary arcs).
                jac = jac + np.outer((r_t - res) - jac @ dv, dv) / float(dv @ dv)
                lu = lu_factor(jac)
            v, res, err, fresh = v + dv, r_t, trial, False
            continue
        if fresh:
            # Backtrack along the fresh Newton direction before giving up.
            step, moved = 0.5, False
            for _ in range(4):
                r_t = shoot.safe_residual(v + step * dv)
                nfev += 1
                trial = float(np.linalg.norm(r_t))
                # Deuflhard's restricted monotonicity test, in the natural norm with
                # R55 (the simplified correction against the full Newton correction)
                if np.isfinite(trial) and (
                        natural_ratio(lu, r_t, dv) < 1 - 0.25 * step
                        if shoot.natural_monotonicity else trial < (1 - 0.25 * step) * err):
                    v, res, err, moved = v + step * dv, r_t, trial, True
                    break
                step *= 0.5
            if not moved:
                break
            fresh_rj = shoot.try_evaluation(v)
            nfev += 1
            if fresh_rj is None:
                break
            res, jac = fresh_rj
            lu = lu_factor(jac)
            continue
        fresh_rj = shoot.try_evaluation(v)
        nfev += 1
        if fresh_rj is None:
            break
        res, jac = fresh_rj
        lu, fresh = lu_factor(jac), True
    sol = shoot.chord_result(v, err, nfev, tol)
    sol.contraction, sol.too_far, sol.jacobian = theta, False, jac
    return sol


def natural_ratio(
    lu: tuple[NDArray[np.float64], NDArray[np.int32 | np.int64]], r: NDArray[np.float64], dv: NDArray[np.float64],
) -> float:
    """``||J^-1 R|| / ||dv||`` with ``J`` factored in ``lu`` (Lemma AC): the simplified
    Newton correction at a trial point against the correction that led there.

    Parameters
    ----------
    lu : tuple[NDArray[np.float64], NDArray[np.int32 | np.int64]]
        The factored Jacobian.
    r : NDArray[np.float64]
        The residual at the trial point.
    dv : NDArray[np.float64]
        The correction that led there.

    Returns
    -------
    float
        The ratio.
    """
    from scipy.linalg import lu_solve
    bar = lu_solve(lu, -r)
    size = float(np.linalg.norm(dv))
    if not (np.all(np.isfinite(bar)) and size > 0):
        return float("inf")
    return float(np.linalg.norm(bar)) / size


def solve_newton(
    shoot: "NewtonSystem", guess: NDArray[np.float64], tol: float = 1e-10, max_iterations: int = 5,
    polish: int = 1,
) -> ShootingSolution:
    """Newton's method with a fresh Jacobian at every step, for a guess already
    close to a solution (a path solution handed to the exact problem).

    Every residual is the one evaluated with the Jacobian, the same one MINPACK
    judges convergence by: the residual alone is integrated without the
    sensitivities and can sit a little above it. A step counts only if it lowers
    ``||R||``; the iteration stops at the first that does not. Once below ``tol``,
    ``polish`` more steps are taken (convergence is quadratic there), so the answer
    is as tight as the integration allows rather than just inside ``tol``. Returns
    a ``ShootingSolution`` (``max_violation`` is not computed).

    Parameters
    ----------
    shoot : NewtonSystem
        The shooting problem.
    guess : NDArray[np.float64]
        The starting point.
    tol : float, default 1e-10
        The residual's norm at convergence.
    max_iterations : int, default 5
        The most Newton steps.
    polish : int, default 1
        Steps taken once below ``tol``.

    Returns
    -------
    ShootingSolution
        The result.
    """
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    start = shoot.try_evaluation(v)
    if start is None:
        return shoot.failed_start(v, nfev)
    res, jac = start
    err = float(np.linalg.norm(res))
    extra = polish
    for _ in range(max_iterations + polish):
        if not np.isfinite(err):
            break
        if err < tol:
            if extra <= 0:
                break
            extra -= 1
        try:
            dv = np.linalg.solve(jac, -res)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dv)):
            break
        trial_rj = shoot.try_evaluation(v + dv)
        nfev += 1
        if trial_rj is None:
            break
        r_t, jt = trial_rj
        trial = float(np.linalg.norm(r_t))
        if not (np.isfinite(trial) and trial < err):
            break
        v, res, jac, err = v + dv, r_t, jt, trial
    return shoot.chord_result(v, err, nfev, tol)


def solve_line_newton(
    shoot: "NewtonSystem", guess: NDArray[np.float64], tol: float = 1e-10, max_iterations: int = 12,
    max_halvings: int = 8,
) -> ShootingSolution:
    """Newton's method with a fresh Jacobian at every accepted iterate and a
    backtracking line search on the residual alone (Armijo's test on ``||R||``).

    The Newton direction descends ``||R||^2`` wherever the Jacobian is nonsingular,
    so halving it finds a decrease unless the model is wrong at every length (the
    guess is outside Newton's radius in the direction itself). A trial that fails to
    propagate counts as no decrease. The Jacobian is evaluated only where a step is
    taken, and convergence is judged by the residual evaluated with it, as MINPACK
    judges. Returns a ``ShootingSolution`` (``max_violation`` is not computed).

    Parameters
    ----------
    shoot : NewtonSystem
        The shooting problem.
    guess : NDArray[np.float64]
        The starting point.
    tol : float, default 1e-10
        The residual's norm at convergence.
    max_iterations : int, default 12
        The most Newton steps.
    max_halvings : int, default 8
        The most halvings of a step.

    Returns
    -------
    ShootingSolution
        The result.
    """
    v = np.asarray(guess, dtype=float).copy()
    nfev = 1
    start = shoot.try_evaluation(v)
    if start is None:
        return shoot.failed_start(v, nfev)
    res, jac = start
    err = float(np.linalg.norm(res))
    for _ in range(max_iterations):
        if not np.isfinite(err) or err < tol:
            break
        try:
            dv = np.linalg.lstsq(jac, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dv)):
            break
        lam, moved = 1.0, False
        for _ in range(max_halvings):
            nfev += 1
            try:
                trial = float(np.linalg.norm(shoot.residual(v + lam * dv)))
            except (ShootingError, RuntimeError, ValueError, FloatingPointError):
                trial = np.inf
            if np.isfinite(trial) and trial < (1.0 - 1e-4 * lam) * err:
                moved = True
                break
            lam *= 0.5
        if not moved:
            break
        step = shoot.try_evaluation(v + lam * dv)
        nfev += 1
        if step is None:
            break
        v = v + lam * dv
        res, jac = step
        err = float(np.linalg.norm(res))
    return shoot.chord_result(v, err, nfev, tol)
