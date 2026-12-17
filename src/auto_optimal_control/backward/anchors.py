"""Extremals grown from an anchor: a point on a limit where an arc is born."""

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import ShootingError
from auto_optimal_control.backward.records import FAILURES, RejectedError
from auto_optimal_control.kernels.kernel_types import ArcFailure

if TYPE_CHECKING:
    from auto_optimal_control.generation import ExtremalGenerator


def entry_rows(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], gap: bool = False,
) -> NDArray[np.float64]:
    """The conditions for ``(t, z)`` to be an entry onto limit ``c``: ``g = 0``,
    the arrival (tangential, or ``H`` continuous when a control may jump) and
    ``H = 0`` when the final time is free.

    With ``gap`` the arrival row is ``H(u_b) - H(u*) >= 0``, which vanishes
    exactly when the free control already rides the limit. Unlike
    ``dg/dt`` it still moves with the costates while that control is
    saturated, where ``dg/dt`` is flat.

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.
    gap : bool, default False
        Use the Hamiltonian's gap for the arrival.

    Returns
    -------
    NDArray[np.float64]
        The conditions, zero at an entry.
    """
    k, p = self.kernels, self.params
    rows = [float(k.constraint(t, z, p)[c])]
    if self.regular and gap:
        d = float(k.boundary_hamiltonian(c, t, z, p) - k.hamiltonian(t, z, p))
        rows.append(max(d, 0.0))
    elif self.regular:
        rows.append(float(np.atleast_1d(k.constraint_rate(t, z, p))[c]))
    else:
        rows.append(float(k.hamiltonian(t, z, p) - k.boundary_hamiltonian(c, t, z, p)))
    if self.free_time:
        rows.append(float(k.hamiltonian(t, z, p)))
    return np.array(rows)


def limit_gradient(self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
    """``dg_c/dx`` at ``(t, z)``, exact (the tangency kernel's first row).

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.

    Returns
    -------
    NDArray[np.float64]
        The gradient.
    """
    k = self.kernels
    return np.asarray(k.tangency_first(c, t, z, self.params)[1], dtype=float)[0]


def rate_gradient(self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
    """``d/dz`` of ``dg_c/dt = g_x . f`` along the free flow at ``(t, z)``, exact:
    ``g_x A_x + (g_xx f)`` on the states, ``g_x A_lambda`` on the costates.

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.

    Returns
    -------
    NDArray[np.float64]
        The gradient.
    """
    k, p = self.kernels, self.params
    n = k.N_STATES
    _, n_x, n_xx, _ = k.tangency_gradient(c, t, z, p)
    if k.N_MODES:
        arc = k.initial_arc(t, z, p)
        f, a = k.rhs_arc(t, z, p, arc), k.jacobian(t, z, p, arc=arc)
    else:
        f, a = k.rhs(t, z, p), k.jacobian(t, z, p)
    gx = np.asarray(n_x, dtype=float)[0]
    out = gx @ np.asarray(a, dtype=float)[:n]
    out[:n] += np.asarray(n_xx, dtype=float)[0] @ np.asarray(f, dtype=float)[:n]
    return out


def entry_jacobian(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], gap: bool = False,
) -> NDArray[np.float64]:
    """``d/dz`` of :meth:`_entry_rows`, exact from the generated gradients.

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.
    gap : bool, default False
        Use the Hamiltonian's gap for the arrival.

    Returns
    -------
    NDArray[np.float64]
        The Jacobian.
    """
    k, p = self.kernels, self.params
    n = k.N_STATES
    g = np.zeros(2 * n)
    g[:n] = self._limit_gradient(c, t, z)
    rows = [g]
    h_z = np.asarray(k.hamiltonian_gradient(t, z, p)[1], dtype=float)
    if self.regular and gap:
        d = float(k.boundary_hamiltonian(c, t, z, p) - k.hamiltonian(t, z, p))
        hbz = np.asarray(k.hamiltonian_gradient(t, z, p, boundary=c)[1], dtype=float)
        rows.append(hbz - h_z if d > 0.0 else np.zeros(2 * n))
    elif self.regular:
        rows.append(self._rate_gradient(c, t, z))
    else:
        rows.append(h_z - np.asarray(k.hamiltonian_gradient(t, z, p, boundary=c)[1],
                                     dtype=float))
    if self.free_time:
        rows.append(h_z)
    return np.array(rows)


def construct_anchor(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], iterations: int = 60,
) -> NDArray[np.float64]:
    """An entry onto limit ``c`` built in steps, for a continuous control law.

    The state is moved onto the limit; the control that rides it there (at
    the drawn costates) is the target, which must lie strictly inside its
    bounds; then costates are found whose free control *is* that target, on
    ``H = 0``. A free control that rides the limit has ``dg/dt = 0``: the
    entry is tangential. Each step is smooth with simple roots, because
    nothing is saturated.

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.
    iterations : int, default 60
        The most Newton steps.

    Returns
    -------
    NDArray[np.float64]
        The states and costates at the entry.
    """
    k, p, n = self.kernels, self.params, self.kernels.N_STATES
    x, lam = z[:n].copy(), z[n:].copy()
    # 1. The state onto g_c = 0, the other limits held where the draw has them (pulled
    # inside if close), by Newton in the states anchor_states allows.
    movable = list(range(n) if self.anchor_states is None else self.anchor_states)
    g_draw = np.asarray(k.constraint(t, np.r_[x, lam], p), dtype=float)
    hold = np.minimum(g_draw, -0.05 * np.abs(g_draw))

    def all_rows(xx: NDArray[np.float64]) -> NDArray[np.float64]:
        g = np.asarray(k.constraint(t, np.r_[xx, lam], p), dtype=float)
        r = g - hold
        r[c] = g[c]
        return r

    def gradients(xx: NDArray[np.float64]) -> NDArray[np.float64]:
        """The rows' exact gradients in the movable states."""
        zz = np.r_[xx, lam]
        return np.array([self._limit_gradient(cc, t, zz)
                         for cc in range(k.N_CONSTRAINTS)])[:, movable]

    # A limit moved by the same combination of states as c (its opposite, for a
    # torque) cannot be held: drop the rows whose gradient is parallel to c's.
    r0 = all_rows(x)
    g_mat = gradients(x)
    gc = g_mat[c] / max(float(np.linalg.norm(g_mat[c])), 1e-300)
    keep = [j for j in range(len(r0)) if j == c or
            abs(float(g_mat[j] @ gc)) < 0.999 * max(float(np.linalg.norm(g_mat[j])), 1e-300)]

    def state_rows(xx: NDArray[np.float64]) -> NDArray[np.float64]:
        return all_rows(xx)[keep]

    r = state_rows(x)
    for _ in range(iterations):
        if np.max(np.abs(r)) < self.tol:
            break
        jac = gradients(x)[keep]
        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        x[movable] += step
        r = state_rows(x)
    else:
        raise RejectedError("no anchor", "the state does not reach the limit")
    # 2. The riding control there is the target; it must be inside its bounds. Large
    # costates push it to them, so the draw is shrunk along its ray until it is not,
    # and until the free control is inside too: where it is saturated it does not
    # move with the costates, and step 3 could not steer it (step 3 then restores
    # H = 0).
    def inside(u: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64]) -> np.bool_:
        margin = 1e-3 * np.maximum(hi - lo, 1e-12)
        return np.all(u > lo + margin) and np.all(u < hi - margin)

    for shrink in 10.0 ** -np.arange(0, 10, 0.5):
        zz = np.r_[x, shrink * lam]
        try:
            target = np.asarray(k.boundary_control(c, t, zz, p), dtype=float)
            free = np.asarray(k.control(t, zz, p), dtype=float)
        except FAILURES:
            continue
        lo, hi = (np.asarray(b, dtype=float) for b in k.control_bounds(t, zz, p))
        if inside(target, lo, hi) and inside(free, lo, hi):
            lam = shrink * lam
            break
    else:
        raise RejectedError("no anchor", "riding there needs a control at its bound")

    # 3. Costates whose free control is the target, on H = 0.
    def rows(lam_c: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
        zl = np.r_[x, lam_c]
        r = np.asarray(k.control(t, zl, p), dtype=float) - target
        if self.free_time:
            r = np.r_[r, k.hamiltonian(t, zl, p)]
        if bend is not None:
            r = np.r_[r, (self._curvature(c, t, zl) - bend) / bend_scale]
        return r

    def jacobian(lam_c: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
        """The rows' exact gradients in the costates: du*/dlambda, dH/dlambda and
        d(d2g/dt2)/dlambda, from the generated kernels."""
        zl = np.r_[x, lam_c]
        jac = np.asarray(k.control_gradient(t, zl, p), dtype=float)[:, n:]
        if self.free_time:
            jac = np.vstack([jac, np.asarray(k.hamiltonian_gradient(t, zl, p)[1])[n:]])
        if bend is not None:
            jac = np.vstack([jac, self._curvature(c, t, zl, grad=True)[1][n:] / bend_scale])
        return jac

    def solve(lam: NDArray[np.float64], bend: float | None = None) -> NDArray[np.float64]:
        r = rows(lam, bend)
        for _ in range(iterations):
            if np.max(np.abs(r)) < self.tol:
                return lam
            jac = jacobian(lam, bend)
            step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            for _ in range(20):
                rt = rows(lam + step, bend)
                if rt @ rt < r @ r:
                    lam, r = lam + step, rt
                    break
                step = step / 2
            else:
                break
        raise RejectedError("no anchor", "no costates give that control on H = 0")

    bend_scale = 1.0
    lam = solve(lam)
    # 4. A peak, not a trough. With g = 0 and dg/dt = 0 the free motion meets the
    # limit from inside only if d2g/dt2 < 0; at a trough it arrives from outside.
    # The costates left free by step 3 (all but m + 1 of them) can bend it: the
    # curvature is mirrored, so the entry keeps its scale.
    bend = self._curvature(c, t, np.r_[x, lam])
    if bend >= 0:
        bend_scale = max(abs(bend), 1e-6)
        lam = solve(lam, -bend_scale)
    return np.r_[x, lam]


@overload
def curvature(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], grad: Literal[False] = False,
) -> float: ...
@overload
def curvature(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], grad: Literal[True],
) -> tuple[float, NDArray[np.float64]]: ...
def curvature(
    self: "ExtremalGenerator", c: int, t: float, z: NDArray[np.float64], grad: bool = False,
) -> float | tuple[float, NDArray[np.float64]]:
    """``d2g/dt2`` of a limit along the free flow, exact from the generated kernel.

    Parameters
    ----------
    c : int
        Index of the limit.
    t : float
        Time.
    z : NDArray[np.float64]
        States and costates.
    grad : bool, default False
        Return its gradient in ``z`` too.

    Returns
    -------
    float | tuple[float, NDArray[np.float64]]
        The second derivative, with its gradient if asked.

    Raises
    ------
    RejectedError
        If the kernel was not generated (a large problem).
    """
    try:
        a, az = self.kernels.constraint_acceleration(c, t, z, self.params)
    except RuntimeError as exc:
        raise RejectedError("no anchor", f"no exact curvature for this problem: {exc}") from exc
    return (float(a), np.asarray(az, dtype=float)) if grad else float(a)


def anchor(
    self: "ExtremalGenerator", c: int, z: NDArray[np.float64], t: float | None = None, iterations: int = 200,
) -> NDArray[np.float64]:
    """``z = (x, lam)`` moved (minimum norm) onto the entry conditions of limit ``c``.

    These conditions involve one point only, so they need no integration.
    Raises :class:`RejectedError` if they cannot be met, if another limit is
    broken there, or if the free motion would not arrive from inside.

    Parameters
    ----------
    c : int
        Index of the limit.
    z : NDArray[np.float64]
        States and costates.
    t : float | None, default None
        Time of the entry (default: the initial time).
    iterations : int, default 200
        The most Newton steps.

    Returns
    -------
    NDArray[np.float64]
        The states and costates at the entry.
    """
    k, p = self.kernels, self.params
    t = self.t0 if t is None else float(t)
    z = np.asarray(z, dtype=float).copy()
    n = k.N_STATES
    built = False
    if self.regular:
        with contextlib.suppress(RejectedError):      # else project the draw itself
            z, built = self._construct_anchor(c, t, z), True
    # One scale for the states and one for the costates: per-component scales make
    # small components (often the ones the limit depends on) too dear to move.
    scale = np.r_[np.full(n, max(float(np.sqrt(np.mean(z[:n] ** 2))), 1e-3)),
                  np.full(n, max(float(np.sqrt(np.mean(z[n:] ** 2))), 1e-3))]

    def rows(zz: NDArray[np.float64], gap: bool) -> NDArray[np.float64] | None:
        try:
            r = self._entry_rows(c, t, zz, gap)
        except FAILURES:
            return None
        return r if np.all(np.isfinite(r)) else None

    # First with the gap (it moves with saturated controls), then with dg/dt itself.
    phases = ((True, 1e-12), (False, self.tol)) if self.regular and not built else ((False, self.tol),)
    for gap, tol in phases:
        r = rows(z, gap)
        if r is None:
            raise RejectedError("no anchor", "the limit cannot be ridden at the draw")
        damping = 1e-6
        for _ in range(iterations):
            if np.max(np.abs(r)) < tol:
                break
            jac = self._entry_jacobian(c, t, z, gap)
            a = jac * scale
            for _ in range(20):
                aug = np.vstack([a, np.sqrt(damping) * np.eye(len(z))])
                y = np.linalg.lstsq(aug, np.r_[-r, np.zeros(len(z))], rcond=None)[0]
                zt = z + scale * y
                rt = rows(zt, gap)
                if rt is not None and rt @ rt < r @ r:
                    z, r, damping = zt, rt, max(damping / 10, 1e-12)
                    break
                damping *= 10
            else:
                raise RejectedError("no anchor", f"entry residual {np.max(np.abs(r)):.1e}")
        else:
            raise RejectedError("no anchor", f"entry residual {np.max(np.abs(r)):.1e}")
    g = k.constraint(t, z, p)
    others = [j for j in range(k.N_CONSTRAINTS) if j != c]
    if others and np.max(g[others]) > -1e-9:
        raise RejectedError("anchor breaks another limit")
    # The free motion must reach the limit from inside: just before, g < 0. At g = 0
    # that is dg/dt > 0, or dg/dt = 0 with d2g/dt2 < 0 (a peak), exact; where the
    # curvature is not generated (a large problem), a short integration back.
    rate = float(np.atleast_1d(k.constraint_rate(t, z, p))[c])
    scale = max(1.0, float(np.abs(z).max()))
    if abs(rate) > 1e-9 * scale:
        if rate < 0:
            raise RejectedError("anchor not reached from inside")
        return z
    try:
        curvature = float(k.constraint_acceleration(c, t, z, p)[0])
    except RuntimeError:
        h = 1e-4
        r = k.propagate(t, z, t - h, p, constraint_events=False,
                        rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        if isinstance(r, ArcFailure) or k.constraint(t - h, r.z, p)[c] >= 0:
            raise RejectedError("anchor not reached from inside") from None
        return z
    if not curvature < 0:
        raise RejectedError("anchor not reached from inside")
    return z


def start_at(
    self: "ExtremalGenerator", c: int, za: NDArray[np.float64], before: float, fixed: Mapping[int, float],
    iterations: int = 60,
) -> NDArray[np.float64]:
    """The entry onto limit ``c`` nearest ``za`` whose motion starts on ``fixed``.

    ``fixed`` maps state indices to values at ``before`` ahead of the entry
    (a rest start: rates and accelerations zero). Entry conditions and the
    start's are solved together, minimum norm in scaled unknowns; the start's
    rows differentiate through the state transition matrix of the backward run.

    Parameters
    ----------
    c : int
        Index of the limit.
    za : NDArray[np.float64]
        States and costates at the entry, as guessed.
    before : float
        How long before the entry the motion starts.
    fixed : Mapping[int, float]
        Values of the start's fixed states, by index.
    iterations : int, default 60
        The most Newton steps.

    Returns
    -------
    NDArray[np.float64]
        The states and costates at the entry.
    """
    k, p, n = self.kernels, self.params, self.kernels.N_STATES
    idx = list(fixed)
    target = np.array([fixed[i] for i in idx], dtype=float)
    t_a = self.t0 + float(before)

    def rows(z: NDArray[np.float64], jac: bool) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        e = self._entry_rows(c, self.t0, z)
        r = k.propagate(t_a, z, self.t0, p, stm=jac, constraint_events=False,
                        rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
        if isinstance(r, ArcFailure):
            raise ShootingError(f"propagation failed with status {int(r.reason)}")
        res = np.r_[e, r.z[idx] - target]
        if not jac:
            return res, None
        jac_full = self._entry_jacobian(c, self.t0, z)
        return res, np.vstack([jac_full, np.asarray(r.stm)[idx]])

    z = za.copy()
    scale = np.r_[np.full(n, max(float(np.sqrt(np.mean(z[:n] ** 2))), 1e-3)),
                  np.full(n, max(float(np.sqrt(np.mean(z[n:] ** 2))), 1e-3))]
    res, jac_full = rows(z, True)
    damping = 1e-8
    for _ in range(iterations):
        self._out_of_time()
        if np.max(np.abs(res)) < self.tol:
            break
        a = jac_full * scale
        for _ in range(20):
            aug = np.vstack([a, np.sqrt(damping) * np.eye(2 * n)])
            y = np.linalg.lstsq(aug, np.r_[-res, np.zeros(2 * n)], rcond=None)[0]
            try:
                r_t, _ = rows(z + scale * y, False)
            except FAILURES:
                damping *= 10
                continue
            if r_t @ r_t < res @ res:
                z = z + scale * y
                res, jac_full = rows(z, True)
                damping = max(damping / 10, 1e-12)
                break
            damping *= 10
        else:
            raise RejectedError("no start", f"residual {np.max(np.abs(res)):.1e}")
    else:
        raise RejectedError("no start", f"residual {np.max(np.abs(res)):.1e}")
    return z
