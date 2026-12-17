"""Exact tangents of the route: how the solution moves with the weight and the offsets."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Leg
from auto_optimal_control.route.results import ShootingT

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy


def costate_mask(self: "Homotopy", shoot: MultiArcShooting | SingleShooting) -> NDArray[np.float64]:
    """Lemma WS: 1 on the unknowns of ``shoot`` that scale with the secondary weight
    (the costates, the boundary multipliers ``nu``, the entries' jumps ``pi``, the
    touches' multipliers, the nodes' costates), 0 on the states and the times.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.

    Returns
    -------
    NDArray[np.float64]
        One factor per unknown.
    """
    k = shoot.kernels
    n, m = k.N_STATES, shoot.n_free
    mask = np.zeros(shoot.n_unknowns)
    mask[m:m + n + k.N_MULTIPLIERS] = 1.0
    if isinstance(shoot, MultiArcShooting):
        for i, ((kind, _, q), sl) in enumerate(zip(shoot.arcs, shoot._arc_slices, strict=True)):
            if kind == "boundary" and i not in shoot._started:
                mask[sl.stop - q:sl.stop] = 1.0
            elif kind == "touch":
                mask[sl.start + 1] = 1.0
        for j in range(shoot.n_nodes):
            a = shoot.n_arcs_end + 2 * n * j
            mask[a + n:a + 2 * n] = 1.0
    return mask


def moved(self: "Homotopy", shoot: ShootingT, dle: float, doff: NDArray[np.float64]) -> ShootingT:
    """A copy of ``shoot`` with its weight moved by ``dle`` decades and its offsets by
    ``doff`` (its parameters only: the evaluation at a ``v`` is otherwise the same).

    Parameters
    ----------
    shoot : ShootingT
        The shooting problem.
    dle : float
        How far the weight moves, in decades.
    doff : NDArray[np.float64]
        How far the offsets move.

    Returns
    -------
    ShootingT
        The copy.
    """
    import copy
    p = np.array(shoot.params, dtype=float)
    if dle:
        p[len(self.params)] *= 10.0 ** dle
    p[len(p) - self.nc:] += doff
    out = copy.copy(shoot)
    out.params = p
    return out


def offset_rows(
    self: "Homotopy",
    shoot: MultiArcShooting,
    v: NDArray[np.float64],
    zf: NDArray[np.float64],
    doff: NDArray[np.float64],
    n_rows: int,
) -> NDArray[np.float64]:
    """``dR/d off . doff`` of the multi-arc residual at ``v`` (Lemma OF), from the
    evaluation that set ``shoot.limit_rows`` and ended at ``zf``; no integration.

    The regularized limit is ``g_c - off_c``, its penalty weight is zero in the exact
    problem, and a riding arc follows ``g_c^(q) = 0``, so neither the flow nor the
    multipliers move with the offsets: only the rows holding ``g_c - off_c`` itself
    (an entry's or a touch's first tangency row), with coefficient -1, and the
    boundary kernel's rows, through its ``dR/dp``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    zf : NDArray[np.float64]
        The final states and costates of the evaluation.
    doff : NDArray[np.float64]
        The offsets' rates.
    n_rows : int
        Number of rows of the residual.

    Returns
    -------
    NDArray[np.float64]
        The rows' rates.
    """
    x0, lam0, nu, tf = shoot.unpack(np.asarray(v, dtype=float))
    p = np.asarray(shoot.params, dtype=float)
    r_p = shoot.kernels.residual_jacobian(np.concatenate([x0, lam0]), zf, nu, tf,
                                          p).p[shoot._rows]
    out = np.zeros(n_rows)
    out[:len(r_p)] = r_p[:, len(p) - self.nc:] @ doff
    for r, c in shoot.limit_rows:
        out[r] -= doff[c]
    return out


def route_dq(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, dle: float, doff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dq/ds``: the rate of ``shoot``'s parameter vector (:meth:`regularized_params`)
    along a route moving ``log10`` of the moving weight by ``dle`` (the smoothing
    weight of a bang-bang problem, else the secondary weight) and the offsets by
    ``doff`` per unit ``s``.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.

    Returns
    -------
    NDArray[np.float64]
        The parameters' rates.
    """
    q = np.asarray(shoot.params, dtype=float)
    dq = np.zeros(len(q))
    if dle:
        i = len(self.params) + (1 if self.bang_bang and self.weight_symbol is not None
                                else 0)
        dq[i] = np.log(10.0) * q[i] * dle
    dq[len(q) - self.nc:] = doff
    return dq


def route_rows_p(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float,
    doff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dR/ds = dR/dp dq/ds``, exact (``parameter_jacobian``), or ``ValueError``.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.

    Returns
    -------
    NDArray[np.float64]
        The rows' rates.

    Raises
    ------
    ValueError
        If the parameter sensitivities are not available.
    """
    try:
        _, _, r_p = shoot.parameter_jacobian(v)
    except FAILURES as exc:
        raise ValueError(f"no parameter Jacobian: {exc}") from exc
    return r_p @ self._route_dq(shoot, dle, doff)


def route_rows(
    self: "Homotopy",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    dle: float,
    doff: NDArray[np.float64],
    res: NDArray[np.float64],
    jac: NDArray[np.float64],
    zf: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dR/ds`` of ``shoot``'s residual at ``v`` along a route that moves ``log10 w``
    by ``dle`` and the offsets by ``doff`` per unit ``s``, exact, from the evaluation
    that gave ``R``, ``J`` and the final state ``zf``: no integration.

    The weight's part is Lemma WS (3), ``w dR/dw = -(J P v + c)``. It is exact at a
    solution; off one (Newton's iterates) its error is ``W' R``, of the order of the
    residual, which keeps Newton's rate. The offsets' part is Lemma OF. Where Lemma WS
    does not apply (the smoothing weight of a bang-bang problem, a secondary cost of the
    states) it is the exact ``dR/dp dq/ds`` (Lemmas PS and RP: one more evaluation, with
    the parameters' sensitivities); ``ValueError`` where that is not had either.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.
    res : NDArray[np.float64]
        The residual there.
    jac : NDArray[np.float64]
        Its Jacobian.
    zf : NDArray[np.float64]
        The final states and costates of the evaluation.

    Returns
    -------
    NDArray[np.float64]
        The rows' rates.
    """
    k = shoot.kernels
    v = np.asarray(v, dtype=float)
    doff = np.asarray(doff, dtype=float)
    n = k.N_STATES
    if dle and not getattr(self, "weight_scales", False):
        return self._route_rows_p(shoot, v, dle, doff)
    out = np.zeros(len(res))
    if dle:
        x0, lam0, nu, tf = shoot.unpack(v)
        p = np.array(shoot.params, dtype=float)
        iw = len(self.params)

        def bound(a: float) -> NDArray[np.float64]:
            pa = p.copy()
            pa[iw] *= a
            za = np.array(zf, dtype=float)
            za[n:] *= a
            return np.asarray(k.residual(np.concatenate([x0, a * lam0]), za,
                                         a * np.asarray(nu), tf, pa),
                              dtype=float)[shoot._rows]
        c = np.zeros(len(res))
        cb = 2.0 * bound(1.0) - bound(2.0)
        c[:len(cb)] = cb
        mask = self._costate_mask(shoot)
        # dR/ds of the weight, per decade: -ln 10 (J P v + c).
        out -= np.log(10.0) * dle * (jac @ (mask * v) + c)
    if np.any(doff != 0.0) and isinstance(shoot, MultiArcShooting):
        # Lemma OF: the offsets enter only the rows holding a limit's value,
        # g_c - off_c, and the boundary kernel's own rows.
        out += self._offset_rows(shoot, v, zf, doff, len(res))
    return out


def exact_tangent(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float,
    doff: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Rule R95: ``dv/ds`` at the solution ``v`` of ``shoot`` along a leg that moves
    ``log10 w`` by ``dle`` and the offsets by ``doff``; None where it cannot.

    ``dv/ds = -J^{-1} dR/ds`` (the implicit function theorem) with the exact ``J``.
    The weight's part is exact by Lemma WS: every row of the residual is of degree 0
    or 1 in the costates, the multipliers and ``w`` jointly, but for a constant
    ``c`` (H(t_f)'s 1 of the minimum time), so at a solution ``w dR/dw = -(J P v + c)``
    and ``dv/d log10 w = ln 10 (P v + J^{-1} c)``; ``c = 2 R_b(1) - R_b(2)`` of the
    boundary kernel at the costates scaled by 1 and 2 (the flow of the states is the
    same: no integration). The offsets' part is exact by Lemma OF
    (:meth:`_offset_rows`): they move only the rows holding a limit's value, with
    coefficient -1, and the boundary kernel's rows; no integration either.

    Where Lemma WS does not apply (a bang-bang problem's smoothing weight, a secondary
    cost of the states), ``dR/ds = dR/dp dq/ds`` from one evaluation with the
    parameters' sensitivities (``parameter_jacobian``, Lemmas PS and RP).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.

    Returns
    -------
    NDArray[np.float64] | None
        The tangent, or ``None``.
    """
    v = np.asarray(v, dtype=float)
    doff = np.asarray(doff, dtype=float)
    if dle and not getattr(self, "weight_scales", False):
        try:
            _, jac, r_p = shoot.parameter_jacobian(v)
            rhs = -(r_p @ self._route_dq(shoot, dle, doff))
            try:
                t = np.linalg.solve(jac, rhs)
            except np.linalg.LinAlgError:
                t = np.linalg.lstsq(jac, rhs, rcond=None)[0]
        except FAILURES:
            return None
        return t if np.all(np.isfinite(t)) else None
    try:
        if isinstance(shoot, MultiArcShooting):
            res, jac, segs = shoot._evaluate(v, jac=True)
            zf = np.asarray(segs[-1][-1].z, dtype=float)
            # Kept for the margins' rates at this solution (R64, Lemma MR).
            self._jac_eval = (shoot.memo_key(v), segs, list(shoot.segment_starts))
        else:
            res, jac = shoot.residual_jacobian(v)
            x0, lam0, _, tf = shoot.unpack(v)
            zf = np.asarray(shoot._propagate(np.concatenate([x0, lam0]), tf, stm=False).z)
        rhs = -self._route_rows(shoot, v, dle, doff, res, jac, zf)
        try:
            t = np.linalg.solve(jac, rhs)
        except np.linalg.LinAlgError:
            t = np.linalg.lstsq(jac, rhs, rcond=None)[0]
    except FAILURES:
        return None
    return t if np.all(np.isfinite(t)) else None


def params_at(self: "Homotopy", leg: Leg, s: float) -> NDArray[np.float64]:
    """The route's parameter vector at ``s`` on ``leg = (le0, off0, le1, off1)``.

    Parameters
    ----------
    leg : Leg
        The leg's two ends.
    s : float
        Where on the leg.

    Returns
    -------
    NDArray[np.float64]
        The parameter values.
    """
    le0, off0, le1, off1 = leg
    off = np.asarray(off0, dtype=float) + s * (np.asarray(off1, dtype=float) - off0)
    return np.asarray(self.regularized_params(self._eps_at(le0 + s * (le1 - le0)),
                                              np.zeros(self.nc), off), dtype=float)
