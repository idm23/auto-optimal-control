"""Exact tangents of the route: how the solution moves with the weight and the offsets."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Evaluation, Linearization, Segment
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Leg
from auto_optimal_control.route.results import ShootingT

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import AtParameters, Solving


def costate_mask(shoot: MultiArcShooting | SingleShooting) -> NDArray[np.float64]:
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
        for i, ((kind, _, q), sl) in enumerate(zip(shoot.arcs, shoot.layout.slices, strict=True)):
            if kind == "boundary" and i not in shoot.structure.started:
                mask[sl.stop - q:sl.stop] = 1.0
            elif kind == "touch":
                mask[sl.start + 1] = 1.0
        for j in range(shoot.layout.n_nodes):
            node = shoot.layout.node(j)
            mask[node.start + n:node.stop] = 1.0
    return mask


def moved(solver: "AtParameters", shoot: ShootingT, dle: float, doff: NDArray[np.float64]) -> ShootingT:
    """A copy of ``shoot`` with its weight moved by ``dle`` decades and its offsets by
    ``doff`` (its parameters only: the evaluation at a ``v`` is otherwise the same).

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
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
        p[len(solver.params)] *= 10.0 ** dle
    p[len(p) - solver.family.nc:] += doff
    out = copy.copy(shoot)
    out.params = p
    return out


def offset_rows(
    shoot: MultiArcShooting, v: NDArray[np.float64], at: Evaluation, doff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dR/d off . doff`` of the multi-arc residual at ``v`` (Lemma OF), from its
    evaluation ``at`` there; no integration.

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
    at : Evaluation
        The evaluation there.
    doff : NDArray[np.float64]
        The offsets' rates.

    Returns
    -------
    NDArray[np.float64]
        The rows' rates.
    """
    x0, lam0, nu, tf = shoot.unpack(np.asarray(v, dtype=float))
    p = np.asarray(shoot.params, dtype=float)
    r_p = shoot.kernels.residual_jacobian(np.concatenate([x0, lam0]), at.z_end, nu, tf,
                                          p).p[shoot.residual_rows]
    out = np.zeros(len(at.residual))
    out[:len(r_p)] = r_p[:, len(p) - len(doff):] @ doff
    for r, c in at.limit_rows:
        out[r] -= doff[c]
    return out


def route_dq(
    solver: "AtParameters", shoot: MultiArcShooting | SingleShooting, dle: float, doff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dq/ds``: the rate of ``shoot``'s parameter vector (:meth:`regularized_params`)
    along a route moving ``log10`` of the moving weight by ``dle`` (the smoothing
    weight of a bang-bang problem, else the secondary weight) and the offsets by
    ``doff`` per unit ``s``.

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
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
        i = len(solver.params) + (1 if solver.family.bang_bang and solver.family.weight_symbol is not None
                                  else 0)
        dq[i] = np.log(10.0) * q[i] * dle
    dq[len(q) - solver.family.nc:] = doff
    return dq


def route_rows_p(
    solver: "AtParameters", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float,
    doff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``dR/ds = dR/dp dq/ds``, exact (``parameter_jacobian``), or ``ValueError``.

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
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
    return r_p @ route_dq(solver, shoot, dle, doff)


def linearized(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Linearization:
    """The residual of either shooting with its Jacobian; a single shooting's is one free arc.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    Linearization
        The evaluation and the Jacobian.
    """
    if isinstance(shoot, MultiArcShooting):
        return shoot.linearize(v)
    res, jac = shoot.residual_jacobian(v)
    x0, lam0, _, tf = shoot.unpack(v)
    z0 = np.concatenate([x0, lam0])
    whole = Segment(None, None, shoot.t0, tf, z0, {}, shoot.propagate(z0, tf, stm=False))
    return Linearization(Evaluation(res, [whole], []), jac, [])


def route_rows(
    solver: "AtParameters",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    dle: float,
    doff: NDArray[np.float64],
    at: Linearization,
) -> NDArray[np.float64]:
    """``dR/ds`` of ``shoot``'s residual at ``v`` along a route that moves ``log10 w``
    by ``dle`` and the offsets by ``doff`` per unit ``s``, exact, from the residual and
    its Jacobian ``at`` there: no integration.

    The weight's part is Lemma WS (3), ``w dR/dw = -(J P v + c)``. It is exact at a
    solution; off one (Newton's iterates) its error is ``W' R``, of the order of the
    residual, which keeps Newton's rate. The offsets' part is Lemma OF. Where Lemma WS
    does not apply (the smoothing weight of a bang-bang problem, a secondary cost of the
    states) it is the exact ``dR/dp dq/ds`` (Lemmas PS and RP: one more evaluation, with
    the parameters' sensitivities); ``ValueError`` where that is not had either.

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.
    at : Linearization
        The evaluation there, with its Jacobian (:func:`linearized`).

    Returns
    -------
    NDArray[np.float64]
        The rows' rates.
    """
    k = shoot.kernels
    v = np.asarray(v, dtype=float)
    doff = np.asarray(doff, dtype=float)
    n = k.N_STATES
    if dle and not solver.family.weight_scales:
        return route_rows_p(solver, shoot, v, dle, doff)
    out = np.zeros(len(at.residual))
    if dle:
        x0, lam0, nu, tf = shoot.unpack(v)
        p = np.array(shoot.params, dtype=float)
        iw = len(solver.params)

        def bound(a: float) -> NDArray[np.float64]:
            pa = p.copy()
            pa[iw] *= a
            za = np.array(at.evaluation.z_end)
            za[n:] *= a
            return np.asarray(k.residual(np.concatenate([x0, a * lam0]), za,
                                         a * np.asarray(nu), tf, pa),
                              dtype=float)[shoot.residual_rows]
        c = np.zeros(len(at.residual))
        cb = 2.0 * bound(1.0) - bound(2.0)
        c[:len(cb)] = cb
        mask = costate_mask(shoot)
        # dR/ds of the weight, per decade: -ln 10 (J P v + c).
        out -= np.log(10.0) * dle * (at.jacobian @ (mask * v) + c)
    if np.any(doff != 0.0) and isinstance(shoot, MultiArcShooting):
        # Lemma OF: the offsets enter only the rows holding a limit's value,
        # g_c - off_c, and the boundary kernel's own rows.
        out += offset_rows(shoot, v, at.evaluation, doff)
    return out


def exact_tangent(
    solver: "Solving", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], dle: float,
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
    (:func:`offset_rows`): they move only the rows holding a limit's value, with
    coefficient -1, and the boundary kernel's rows; no integration either.

    Where Lemma WS does not apply (a bang-bang problem's smoothing weight, a secondary
    cost of the states), ``dR/ds = dR/dp dq/ds`` from one evaluation with the
    parameters' sensitivities (``parameter_jacobian``, Lemmas PS and RP).

    Parameters
    ----------
    solver : Solving
        The solve in progress.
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
    if dle and not solver.family.weight_scales:
        try:
            _, jac, r_p = shoot.parameter_jacobian(v)
            rhs = -(r_p @ route_dq(solver, shoot, dle, doff))
            try:
                t = np.linalg.solve(jac, rhs)
            except np.linalg.LinAlgError:
                t = np.linalg.lstsq(jac, rhs, rcond=None)[0]
        except FAILURES:
            return None
        return t if np.all(np.isfinite(t)) else None
    try:
        at = linearized(shoot, v)
        if isinstance(shoot, MultiArcShooting):
            # Kept for the margins' rates at this solution (R64, Lemma MR).
            solver.memory.linearization = (shoot.memo_key(v), at)
        rhs = -route_rows(solver, shoot, v, dle, doff, at)
        try:
            t = np.linalg.solve(at.jacobian, rhs)
        except np.linalg.LinAlgError:
            t = np.linalg.lstsq(at.jacobian, rhs, rcond=None)[0]
    except FAILURES:
        return None
    return t if np.all(np.isfinite(t)) else None


def params_at(solver: "AtParameters", leg: Leg, s: float) -> NDArray[np.float64]:
    """The route's parameter vector at ``s`` on ``leg = (le0, off0, le1, off1)``.

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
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
    return np.asarray(solver.family.regularized_params(solver.params, solver.family.eps_at(le0 + s * (le1 - le0)),
                                                      np.zeros(solver.family.nc), off), dtype=float)
