"""The residual of a structure with singular arcs or switches, one arc after another."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.junctions import free_hamiltonian
from auto_optimal_control.arcs.records import Columns, Evaluation, Segment, ShootingError
from auto_optimal_control.arcs.segments import Front, propagate_segment

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def evaluate_in_sequence(
    shoot: "MultiArcShooting", v: NDArray[np.float64], columns: Columns | None, record: bool = False,
) -> tuple[Evaluation, NDArray[np.float64] | None]:
    """The residual of a structure with singular arcs or switches: one arc after another.

    Parameters
    ----------
    shoot : MultiArcShooting
        The structure and its settings.
    v : ndarray
        The unknowns.
    columns : Columns or None
        The columns of the Jacobian to carry along, None for the residual alone.
    record : bool
        Whether the segments keep their dense output.

    Returns
    -------
    tuple
        The evaluation, and the Jacobian (None without columns).

    Raises
    ------
    ShootingError
        If the parameters' columns are asked for, or a segment cannot be propagated.
    """
    jac = columns is not None
    cols = columns or Columns(shoot.n_unknowns)
    if cols.n_params:
        raise ShootingError("no parameter Jacobian for switches or singular arcs", "other")
    k, p = shoot.kernels, shoot.params
    n, n_vec = k.N_STATES, cols.total
    x0, lam0, nu, tf = shoot.unpack(v)
    z0 = np.concatenate([x0, lam0])
    m = shoot.n_free
    d0 = np.zeros((2 * n, n_vec))
    d0[shoot.free_states, np.arange(m)] = 1.0
    d0[n + np.arange(n), m + np.arange(n)] = 1.0
    # The fixed start states differentiated too (columns after the unknowns).
    d0[list(cols.start_states), shoot.n_unknowns + np.arange(len(cols.start_states))] = 1.0

    def unit(j: int) -> NDArray[np.float64]:
        e = np.zeros(n_vec)
        e[j] = 1.0
        return e

    rows, grads = [], []
    segments: list[Segment] = []

    def go(
        kind: str | None, c: int | None, z: NDArray[np.float64], d: NDArray[np.float64], t_end: float,
        d_end: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """From ``(t, z)`` along one arc: the state at its end, and its derivative."""
        held = dict(flags) if kind is None else None
        r, end = propagate_segment(shoot, kind, c, Front(t, dt, z, d), t_end, d_end, columns, cost=record, held=held)
        segments.append(Segment(kind, c, t, t_end, z, held, r))
        return end.z, end.d

    limit_rows = []
    z, d, t, dt = z0, d0, shoot.t0, np.zeros(n_vec)
    flags = dict(shoot.structure.frozen)
    arcs = list(zip(shoot.arcs, shoot.layout.slices, strict=True))
    for i_arc, ((kind, c, q), sl) in enumerate(arcs):
        sides = shoot.structure.held_sides[i_arc]          # a singular arc's (before, after)
        w = v[sl]
        if kind == "singular_joined":
            # Starts at the boundary arc's exit (t, dt, z, D as it left them).
            n_v, n_t, n_z = k.singular_junction(c, t, z, p)
            for i in range(2):
                rows.append(n_v[i])
                grads.append(n_t[i] * dt + n_z[i] @ d if jac else None)
            t_out, d_out = w[0], unit(sl.start)
            z, d = go("singular", c, z, d, t_out, d_out)
            flags[c] = sides[1]
            t, dt = t_out, d_out
            continue
        t_in, d_in = w[0], unit(sl.start)
        z, d = go(None, None, z, d, t_in, d_in)
        t, dt = t_in, d_in
        if kind == "switch":
            # z is continuous; the jump in F enters D through dz/dt_s on
            # both sides, since t_s is an unknown.
            st, sz, _ = k.switching_gradient(t_in, z, p)
            rows.append(k.switching(t_in, z, p)[c])
            grads.append(st[c] * d_in + sz[c] @ d if jac else None)
            flags[c] = 1 - flags[c]
            continue
        if kind == "singular":
            n_v, n_t, n_z = k.singular_junction(c, t_in, z, p)
            for i in range(2):
                rows.append(n_v[i])
                grads.append(n_t[i] * d_in + n_z[i] @ d if jac else None)
            t_out, d_out = w[1], unit(sl.start + 1)
            z, d = go("singular", c, z, d, t_out, d_out)
            flags[c] = sides[1]
            t, dt = t_out, d_out
            continue
        n_v = k.tangency(c, t_in, z, p)
        n_t, n_x, n_xx, n_xt = k.tangency_gradient(c, t_in, z, p)
        if kind == "touch" and q == 1:
            raise ShootingError("an order-1 touch needs the event evaluator", "other")
        for i in range(2 if kind == "touch" else q):
            if i == 0:
                limit_rows.append((len(rows), c))
            rows.append(n_v[i])
            grads.append(n_t[i] * d_in + n_x[i] @ d[:n] if jac else None)
        # The costate jump at the entry (or the touch).
        used = slice(0, 1) if kind == "touch" else slice(0, q)
        mult = w[1:2] if kind == "touch" else w[2:]
        mult_cols = [sl.start + 1] if kind == "touch" else list(range(sl.start + 2, sl.stop))
        zp = z.copy()
        zp[n:] -= n_x[used].T @ mult
        dp = d
        if jac:
            dp = d.copy()
            for i, mu in enumerate(mult):
                dp[n:] -= mu * (n_xx[i] @ d[:n] + np.outer(n_xt[i], d_in))
            dp[n:, mult_cols] -= n_x[used].T
        if kind == "touch":
            z, d = zp, dp
            continue
        # H continuous at the entry: H(u*, z-) = H(u_b, z+).
        h_f, hf_t, hf_z = free_hamiltonian(shoot, t_in, z, flags)
        hb_t, hb_z = k.hamiltonian_gradient(t_in, zp, p, boundary=c)
        rows.append(h_f - k.boundary_hamiltonian(c, t_in, zp, p))
        grads.append((hf_t - hb_t) * d_in + hf_z @ d - hb_z @ dp if jac else None)
        t_out, d_out = w[1], unit(sl.start + 1)
        z, d = go("boundary", c, zp, dp, t_out, d_out)
        t, dt = t_out, d_out
        if i_arc + 1 < len(arcs) and arcs[i_arc + 1][0][0] == "singular_joined":
            continue                 # S = S' = 0 there make H continuous
        # H continuous at the exit; the costates are continuous there.
        hb_t, hb_z = k.hamiltonian_gradient(t_out, z, p, boundary=c)
        h_f, hf_t, hf_z = free_hamiltonian(shoot, t_out, z, flags)
        rows.append(k.boundary_hamiltonian(c, t_out, z, p) - h_f)
        grads.append((hb_t - hf_t) * d_out + (hb_z - hf_z) @ d if jac else None)
    d_tf = unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(n_vec)
    zf, d = go(None, None, z, d, tf, d_tf)

    res = np.concatenate([k.residual(z0, zf, nu, tf, p)[shoot.residual_rows], rows])
    evaluation = Evaluation(res, segments, [(len(shoot.residual_rows) + i, c_) for i, c_ in limit_rows])
    if not jac:
        return evaluation, None
    jb = k.residual_jacobian(z0, zf, nu, tf, p)
    jbase = jb.z0[shoot.residual_rows] @ d0 + jb.zf[shoot.residual_rows] @ d
    if k.N_MULTIPLIERS:
        jbase[:, m + n:m + n + k.N_MULTIPLIERS] += jb.nu[shoot.residual_rows]
    if k.FREE_FINAL_TIME:
        jbase += np.outer(jb.tf[shoot.residual_rows], d_tf)
    jac_full = np.vstack([jbase] + [g[None, :] for g in grads]) if grads else jbase
    return evaluation, jac_full
