def boundary_multiplier_gradient(c, double t, z, params=None):
    """``(dmu/dt, dmu/dz)`` on a boundary arc: shapes ``(m,)`` and ``(m, NZ)``, with ``m``
    the number of limits it rides (``arc_constraints`` order)."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    Mt = np.zeros(MSET)
    Mz = np.zeros(MSET * NZ)
    cdef double[::1] tv = Mt
    cdef double[::1] wv = Mz
    _check(P_b_multiplier_grad(k, t, &zv[0], &pv[0], &tv[0], &wv[0]), "boundary_multiplier_gradient")
    m = 1 if k < NC else len(BOUNDARY_SETS[k - NC])
    return Mt[:m].copy(), Mz.reshape(MSET, NZ)[:m].copy()


def hamiltonian_gradient(double t, z, params=None, boundary=None):
    """``(dH/dt, dH/dz)`` at ``u*``, or along a boundary arc of constraint ``boundary``."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double Ht = 0.0
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    cdef int k
    if boundary is None:
        _check(P_hamiltonian_grad(t, &zv[0], &pv[0], &Ht, &ov[0]), "hamiltonian_gradient")
    else:
        k = _exact(boundary)
        _check(P_b_hamiltonian_grad(k, t, &zv[0], &pv[0], &Ht, &ov[0]), "hamiltonian_gradient")
    return Ht, out


def boundary_hamiltonian(c, double t, z, params=None):
    """``H`` at the boundary control of constraint ``c``."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double H = 0.0
    _check(P_b_hamiltonian(k, t, &zv[0], &pv[0], &H), "boundary_hamiltonian")
    return H


def tangency(c, double t, z, params=None):
    """``N = (g, ..., g^(q-1))`` (q,) for constraint ``c`` of order ``q``."""
    cdef int k = _single(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(QMAX)
    cdef double[::1] ov = out
    _check(P_b_tangency(k, t, &zv[0], &pv[0], &ov[0]), "tangency")
    return out[:CONSTRAINT_ORDERS[k]]


def tangency_gradient(c, double t, z, params=None):
    """``(dN/dt (q,), dN/dx (q, n), d2N/dx2 (q, n, n), d2N/dxdt (q, n))``."""
    cdef int k = _single(c)
    cdef int q = CONSTRAINT_ORDERS[k]
    cdef int n = NZ // 2
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    nt = np.zeros(QMAX)
    nx = np.zeros(QMAX * n)
    nxx = np.zeros(QMAX * n * n)
    nxt = np.zeros(QMAX * n)
    cdef double[::1] a = nt
    cdef double[::1] b = nx
    cdef double[::1] cc = nxx
    cdef double[::1] d = nxt
    _check(P_b_tangency_grad(k, t, &zv[0], &pv[0], &a[0], &b[0]), "tangency_gradient")
    _check(P_b_tangency_hess(k, t, &zv[0], &pv[0], &cc[0], &d[0]), "tangency_gradient")
    return (nt[:q], nx.reshape(QMAX, n)[:q], nxx.reshape(QMAX, n, n)[:q],
            nxt.reshape(QMAX, n)[:q])


def tangency_pgradient(c, double t, z, params=None):
    """``(dN/dp (q, NP), d2N/dx dp (q, n, NP))`` for constraint ``c`` of order ``q``."""
    cdef int k = _single(c)
    cdef int q = CONSTRAINT_ORDERS[k]
    cdef int n = NZ // 2
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    npv = np.zeros(QMAX * NP1)
    nxp = np.zeros(QMAX * n * NP1)
    cdef double[::1] a = npv
    cdef double[::1] b = nxp
    _check(P_b_tangency_pgrad(k, t, &zv[0], &pv[0], &a[0], &b[0]), "tangency_pgradient")
    return (npv.reshape(QMAX, NP1)[:q, :NP].copy(), nxp.reshape(QMAX, n, NP1)[:q, :, :NP].copy())


def hamiltonian_pgradient(double t, z, params=None, boundary=None):
    """``dH/dp`` (NP,) at ``u*``, or along a boundary arc of constraint ``boundary``."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NP1)
    cdef double[::1] ov = out
    if boundary is None:
        _check(P_hamiltonian_pgrad(t, &zv[0], &pv[0], &ov[0]), "hamiltonian_pgradient")
    else:
        _check(P_b_hamiltonian_pgrad(_exact(boundary), t, &zv[0], &pv[0], &ov[0]),
               "hamiltonian_pgradient")
    return out[:NP].copy()


def boundary_multiplier_pgradient(c, double t, z, params=None):
    """``dmu/dp`` (m, NP) on a boundary arc, ``m`` the limits it rides (``arc_constraints``
    order)."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(MSET * NP1)
    cdef double[::1] ov = out
    _check(P_b_multiplier_pgrad(k, t, &zv[0], &pv[0], &ov[0]), "boundary_multiplier_pgradient")
    m = 1 if k < NC else len(BOUNDARY_SETS[k - NC])
    return out.reshape(MSET, NP1)[:m, :NP].copy()


def tangency_first(c, double t, z, params=None):
    """``(dN/dt (q,), dN/dx (q, n))``: :func:`tangency_gradient` without the second
    derivatives (a residual alone needs none)."""
    cdef int k = _single(c)
    cdef int q = CONSTRAINT_ORDERS[k]
    cdef int n = NZ // 2
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    nt = np.zeros(QMAX)
    nx = np.zeros(QMAX * n)
    cdef double[::1] a = nt
    cdef double[::1] b = nx
    _check(P_b_tangency_grad(k, t, &zv[0], &pv[0], &a[0], &b[0]), "tangency_first")
    return nt[:q], nx.reshape(QMAX, n)[:q]


def rate_corner(ride, c, double t, z, params, const double[:, ::1] G):
    """Rule R7's test (``MultiArcShooting._rate_row_here``): whether the riding control of
    arc ``ride`` at ``(t, z)`` holds a bound in every control that moves ``dg_c/dt``
    (``a = G^T dN_c/dx``, ``G = df/du`` of shape (n, NU)). False where riding fails."""
    cdef int kr = _exact(ride)
    cdef int kc = _single(c)
    cdef int n = NZ // 2, i, j
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double u[NU + 1]
    cdef double lo[NU + 1]
    cdef double hi[NU + 1]
    cdef double a[NU + 1]
    cdef double nt[QMAX]
    cdef double nx[QMAX * NZ]
    cdef double amax = 0.0, tight, uj
    if G.shape[0] != n or G.shape[1] != NU:
        raise ValueError("G must be (n, NU)")
    if P_b_control(kr, t, &zv[0], &pv[0], u) != 0:
        return False
    _check(P_control_bounds(t, &zv[0], &pv[0], lo, hi), "control_bounds")
    _check(P_b_tangency_grad(kc, t, &zv[0], &pv[0], nt, nx), "tangency_gradient")
    for j in range(NU):
        a[j] = 0.0
        for i in range(n):
            a[j] += G[i, j] * nx[i]
        if fabs(a[j]) > amax:
            amax = fabs(a[j])
    amax = 1e-9 * (amax if amax > 1e-300 else 1e-300)
    for j in range(NU):
        if fabs(a[j]) > amax:
            uj = u[j]
            tight = 1e-9 * (fabs(uj) if fabs(uj) > 1.0 else 1.0)
            if not (uj - lo[j] <= tight or hi[j] - uj <= tight):
                return False
    return True


def interior_controls(side, double t, z, params=None):
    """Whether every control on ``side`` (a boundary arc id, or None for the free law) is
    strictly inside its bounds at ``(t, z)``, by a margin of ``1e-12 max(1, |u|)``."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double u[NU + 1]
    cdef double lo[NU + 1]
    cdef double hi[NU + 1]
    cdef double margin
    cdef int j
    if side is None:
        _check(P_control(t, &zv[0], &pv[0], u), "control")
    else:
        _check(P_b_control(_exact(side), t, &zv[0], &pv[0], u), "boundary_control")
    _check(P_control_bounds(t, &zv[0], &pv[0], lo, hi), "control_bounds")
    for j in range(NU):
        margin = 1e-12 * (fabs(u[j]) if fabs(u[j]) > 1.0 else 1.0)
        if not (u[j] - lo[j] > margin and hi[j] - u[j] > margin):
            return False
    return True


