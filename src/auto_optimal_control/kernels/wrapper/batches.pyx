# -- batched point evaluations: one call for many samples (a trajectory's checks) --

def _points(T, Z):
    Tv = np.ascontiguousarray(T, dtype=np.float64).reshape(-1)
    Zv = np.ascontiguousarray(Z, dtype=np.float64).reshape(len(Tv), -1)
    if Zv.shape[1] != NZ:
        raise ValueError(f"Z has {Zv.shape[1]} columns, not {NZ}")
    return Tv, Zv


def constraint_batch(T, Z, params=None):
    """``constraint`` at every sample: ``g`` of shape (len(T), NC)."""
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    out = np.zeros((m, NC1))
    cdef double[:, ::1] ov = out
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_constraint(tv[i], &zv[i, 0], &pv[0], &ov[i, 0])
            if rc:
                break
    _check(rc, "constraint_batch")
    return out[:, :NC]


def control_bounds_batch(T, Z, params=None):
    """``control_bounds`` at every sample: ``(lower, upper)``, each of shape (len(T), NU)."""
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    lo, hi = np.zeros((m, max(NU, 1))), np.zeros((m, max(NU, 1)))
    cdef double[:, ::1] lv = lo
    cdef double[:, ::1] hv = hi
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_control_bounds(tv[i], &zv[i, 0], &pv[0], &lv[i, 0], &hv[i, 0])
            if rc:
                break
    _check(rc, "control_bounds_batch")
    return lo[:, :NU], hi[:, :NU]


def control_batch(T, Z, params=None):
    """``control`` at every sample: shape (len(T), NU)."""
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    out = np.zeros((m, max(NU, 1)))
    cdef double[:, ::1] ov = out
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_control(tv[i], &zv[i, 0], &pv[0], &ov[i, 0])
            if rc:
                break
    _check(rc, "control_batch")
    return out[:, :NU]


def hamiltonian_batch(T, Z, params=None):
    """``hamiltonian`` at every sample: shape (len(T),)."""
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    out = np.zeros(m)
    cdef double[::1] ov = out
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_hamiltonian(tv[i], &zv[i, 0], &pv[0], &ov[i])
            if rc:
                break
    _check(rc, "hamiltonian_batch")
    return out


def boundary_control_batch(c, T, Z, params=None):
    """``boundary_control`` at every sample of an arc of ``c``: (len(T), NU)."""
    cdef int k = _exact(c)
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    out = np.zeros((m, max(NU, 1)))
    cdef double[:, ::1] ov = out
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_b_control(k, tv[i], &zv[i, 0], &pv[0], &ov[i, 0])
            if rc:
                break
    _check(rc, "boundary_control_batch")
    return out[:, :NU]


def boundary_multiplier_batch(c, T, Z, params=None):
    """``boundary_multiplier`` at every sample: (len(T), m), ``m`` the limits ridden
    (``arc_constraints`` order)."""
    cdef int k = _exact(c)
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i
    out = np.zeros((m, max(MSET, 1)))
    cdef double[:, ::1] ov = out
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_b_multiplier(k, tv[i], &zv[i, 0], &pv[0], &ov[i, 0])
            if rc:
                break
    _check(rc, "boundary_multiplier_batch")
    return out[:, :(1 if k < NC else len(BOUNDARY_SETS[k - NC]))]


def boundary_multiplier_rate_batch(c, T, Z, params=None):
    """``dmu/dt`` along the riding flow at every sample, ``mu_t + mu_z . F_b`` from the
    generated gradient: (len(T), m), ``m`` the limits ridden (``arc_constraints`` order)."""
    cdef int k = _exact(c)
    Tv, Zv = _points(T, Z)
    cdef const double[::1] tv = Tv
    cdef const double[:, ::1] zv = Zv
    cdef double[::1] pv = _params(params)
    cdef Py_ssize_t m = tv.shape[0], i, j, l
    out = np.zeros((m, max(MSET, 1)))
    cdef double[:, ::1] ov = out
    cdef double[::1] Mt = np.zeros(max(MSET, 1))
    cdef double[::1] Mz = np.zeros(max(MSET, 1) * NZ)
    cdef double[::1] F = np.zeros(NZ)
    cdef double s
    cdef int rc = 0
    with nogil:
        for i in range(m):
            rc = P_b_multiplier_grad(k, tv[i], &zv[i, 0], &pv[0], &Mt[0], &Mz[0])
            if rc:
                break
            rc = P_b_rhs(k, tv[i], &zv[i, 0], &pv[0], &F[0])
            if rc:
                break
            for j in range(MSET):
                s = Mt[j]
                for l in range(NZ):
                    s = s + Mz[j * NZ + l] * F[l]
                ov[i, j] = s
    _check(rc, "boundary_multiplier_rate_batch")
    return out[:, :(1 if k < NC else len(BOUNDARY_SETS[k - NC]))]


