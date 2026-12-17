# -----------------------------------------------------------------------------
# Exact boundary arcs: riding a path constraint g = 0
# -----------------------------------------------------------------------------

def _exact(c):
    """The arc id of a constraint (index or name) or of a set of limits (id >= NC)."""
    if isinstance(c, str):
        c = CONSTRAINT_NAMES.index(c)
    c = int(c)
    if NC <= c < NC + NSET:
        return c
    if not 0 <= c < NC:
        raise ValueError(f"path constraint index {c} out of range ({NC} constraints, "
                         f"{NSET} sets of limits)")
    if not EXACT_ARCS[c]:
        raise ValueError(f"path constraint {CONSTRAINT_NAMES[c]!r} has no exact boundary arc "
                         "(see PontryaginSystem.path_constraints[c].unsupported)")
    return c


def _single(c):
    """A single constraint's arc id (tangency is per constraint)."""
    k = _exact(c)
    if k >= NC:
        raise ValueError(f"arc id {k} rides a set of limits; tangency is per constraint")
    return k


def arc_constraints(c):
    """The constraint indices a boundary arc id rides: ``(c,)`` or a set."""
    k = _exact(c)
    return (k,) if k < NC else tuple(BOUNDARY_SETS[k - NC])


def boundary_set(constraints):
    """The arc id that rides exactly ``constraints`` (indices or names) at once."""
    idx = tuple(sorted(CONSTRAINT_NAMES.index(c) if isinstance(c, str) else int(c)
                       for c in constraints))
    if len(idx) == 1:
        return _exact(idx[0])
    k = _SET_IDS.get(idx)
    if k is not None:
        return NC + k
    raise ValueError(f"no exact arc rides {[CONSTRAINT_NAMES[i] for i in idx]} at once "
                     "(derive(problem, simultaneous=...) lists the sets in boundary_sets)")


cdef struct _b_ctx:
    const double* p
    int c
    int singular        # 1: singular arc of switching function c
    int with_p          # 1: y carries Psi = dz/dp after Phi (boundary arcs)
    Py_ssize_t calls
    Py_ssize_t max_calls


cdef int _b_rhs_fn(double t, const double* y, double* dydt, Py_ssize_t n, void* ctx) noexcept nogil:
    cdef _b_ctx* b = <_b_ctx*> ctx
    cdef int rc
    b.calls += 1
    if b.max_calls > 0 and b.calls > b.max_calls:
        return RC_TOO_MANY_EVALUATIONS
    if b.singular:
        rc = P_s_rhs(b.c, t, y, b.p, dydt)
        if rc == 0 and n == NZ + 1:
            rc = P_s_cost_rate(b.c, t, y, b.p, &dydt[NZ])
        return rc
    rc = P_b_rhs(b.c, t, y, b.p, dydt)
    if rc == 0 and n == NZ + 1:
        rc = P_b_cost_rate(b.c, t, y, b.p, &dydt[NZ])
    return rc


cdef int _b_stm_fn(double t, const double* y, double* dydt, Py_ssize_t n, void* ctx) noexcept nogil:
    cdef _b_ctx* b = <_b_ctx*> ctx
    cdef int rc
    b.calls += 1
    if b.max_calls > 0 and b.calls > b.max_calls:
        return RC_TOO_MANY_EVALUATIONS
    if b.singular:
        rc = P_s_stm_rhs(b.c, t, y, b.p, dydt)
        if rc == 0 and n == NZ + NZ * NZ + 1:
            rc = P_s_cost_rate(b.c, t, y, b.p, &dydt[n - 1])
        return rc
    if b.with_p:
        rc = P_b_stm_p_rhs(b.c, t, y, b.p, dydt)
        if rc == 0 and n == NZ + NZ * NZ + NZ * NP + 1:
            rc = P_b_cost_rate(b.c, t, y, b.p, &dydt[n - 1])
        return rc
    rc = P_b_stm_rhs(b.c, t, y, b.p, dydt)
    if rc == 0 and n == NZ + NZ * NZ + 1:
        rc = P_b_cost_rate(b.c, t, y, b.p, &dydt[n - 1])
    return rc



cdef int _b_tangent_jac(double t, const double* y, Py_ssize_t n, void* ctx,
                        double* J) noexcept nogil:
    """The riding flow's Jacobian dF_b/dz for the decoupled tangent propagator (FNI)."""
    cdef _b_ctx* b = <_b_ctx*> ctx
    return P_b_jac(b.c, t, y, b.p, J)

cdef class BoundaryDynamics(OdeSystem):
    """``z' = F_b(t, z, p)`` while path constraint ``c`` is active (``g = 0``).

    The control is the boundary control that keeps ``g^(q) = 0``. The costates
    follow ``-d(H + mu g^(q))/dx``.
    """

    cdef _b_ctx ctx

    def __init__(self, c, params=None):
        self.n_states = NZ
        if NP:
            self._init_params(_params(params)[:NP], PARAM_NAMES)
        self.ctx.p = self._params_ptr()
        self.ctx.c = _exact(c)
        self.ctx.singular = 0
        self.ctx.with_p = 0
        self.ctx.calls = 0
        self.ctx.max_calls = 0
        self.c_fn = _b_rhs_fn
        self.c_ctx = &self.ctx


def sample_boundary(c, double ta, double tb, za, t_eval, params=None, method="DOP853",
                    double rtol=1e-10, double atol=1e-12):
    """``(t, z)``: the boundary arc of ``c`` from ``z(ta) = za`` sampled at ``t_eval``
    (monotone from ``ta`` towards ``tb``). The same steps and dense output as FNI's
    ``solve_ivp`` on :class:`BoundaryDynamics` with ``t_eval``, in one call; a failed
    step ends the samples where it stopped, as there."""
    cdef _b_ctx ctx
    cdef double[::1] pv = _params(params)
    cdef fni_solver sv
    cdef fni_options opt
    cdef Py_ssize_t m, i, j, got = 0, nxt
    cdef double t, eps100 = 100 * 2.220446049250313e-16
    cdef int rc = 0
    y0 = np.array(za, dtype=np.float64).reshape(-1)
    if y0.shape[0] != NZ:
        raise ValueError(f"za must have {NZ} values")
    te = np.ascontiguousarray(t_eval, dtype=np.float64).reshape(-1)
    m = te.shape[0]
    cdef bint forward = tb > ta
    cdef const double[::1] ts = te if forward else np.ascontiguousarray(te[::-1])
    rv = np.full(NZ, rtol if rtol > eps100 else eps100)
    av = np.full(NZ, atol)
    cdef double[::1] rview = rv
    cdef double[::1] aview = av
    cdef double[::1] y0v = y0
    Z = np.empty((m, NZ))
    T = np.empty(m)
    cdef double[:, ::1] Zv = Z
    cdef double[::1] Tv = T
    ctx.p = &pv[0]
    ctx.c = _exact(c)
    ctx.singular = 0
    ctx.with_p = 0
    ctx.calls = 0
    ctx.max_calls = 0
    fni_options_init(&opt)
    opt.rtol_vec = &rview[0]
    opt.atol_vec = &aview[0]
    opt.first_step = -1.0
    opt.max_step = INFINITY
    opt.event_detection = FNI_EVENTS_ENDPOINTS
    opt.n_interior = 4
    meth = {"RK23": FNI_RK23, "RK45": FNI_RK45, "DOP853": FNI_DOP853}[method]
    sv.mem = NULL
    rc = fni_solver_init(&sv, meth, _b_rhs_fn, &ctx, NZ, ta, &y0v[0], tb, &opt)
    try:
        if rc != 0:
            raise RuntimeError(f"sample_boundary: solver init failed with code {rc}")
        i = 0 if forward else m              # next sample (ts ascending)
        while sv.status == FNI_RUNNING:
            with nogil:
                rc = fni_solver_step(&sv)
            if rc != 0:
                raise RuntimeError("a native right-hand side or event function returned an error code")
            t = sv.t
            if forward:
                nxt = i
                while nxt < m and ts[nxt] <= t:
                    nxt += 1
                if nxt > i:
                    rc = fni_solver_ensure_dense(&sv)
                    if rc != 0:
                        raise RuntimeError("sample_boundary: dense output failed")
                    for j in range(i, nxt):
                        Tv[got] = ts[j]
                        fni_solver_dense_eval(&sv, ts[j], &Zv[got, 0])
                        got += 1
                    i = nxt
            else:
                nxt = i
                while nxt > 0 and ts[nxt - 1] >= t:
                    nxt -= 1
                if i > nxt:
                    rc = fni_solver_ensure_dense(&sv)
                    if rc != 0:
                        raise RuntimeError("sample_boundary: dense output failed")
                    for j in range(i - 1, nxt - 1, -1):
                        Tv[got] = ts[j]
                        fni_solver_dense_eval(&sv, ts[j], &Zv[got, 0])
                        got += 1
                    i = nxt
    finally:
        fni_solver_free(&sv)
    return T[:got], Z[:got]


def boundary_rhs(c, double t, z, params=None):
    """``F_b(t, z, p)`` (NZ,) on a boundary arc of constraint ``c``."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_b_rhs(k, t, &zv[0], &pv[0], &ov[0]), "boundary_rhs")
    return out


def boundary_jacobian(c, double t, z, params=None):
    """``dF_b/dz`` (NZ, NZ)."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ * NZ)
    cdef double[::1] ov = out
    _check(P_b_jac(k, t, &zv[0], &pv[0], &ov[0]), "boundary_jacobian")
    return out.reshape(NZ, NZ)


def boundary_dfdt(c, double t, z, params=None):
    """``dF_b/dt`` (NZ,) at fixed ``z`` on the boundary arc ``c``."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_b_dfdt(k, t, &zv[0], &pv[0], &ov[0]), "boundary_dfdt")
    return out


def boundary_dfdp(c, double t, z, params=None):
    """``dF_b/dp`` (NZ, NP) on the boundary arc ``c``: the parameters' part of the riding
    flow, the source of its sensitivities ``Psi' = (dF_b/dz) Psi + dF_b/dp``."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ * NP1)
    cdef double[::1] ov = out
    _check(P_b_dfdp(k, t, &zv[0], &pv[0], &ov[0]), "boundary_dfdp")
    return out.reshape(NZ, NP1)[:, :NP].copy()


def boundary_control(c, double t, z, params=None):
    """The control (NU,) that keeps constraint ``c`` at ``g = 0``."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(max(NU, 1))
    cdef double[::1] ov = out
    _check(P_b_control(k, t, &zv[0], &pv[0], &ov[0]), "boundary_control")
    return out[:NU]


def boundary_multiplier(c, double t, z, params=None):
    """``mu`` of ``H + mu g^(q)`` on a boundary arc of constraint ``c``; for an arc
    that rides a set of limits, the array of their ``mu`` (in ``arc_constraints`` order)."""
    cdef int k = _exact(c)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double mu[MSET]
    for i in range(MSET):
        mu[i] = 0.0
    _check(P_b_multiplier(k, t, &zv[0], &pv[0], &mu[0]), "boundary_multiplier")
    if k < NC:
        return mu[0]
    return np.array([mu[i] for i in range(len(BOUNDARY_SETS[k - NC]))])


