def propagate_boundary(c, double t0, z0, double t1, params=None, *, stm=False, cost=False,
                       method="DOP853", double rtol=1e-10, double atol=1e-12, first_step=None,
                       double max_step=np.inf, Py_ssize_t max_nfev=0, stm_rtol=None,
                       held_events=False, Py_ssize_t max_held_resets=64, tangent_rtol=None,
                       Py_ssize_t tangent_depth=4, int tangent_order=6,
                       Py_ssize_t held_interior=0, param_sensitivity=False):
    """Integrate along a boundary arc of constraint ``c`` from ``t0`` to ``t1``.

    The arc's control holds ``g^(q) = 0``, so ``g`` stays at zero if ``N = 0``
    at ``t0``: its own limit is not watched. With ``held_events`` (riding
    solved at run time) the held set of the riding program is fixed between
    events, one guard per control marks where it changes, and the step restarts
    there instead of crossing the kink in the flow; the flow is continuous
    through it, so ``z`` and the STM do not jump. More than ``max_held_resets``
    changes, or a change the riding cannot follow, falls back to the integration
    without events. The guards are tested at each step's end, and with
    ``held_interior`` also at that many points inside it on the interpolant (rule R78,
    Lemma HE): a control that reaches its bound and leaves it within one step has
    two roots there, which the ends alone cancel. ``max_nfev`` is as in :func:`propagate`. Returns a dict with
    ``t``, ``z``, ``stm`` (NZ, NZ) or None, ``cost`` or None, ``dz_dt1``,
    ``nfev``, ``status`` and ``held_resets`` (None without events).

    With ``tangent_rtol`` (and ``stm`` without ``cost``), ``z`` is integrated alone and
    the STM comes from FNI's decoupled tangent propagator: one RK4 step of
    ``Phi' = (dF_b/dz) Phi`` per accepted step of ``z``, with its own error control at
    ``tangent_rtol``, instead of the variational equations at every stage.

    With ``param_sensitivity`` (and ``stm``) the result has ``dz_dp`` (NZ, NP) too: ``Psi' =
    (dF_b/dz) Psi + dF_b/dp`` from zero, the generated ``boundary_dfdp`` (not decoupled).
    Held-set changes leave it continuous, as the flow is.
    """
    if held_events and NH:
        r = _propagate_held(_exact(c), t0, z0, t1, params, stm, cost, method, rtol, atol,
                            first_step, max_step, max_nfev, stm_rtol, max_held_resets,
                            tangent_rtol, tangent_depth, tangent_order, held_interior,
                            param_sensitivity)
        if r is not None:
            return r
    return _propagate_on(_exact(c), 0, t0, z0, t1, params, stm, cost, method, rtol, atol,
                         first_step, max_step, max_nfev, stm_rtol, param_sensitivity)


cdef struct _held_shared:
    double t
    double z[NZ]
    int filled
    double g[NH1]
    int failed


cdef struct _held_ctx:
    const double* p
    int c
    int k
    _held_shared* shared


cdef int _held_fn(double t, const double* y, Py_ssize_t n, void* ctx, double* g) noexcept nogil:
    cdef _held_ctx* h = <_held_ctx*> ctx
    cdef _held_shared* v = h.shared
    cdef int rc
    if not (v.filled and v.t == t and memcmp(v.z, y, NZ * sizeof(double)) == 0):
        rc = P_b_held_guards(h.c, t, y, h.p, v.g)
        if rc != 0:
            return rc
        v.t = t
        memcpy(v.z, y, NZ * sizeof(double))
        v.filled = 1
    g[0] = v.g[h.k]
    return 0


cdef int _held_reset(Py_ssize_t event, double t, double* y, Py_ssize_t n, void* ctx) noexcept nogil:
    """At a root of guard ``event``: the next held set becomes the fixed one. The flow is
    continuous through the change, so ``y`` (and the STM in it) is left alone."""
    cdef _held_ctx* h = (<_held_ctx*> ctx) + event
    cdef int held[NH1]
    if P_b_held_flip(h.c, t, y, h.p, h.k, held) != 0:
        h.shared.failed = 1
        return FNI_RESET_STOP
    h.shared.filled = 0
    return FNI_RESET_CONTINUE


def _propagate_held(int c, double t0, z0, double t1, params, stm, cost, method, double rtol,
                    double atol, first_step, double max_step, Py_ssize_t max_nfev, stm_rtol,
                    Py_ssize_t max_resets, tangent_rtol=None, Py_ssize_t tangent_depth=4,
                    int tangent_order=6, Py_ssize_t n_interior=0, param_sensitivity=False):
    """:func:`propagate_boundary` with held-set events, or None to integrate without."""
    cdef _b_ctx ctx
    cdef fni_options opt
    cdef fni_hybrid_options hopt
    cdef fni_stats st
    cdef fni_event events[NH1]
    cdef _held_ctx hc[NH1]
    cdef _held_shared shared
    cdef int held[NH1]
    cdef int rc, meth, k
    if param_sensitivity and not stm:
        raise ValueError("param_sensitivity needs stm=True")
    cdef bint decoupled = (bool(stm) and not cost and tangent_rtol is not None
                           and not param_sensitivity)
    cdef fni_tangent tg
    cdef fni_tangent* tgp = NULL
    cdef double[::1] Xv
    if decoupled:
        stm = False                 # z alone; the STM is the tangent's
    cdef Py_ssize_t n_psi = NZ * NP if param_sensitivity else 0
    cdef Py_ssize_t ny = NZ + (NZ * NZ if stm else 0) + n_psi + (1 if cost else 0)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}")
    meth = _METHODS[method]
    ctx.c = c
    ctx.singular = 0
    ctx.with_p = 1 if param_sensitivity else 0
    ctx.calls = 0
    ctx.max_calls = max_nfev
    _setup_options(&opt, rtol, atol, first_step, max_step, n_interior)
    cdef double[::1] rvec, avec
    if stm and stm_rtol is not None:
        tolerances = _tolerances(ny, NZ * NZ + n_psi, rtol, atol, float(stm_rtol))
        rvec, avec = tolerances
        opt.rtol_vec = &rvec[0]
        opt.atol_vec = &avec[0]
    p_arr = _params(params)
    y = _initial_y(_buffer(z0, NZ, "z0")[:NZ], stm, ny)
    y_out = np.zeros(ny)
    cdef double[::1] pv = p_arr
    cdef double[::1] yv = y
    cdef double[::1] yo = y_out
    cdef fni_rhs_fn fn = _b_stm_fn if stm else _b_rhs_fn
    ctx.p = &pv[0]
    shared.filled = 0
    shared.failed = 0
    for k in range(NH):
        hc[k].p = &pv[0]
        hc[k].c = c
        hc[k].k = k
        hc[k].shared = &shared
        events[k].fn = _held_fn
        events[k].ctx = &hc[k]
        events[k].direction = 0.0
        events[k].max_events = 1.0
    hopt.max_resets = max_resets
    hopt.min_dwell = 0.0
    hopt.reselect_step = False
    X = None
    if decoupled:
        X = np.eye(NZ).reshape(-1)
        Xv = X
        fni_tangent_init(&tg)
        tg.jac = _b_tangent_jac
        tg.ctx = &ctx
        tg.m = NZ
        tg.X = &Xv[0]
        tg.rtol = float(tangent_rtol)
        tg.atol = float(tangent_rtol)      # entries are O(1) relative to the identity at t0
        tg.max_depth = tangent_depth
        tg.order = tangent_order
        tgp = &tg               # held-set changes leave the STM continuous (no reset)
    with nogil:
        rc = P_b_held_start(c, t0, &yv[0], &pv[0], held)
        if rc == 0:
            P_b_held_fix(c, held)
            rc = fni_integrate_hybrid_tangent(meth, fn, &ctx, ny, t0, &yv[0], t1, &opt, events,
                                              NH, _held_reset, &hc[0], &hopt, &yo[0], NULL,
                                              NULL, NULL, NULL, NULL, 0, &st, NULL, tgp)
        P_b_held_fix(c, NULL)
    if rc != FNI_OK or shared.failed or st.status != 0:
        return None
    return HeldPropagationSuccess(
        t=st.t_final,
        z=y_out[:NZ].copy(),
        stm=(X.reshape(NZ, NZ) if decoupled else
             y_out[NZ:NZ + NZ * NZ].reshape(NZ, NZ).copy() if stm else None),
        cost=float(y_out[ny - 1]) if cost else None,
        dz_dp=(y_out[NZ + NZ * NZ:NZ + NZ * NZ + n_psi].reshape(NZ, NP).copy()
               if param_sensitivity else None),
        dz_dt1=boundary_rhs(c, st.t_final, y_out[:NZ], p_arr[:NP] if NP else None),
        nfev=st.nfev,
        held_resets=st.n_records,
        tangent=TangentWork(pieces=tg.n_pieces, jacobians=tg.n_jac) if decoupled else None,
    )


def _propagate_on(int c, int singular, double t0, z0, double t1, params, stm, cost, method,
                  double rtol, double atol, first_step, double max_step, Py_ssize_t max_nfev,
                  stm_rtol=None, param_sensitivity=False):
    cdef _b_ctx ctx
    cdef fni_options opt
    cdef fni_stats st
    cdef int rc, meth
    if param_sensitivity and (singular or not stm):
        raise ValueError("param_sensitivity needs stm=True on a boundary arc")
    cdef Py_ssize_t n_psi = NZ * NP if param_sensitivity else 0
    cdef Py_ssize_t ny = NZ + (NZ * NZ if stm else 0) + n_psi + (1 if cost else 0)
    ctx.c = c
    ctx.singular = singular
    ctx.with_p = 1 if param_sensitivity else 0
    ctx.calls = 0
    ctx.max_calls = max_nfev
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}")
    meth = _METHODS[method]
    _setup_options(&opt, rtol, atol, first_step, max_step, 0)
    cdef double[::1] rvec, avec
    if stm and stm_rtol is not None:
        tolerances = _tolerances(ny, NZ * NZ + n_psi, rtol, atol, float(stm_rtol))
        rvec, avec = tolerances
        opt.rtol_vec = &rvec[0]
        opt.atol_vec = &avec[0]
    p_arr = _params(params)
    y = _initial_y(_buffer(z0, NZ, "z0")[:NZ], stm, ny)
    y_out = np.zeros(ny)
    cdef double[::1] pv = p_arr
    cdef double[::1] yv = y
    cdef double[::1] yo = y_out
    cdef fni_rhs_fn fn = _b_stm_fn if stm else _b_rhs_fn
    ctx.p = &pv[0]
    with nogil:
        rc = fni_integrate(meth, fn, &ctx, ny, t0, &yv[0], t1,
                           &opt, NULL, 0, &yo[0], NULL, NULL, NULL, 0, &st)
    if rc != FNI_OK:
        raise RuntimeError(f"integration failed with code {rc}")
    if st.status != 0:
        return PropagationFailure(reason=PropagationFailureReason(st.status), t=st.t_final,
                                  z=y_out[:NZ].copy(), nfev=st.nfev)
    return PropagationSuccess(
        t=st.t_final,
        z=y_out[:NZ].copy(),
        stm=y_out[NZ:NZ + NZ * NZ].reshape(NZ, NZ).copy() if stm else None,
        cost=float(y_out[ny - 1]) if cost else None,
        dz_dp=(y_out[NZ + NZ * NZ:NZ + NZ * NZ + n_psi].reshape(NZ, NP).copy()
               if param_sensitivity else None),
        dz_dt1=(singular_rhs if singular else boundary_rhs)(
            ctx.c, st.t_final, y_out[:NZ], p_arr[:NP] if NP else None),
        nfev=st.nfev,
    )


