# -----------------------------------------------------------------------------
# Arc-by-arc propagation with the state transition matrix
# -----------------------------------------------------------------------------

cdef enum:
    STATUS_TOO_MANY_SWITCHES = -2
    STATUS_JUMP_FAILED = -3
    STATUS_CONSTRAINT_VIOLATED = -4
    STATUS_NEEDS_DENSE = -5

STATUS_VIOLATED = STATUS_CONSTRAINT_VIOLATED


cdef struct _switch_ctx:
    _ctx* c
    const int* kind     # per FNI event: its index among the NE (modes, rates, kinks)
    int stm
    double* sw_t
    int* sw_k
    Py_ssize_t* n_sw
    Py_ssize_t max_sw   # with kinks, FNI's reset limit is off and this one counts switches
    int jump_failed
    int violated
    int needs_dense     # a penalty came on, and the sparse Phi leaves out what it couples
    int too_many


cdef int _flag_after(int k, double t, const double* y, _ctx* c) noexcept nogil:
    """Arc flag ``k`` just after its mode function crosses zero at ``t``.

    The flag follows the side the flow moves to, from the sign of the mode
    function's rate there: a path constraint's flag is 1 when ``dg/dt > 0``
    (entering the violated side), a bang-bang flag 1 (upper bound) when
    ``dS/dt < 0``. So a "crossing" that rounding reports where the function
    starts at zero leaves the flag alone. A tangential zero (rate 0) flips it."""
    cdef double Gd[NC1]
    cdef double St[NSW1]
    cdef double Sz[NSW1 * NZ]
    cdef double Sp[NSW1 * NP1]
    cdef double F[NZ]
    cdef double Sdot
    cdef int i
    if k >= NSW and P_constraint_rate_arc(t, y, c.p, c.arc, Gd) == 0:
        if Gd[k - NSW] > 0:
            return 1
        if Gd[k - NSW] < 0:
            return 0
    if k < NSW and P_switching_grad(t, y, c.p, St, Sz, Sp) == 0 \
            and P_rhs_arc(t, y, c.p, c.arc, F) == 0:
        Sdot = St[k]
        for i in range(NZ):
            Sdot += Sz[k * NZ + i] * F[i]
        if Sdot < 0:
            return 1
        if Sdot > 0:
            return 0
    return 1 - c.arc[k]


cdef int _switch_reset(Py_ssize_t event, double t, double* y, Py_ssize_t n,
                       void* ctx) noexcept nogil:
    """FNI reset map at a mode change: record it, jump the STM, set the arc.

    A path constraint marked to stop ends the integration when it becomes
    violated."""
    cdef _switch_ctx* r = <_switch_ctx*> ctx
    cdef int k = r.kind[event]
    if k >= NM:
        return FNI_RESET_CONTINUE       # a saturation kink: restart the step there
    if r.n_sw[0] >= r.max_sw:
        r.too_many = 1
        return FNI_RESET_STOP
    cdef int flag = _flag_after(k, t, y, r.c)
    if k < NSW and flag == r.c.arc[k]:
        return FNI_RESET_CONTINUE       # already on that side: not a switch
    r.sw_t[r.n_sw[0]] = t
    r.sw_k[r.n_sw[0]] = k
    r.n_sw[0] += 1
    if k >= NSW and flag == 1 and r.c.stop_on[k - NSW]:
        r.violated = 1
        return FNI_RESET_STOP
    if PENALTY_FLAGS and r.c.sparse_stm and k >= NSW and flag == 1:
        r.needs_dense = 1
        return FNI_RESET_STOP
    if r.stm and k < NSW and (P_stm_sparse_jump(k, t, y, r.c.p, r.c.arc) if r.c.sparse_stm
                              else P_stm_jump(k, t, y, r.c.p, r.c.arc, r.c.with_p)) != 0:
        r.jump_failed = 1
        return FNI_RESET_STOP
    r.c.arc[k] = flag
    return FNI_RESET_CONTINUE


cdef inline fni_rhs_fn fn_of(int stm) noexcept nogil:
    return _stm_fn if stm else _rhs_arc_fn


cdef int _propagate(int method, _ctx* ctx, int stm, Py_ssize_t ny, double t0, double* y,
                    double t1, const fni_options* opt, double* y_out, double* sw_t,
                    int* sw_k, Py_ssize_t max_sw, Py_ssize_t* n_sw, Py_ssize_t* nfev,
                    int* status, double* t_final) noexcept nogil:
    """One hybrid integration in FNI: each mode function is a guard, and its
    reset map jumps the STM (saltation matrix) and sets the arc. Each path
    constraint also gets a plain event on ``dg/dt`` (no reset): FNI splits the
    step at its roots, the peaks and troughs of ``g``, so a violation that
    starts and ends inside one step is still found."""
    cdef fni_event events[NE1]
    cdef _ev_ctx evc[NE1]
    cdef _guard_values shared
    cdef int kind[NE1]
    cdef fni_hybrid_options hopt
    cdef _switch_ctx rctx
    cdef fni_stats st
    cdef int k, rc
    cdef Py_ssize_t i, ne = 0

    n_sw[0] = 0
    shared.filled = 0
    for k in range(NC if ctx.constraint_events else 0):
        if ctx.stop_on[k] and ctx.arc[NSW + k]:
            # Already violated at t0: stop before the first step.
            for i in range(ny):
                y_out[i] = y[i]
            nfev[0] = 0
            t_final[0] = t0
            status[0] = STATUS_CONSTRAINT_VIOLATED
            return FNI_OK
    for k in range(NE):
        if not ctx.constraint_events and NSW <= k < NM + NC:
            continue                    # the path constraints' guards
        if k < NSW and ctx.frozen[k]:
            continue                    # a control held at one bound
        evc[ne].p = ctx.p
        evc[ne].arc = ctx.arc
        evc[ne].shared = &shared
        kind[ne] = k
        if k < NM:
            evc[ne].k = k
            events[ne].fn = _event_fn
        elif k < NM + NC:
            evc[ne].k = k - NM
            events[ne].fn = _rate_fn
        else:
            evc[ne].k = k - NM - NC
            events[ne].fn = _kink_fn
        events[ne].ctx = &evc[ne]
        events[ne].direction = 0.0
        # Mode and kink guards stop the step (a reset); the peaks of g only split it.
        events[ne].max_events = INFINITY if NM <= k < NM + NC else 1.0
        ne += 1
    hopt.max_resets = -1 if NK else max_sw
    hopt.min_dwell = 0.0
    hopt.reselect_step = False
    rctx.c = ctx
    rctx.kind = kind
    rctx.stm = stm
    rctx.sw_t = sw_t
    rctx.sw_k = sw_k
    rctx.n_sw = n_sw
    rctx.max_sw = max_sw
    rctx.jump_failed = 0
    rctx.violated = 0
    rctx.needs_dense = 0
    rctx.too_many = 0
    rc = fni_integrate_hybrid(method, fn_of(stm), ctx, ny, t0, y, t1, opt, events, ne,
                              _switch_reset, &rctx, &hopt, y_out, NULL, NULL, NULL, NULL,
                              NULL, 0, &st, NULL)
    nfev[0] = st.nfev
    t_final[0] = st.t_final
    if rc != FNI_OK:
        return rc
    if rctx.needs_dense:
        status[0] = STATUS_NEEDS_DENSE
    elif rctx.violated:
        status[0] = STATUS_CONSTRAINT_VIOLATED
    elif rctx.jump_failed:
        status[0] = STATUS_JUMP_FAILED
    elif rctx.too_many or st.status == FNI_STATUS_RESET_LIMIT:
        status[0] = STATUS_TOO_MANY_SWITCHES
    else:
        status[0] = st.status
    return FNI_OK


def _tolerances(Py_ssize_t ny, Py_ssize_t n_sens, double rtol, double atol, stm_rtol):
    """Per-component ``(rtol, atol)``: the sensitivities after ``z`` get their own tolerance.

    Step control then follows ``z``, and the steps fall by a factor of two or three. A Newton
    iteration needs its Jacobian far less accurately than it needs its residual.
    """
    r, a = np.full(ny, rtol), np.full(ny, atol)
    r[NZ:NZ + n_sens] = stm_rtol
    a[NZ:NZ + n_sens] = stm_rtol
    return r, a


cdef int _setup_options(fni_options* opt, double rtol, double atol, first_step,
                        double max_step, Py_ssize_t n_interior) except -1:
    if not max_step > 0:
        raise ValueError("max_step must be positive")
    if n_interior < 0:
        raise ValueError("n_interior must be non-negative")
    fni_options_init(opt)
    if (NC or NSW) and n_interior:
        opt.event_detection = FNI_EVENTS_INTERIOR
        opt.n_interior = n_interior
    opt.rtol = rtol
    opt.atol = atol
    opt.first_step = -1.0 if first_step is None else float(first_step)
    opt.max_step = max_step
    return 0


def _layout(stm, param_sensitivity, cost, Py_ssize_t n_phi=NZ * NZ):
    if param_sensitivity and not stm:
        raise ValueError("param_sensitivity requires stm=True")
    return NZ + (n_phi if stm else 0) + (NZ * NP if param_sensitivity else 0) + (1 if cost else 0)


def _split_events(times, index):
    """Bang-bang switches and path-constraint crossings, from the combined event record."""
    times = np.asarray(times)
    index = np.asarray(index, dtype=np.intp)
    sw = index < NSW
    return times[sw], index[sw], times[~sw], index[~sw] - NSW


def _split_events_rows(times, index, n):
    """:func:`_split_events` for padded (m, width) arrays with ``n`` valid entries per row."""
    m, width = index.shape
    valid = np.arange(width)[None, :] < n[:, None]
    out = []
    for keep in (valid & (index < NSW), valid & (index >= NSW)):
        order = np.argsort(~keep, axis=1, kind="stable")
        count = keep.sum(axis=1)
        t = np.take_along_axis(times, order, axis=1)
        k = np.take_along_axis(index, order, axis=1)
        pad = np.arange(width)[None, :] >= count[:, None]
        t = np.where(pad, np.nan, t)
        k = np.where(pad, -1, k)
        out.append((t, k, count))
    (st, sk, sn), (ct, ck, cn) = out
    ck = np.where(ck >= 0, ck - NSW, -1)
    return st, sk, sn, ct, ck, cn


def _initial_y(z, stm, Py_ssize_t ny):
    y = np.zeros(ny)
    y[:NZ] = z
    if stm:
        y[NZ:NZ + NZ * NZ] = np.eye(NZ).reshape(-1)
    return y


def _phi_entries():
    """Where the entries of a sparse ``Phi`` sit in the flat ``NZ x NZ`` matrix."""
    out = np.zeros(NPHI, dtype=np.intc)
    cdef int[::1] view = out
    P_stm_indices(&view[0])
    return out


PHI_ENTRIES = _phi_entries()


def propagate(double t0, z0, double t1, params=None, *, stm=False, param_sensitivity=False,
              cost=False, arc=None, method="DOP853", double rtol=1e-10, double atol=1e-12,
              first_step=None, double max_step=np.inf, Py_ssize_t max_switches=10000,
              terminate=False, Py_ssize_t n_interior=4, constraint_events=True, frozen=(),
              Py_ssize_t max_nfev=0, stm_rtol=None, sparse_stm=True):
    """Integrate the extremal from ``z0 = [x0, lambda0]`` from ``t0`` to ``t1``.

    The integration runs arc by arc and stops at every switch, so each
    bang-bang arc is integrated with its control fixed and no step straddles
    a discontinuity. Every crossing of a path constraint's ``g = 0`` is
    located the same way, and its penalty (if it has one) switches on or off
    there. Runs without the GIL. This is the forward map
    ``lambda0 -> trajectory``; it knows nothing about how ``lambda0`` was chosen.

    Parameters
    ----------
    stm : bool
        Also propagate the state transition matrix ``Phi = dz(t1)/dz(t0)``,
        including its jump at every switch.
    param_sensitivity : bool
        Also propagate ``Psi = dz(t1)/dp`` (requires ``stm``).
    cost : bool
        Also accumulate ``J = int_{t0}^{t1} L dt`` (the running cost at ``u*``).
    arc : array_like of 0/1, optional
        The ``N_MODES`` flags at ``t0`` (see :class:`ArcDynamics`). By
        default, from the signs of the mode functions.
    max_switches : int
        The most mode changes (switches and constraint crossings) allowed.
    terminate : bool, int, str or sequence
        Path constraints that stop the integration when they become violated:
        ``True`` for all, or their indices or names. The result then has
        status -4 and ``t`` is the time of the violation (``t0`` if ``z0``
        already violates one).
    n_interior : int
        With path constraints or bang-bang controls, also test the guards' signs at
        this many points inside every step (FNI's ``event_detection="interior"``), so a
        peak and a trough of ``g`` in the same step are told apart, and so is a
        switching function's pair of zeros: on a smooth coast the steps grow long,
        and a whole burn of a minimum-fuel transfer fit inside one (Observation
        O14). ``0`` tests only the ends of each step. The peaks and troughs of ``g``
        are guards too, so between test points ``g`` crosses zero at most once.
    constraint_events : bool
        ``False`` ignores the path constraints: no crossings are located and
        their penalties stay off. Exact multi-arc shooting uses this on the
        arcs where the limit is inactive.
    frozen : sequence of int
        Switching functions not watched: their bang-bang controls hold the
        bound ``arc`` gives them, whatever the sign of ``S``. Exact
        multi-arc shooting uses this beside singular arcs.
    max_nfev : int
        If positive, fail (``RuntimeError``) after this many evaluations of
        the right-hand side, so a trajectory that runs into a singularity
        fails fast instead of shrinking its steps for millions of them.

    sparse_stm : bool
        Integrate only the entries of ``Phi`` that can be nonzero, when few enough of them
        are (``STM_IS_SPARSE``); ``stm`` still comes back whole. False is for comparing.

    Returns
    -------
    dict
        ``t`` (final time), ``z`` (NZ,), ``stm`` (NZ, NZ) or None, ``dz_dp``
        (NZ, NP) or None, ``cost`` (float) or None, ``dz_dt1`` (the dynamics
        at the end, NZ), ``switch_times``, ``switch_index``,
        ``constraint_times``, ``constraint_index`` (crossings of ``g = 0``, in
        either direction), ``arc0``, ``arc`` (final), ``nfev`` and ``status``
        (0 finished, -1 step size too small, -2 too many switches, -3
        tangential switch, -4 path constraint violated).
    """
    cdef fni_options opt
    cdef _ctx ctx
    cdef Py_ssize_t ny, n_sw = 0, nfev = 0, k
    cdef int status = 0, meth, rc
    cdef double t_final = t0
    cdef int do_stm = 1 if stm else 0
    cdef int sparse = 1 if stm and sparse_stm and SPARSE_STM and not param_sensitivity else 0
    cdef Py_ssize_t n_phi = NPHI if sparse else NZ * NZ

    ny = _layout(stm, param_sensitivity, cost, n_phi)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}")
    meth = _METHODS[method]
    if max_switches < 0:
        raise ValueError("max_switches must be >= 0")
    _setup_options(&opt, rtol, atol, first_step, max_step, n_interior)
    cdef double[::1] rvec, avec
    if stm and stm_rtol is not None:
        tolerances = _tolerances(ny, _layout(stm, param_sensitivity, False, n_phi) - NZ,
                                 rtol, atol, float(stm_rtol))
        rvec, avec = tolerances
        opt.rtol_vec = &rvec[0]
        opt.atol_vec = &avec[0]
    z = _buffer(z0, NZ, "z0")
    p_arr = _params(params)
    arc0 = initial_arc(t0, z[:NZ], p_arr[:NP] if NP else None) if arc is None else _arc(arc)[:NM]
    if not constraint_events:
        arc0 = np.array(arc0, dtype=np.intc)
        arc0[NSW:] = 0
    arc_buf = _arc(arc0)
    stop = _stop_mask(terminate)
    dense_again = dict(param_sensitivity=param_sensitivity, cost=cost, arc=arc, method=method,
                       rtol=rtol, atol=atol, first_step=first_step, max_step=max_step,
                       max_switches=max_switches, terminate=terminate, n_interior=n_interior,
                       constraint_events=constraint_events, frozen=frozen, max_nfev=max_nfev,
                       stm_rtol=stm_rtol, sparse_stm=False)
    if PENALTY_FLAGS and sparse and any(np.asarray(arc0)[NSW:]):
        return propagate(t0, z0, t1, params, stm=True, **dense_again)

    y = _initial_y(z[:NZ], False, ny)
    if stm:
        identity = np.eye(NZ).reshape(-1)
        y[NZ:NZ + n_phi] = identity[PHI_ENTRIES] if sparse else identity
    y_out = np.zeros(ny)
    sw_t = np.zeros(max(max_switches, 1))
    sw_k = np.zeros(max(max_switches, 1), dtype=np.intc)

    cdef double[::1] pv = p_arr
    cdef double[::1] yv = y
    cdef double[::1] yo = y_out
    cdef double[::1] tv = sw_t
    cdef int[::1] kv = sw_k
    ctx.p = &pv[0]
    ctx.with_p = 1 if param_sensitivity else 0
    ctx.sparse_stm = sparse
    ctx.with_cost = 1 if cost else 0
    ctx.constraint_events = 1 if constraint_events else 0
    ctx.calls = 0
    ctx.max_calls = max_nfev
    for k in range(NSW1):
        ctx.frozen[k] = 0
    for k in frozen:
        if not 0 <= k < NSW:
            raise ValueError(f"frozen switching function {k} out of range ({NSW})")
        ctx.frozen[k] = 1
    for k in range(NM):
        ctx.arc[k] = arc_buf[k]
    for k in range(NC1):
        ctx.stop_on[k] = stop[k]

    with nogil:
        rc = _propagate(meth, &ctx, do_stm, ny, t0, &yv[0], t1, &opt, &yo[0], &tv[0], &kv[0],
                        max_switches, &n_sw, &nfev, &status, &t_final)
    if rc != FNI_OK:
        raise RuntimeError(f"integration failed with code {rc}")
    if status == STATUS_NEEDS_DENSE:
        return propagate(t0, z0, t1, params, stm=True, **dense_again)

    arc_end = np.array([ctx.arc[k] for k in range(NM)], dtype=np.intc)
    o = NZ + n_phi
    st, sk, ct, ck = _split_events(sw_t[:n_sw], sw_k[:n_sw])
    st, ct, a0 = st.copy(), ct.copy(), np.asarray(arc0, dtype=np.intc)
    if status != 0:
        return FreePropagationFailure(reason=PropagationFailureReason(status), t=t_final, z=y_out[:NZ].copy(),
                                      nfev=nfev, switch_times=st, switch_index=sk, constraint_times=ct,
                                      constraint_index=ck, arc0=a0, arc=arc_end)
    if stm:
        phi = np.zeros(NZ * NZ)
        phi[PHI_ENTRIES if sparse else slice(None)] = y_out[NZ:o]
    return FreePropagationSuccess(
        t=t_final,
        z=y_out[:NZ].copy(),
        stm=phi.reshape(NZ, NZ) if stm else None,
        dz_dp=y_out[o:o + NZ * NP].reshape(NZ, NP).copy() if param_sensitivity else None,
        cost=float(y_out[ny - 1]) if cost else None,
        dz_dt1=rhs_arc(t_final, y_out[:NZ], p_arr[:NP] if NP else None, arc_end if NM else None),
        nfev=nfev,
        switch_times=st,
        switch_index=sk,
        constraint_times=ct,
        constraint_index=ck,
        arc0=a0,
        arc=arc_end,
    )


cdef int _propagate_rows(int meth, int do_stm, int with_p, int with_cost, Py_ssize_t ny,
                         const double* p, const double[::1] t0, const double[::1] t1,
                         double[:, ::1] y, double[:, ::1] y_out, const int[:, ::1] arc0,
                         int[:, ::1] arc_end, double[:, ::1] sw_t, int[:, ::1] sw_k,
                         Py_ssize_t max_sw, Py_ssize_t[::1] n_sw, Py_ssize_t[::1] nfev,
                         int[::1] status, double[::1] t_final, const fni_options* opt,
                         const int* stop_on, Py_ssize_t start, Py_ssize_t stop) noexcept nogil:
    cdef _ctx ctx
    cdef Py_ssize_t r, k
    cdef int rc
    ctx.p = p
    ctx.with_p = with_p
    ctx.sparse_stm = 0
    ctx.with_cost = with_cost
    ctx.constraint_events = 1
    ctx.calls = 0
    ctx.max_calls = 0
    for k in range(NSW1):
        ctx.frozen[k] = 0
    for k in range(NC1):
        ctx.stop_on[k] = stop_on[k]
    for r in range(start, stop):
        for k in range(NM):
            ctx.arc[k] = arc0[r, k]
        rc = _propagate(meth, &ctx, do_stm, ny, t0[r], &y[r, 0], t1[r], opt, &y_out[r, 0],
                        &sw_t[r, 0], &sw_k[r, 0], max_sw, &n_sw[r], &nfev[r], &status[r],
                        &t_final[r])
        if rc != FNI_OK:
            return rc
        for k in range(NM):
            arc_end[r, k] = ctx.arc[k]
    return FNI_OK


def propagate_batch(t0, z0, t1, params=None, *, stm=False, param_sensitivity=False, cost=False,
                    arc=None, method="DOP853", double rtol=1e-10, double atol=1e-12,
                    first_step=None, double max_step=np.inf, Py_ssize_t max_switches=64,
                    n_threads=1, terminate=False, Py_ssize_t n_interior=4):
    """:func:`propagate` for many initial states at once, without the GIL.

    ``z0`` has shape (m, NZ); ``t0`` and ``t1`` are scalars or length-m
    arrays. All rows share ``params``. With ``n_threads > 1`` the rows are
    split across threads that run in parallel. Each row gives exactly the
    result of :func:`propagate`.

    Returns a dict of arrays with a leading dimension m: ``t``, ``z``,
    ``stm``, ``dz_dp``, ``cost`` (None when not requested), ``switch_times``
    (m, max_switches; NaN past ``n_switches``), ``switch_index`` (-1 past it),
    ``n_switches``, ``constraint_times``, ``constraint_index`` and
    ``n_crossings`` (padded the same way), ``arc0``, ``arc``, ``nfev`` and
    ``status``. ``max_switches`` bounds switches and crossings together.
    """
    cdef fni_options opt
    cdef Py_ssize_t m, ny, r, k
    cdef int meth
    from concurrent.futures import ThreadPoolExecutor

    ny = _layout(stm, param_sensitivity, cost)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}")
    meth = _METHODS[method]
    if max_switches < 0:
        raise ValueError("max_switches must be >= 0")
    _setup_options(&opt, rtol, atol, first_step, max_step, n_interior)
    Z = np.array(z0, dtype=np.float64, ndmin=2)
    if Z.ndim != 2 or Z.shape[1] != NZ:
        raise ValueError(f"z0 must have shape (m, {NZ})")
    m = Z.shape[0]
    t0_arr = np.array(np.broadcast_to(np.asarray(t0, dtype=np.float64), (m,)))
    t1_arr = np.array(np.broadcast_to(np.asarray(t1, dtype=np.float64), (m,)))
    p_arr = _params(params)
    stop = _stop_mask(terminate)
    arcs0 = np.zeros((m, NM1), dtype=np.intc)
    if arc is None:
        for r in range(m):
            arcs0[r, :NM] = initial_arc(t0_arr[r], Z[r], p_arr[:NP] if NP else None)
    else:
        a = np.asarray(arc).reshape(-1, NM) if NM else np.zeros((1, 0))
        arcs0[:, :NM] = np.broadcast_to(a, (m, NM))
        if not np.all((arcs0 == 0) | (arcs0 == 1)):
            raise ValueError("arc flags must be 0 or 1")

    y = np.zeros((m, ny))
    y[:, :NZ] = Z
    if stm:
        y[:, NZ:NZ + NZ * NZ] = np.eye(NZ).reshape(-1)
    y_out = np.zeros((m, ny))
    arc_end = np.zeros((m, NM1), dtype=np.intc)
    msw = max(max_switches, 1)
    sw_t = np.full((m, msw), np.nan)
    sw_k = np.full((m, msw), -1, dtype=np.intc)
    n_sw = np.zeros(m, dtype=np.intp)
    nfev = np.zeros(m, dtype=np.intp)
    status = np.zeros(m, dtype=np.intc)
    t_final = np.zeros(m)

    cdef const double[::1] pv = p_arr
    cdef const double[::1] t0v = t0_arr
    cdef const double[::1] t1v = t1_arr
    cdef double[:, ::1] yv = y
    cdef double[:, ::1] yov = y_out
    cdef const int[:, ::1] a0v = arcs0
    cdef int[:, ::1] aev = arc_end
    cdef double[:, ::1] swtv = sw_t
    cdef int[:, ::1] swkv = sw_k
    cdef Py_ssize_t[::1] nswv = n_sw
    cdef Py_ssize_t[::1] nfv = nfev
    cdef int[::1] stv = status
    cdef double[::1] tfv = t_final
    cdef int do_stm = 1 if stm else 0
    cdef int with_p = 1 if param_sensitivity else 0
    cdef int with_cost = 1 if cost else 0
    cdef const int[::1] stopv = stop

    def run(Py_ssize_t start, Py_ssize_t stop):
        cdef int rc
        with nogil:
            rc = _propagate_rows(meth, do_stm, with_p, with_cost, ny, &pv[0], t0v, t1v, yv, yov,
                                 a0v, aev, swtv, swkv, max_switches, nswv, nfv, stv, tfv, &opt,
                                 &stopv[0], start, stop)
        if rc != FNI_OK:
            raise RuntimeError(f"integration failed with code {rc}")

    if m:
        n_threads = max(1, min(int(n_threads), m))
        if n_threads == 1:
            run(0, m)
        else:
            bounds = np.linspace(0, m, n_threads + 1).astype(int)
            with ThreadPoolExecutor(n_threads) as pool:
                for fut in [pool.submit(run, int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]:
                    fut.result()

    o = NZ + NZ * NZ
    st, sk, sn, ct, ck, cn = _split_events_rows(sw_t[:, :max_switches],
                                                sw_k[:, :max_switches].astype(np.intp), n_sw)
    return BatchPropagation(
        t=t_final,
        z=y_out[:, :NZ].copy(),
        stm=y_out[:, NZ:o].reshape(m, NZ, NZ).copy() if stm else None,
        dz_dp=y_out[:, o:o + NZ * NP].reshape(m, NZ, NP).copy() if param_sensitivity else None,
        cost=y_out[:, ny - 1].copy() if cost else None,
        switch_times=st,
        switch_index=sk,
        n_switches=sn.astype(np.intp),
        constraint_times=ct,
        constraint_index=ck,
        n_crossings=cn.astype(np.intp),
        arc0=arcs0[:, :NM].copy(),
        arc=arc_end[:, :NM].copy(),
        nfev=nfev,
        status=status,
    )


