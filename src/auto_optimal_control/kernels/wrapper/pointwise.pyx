# -----------------------------------------------------------------------------
# Pointwise evaluation
# -----------------------------------------------------------------------------

def rhs(double t, z, params=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_rhs(t, &zv[0], &pv[0], &ov[0]), "rhs")
    return out


def rhs_arc(double t, z, params=None, arc=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(arc)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_rhs_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "rhs_arc")
    return out


def dfdt(double t, z, params=None, arc=None):
    """``dF/dt`` at fixed ``z`` on an arc, shape (NZ,): the flow's own time-dependence."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(arc)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_dfdt_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "dfdt")
    return out


def jacobian(double t, z, params=None, arc=None):
    """``dF/dz`` on an arc, shape (NZ, NZ)."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(arc)
    out = np.zeros(NZ * NZ)
    cdef double[::1] ov = out
    _check(P_jac_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "jacobian")
    return out.reshape(NZ, NZ)


def dfdp(double t, z, params=None, arc=None):
    """``dF/dp`` on an arc, shape (NZ, NP)."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(arc)
    out = np.zeros(max(NZ * NP, 1))
    cdef double[::1] ov = out
    _check(P_dfdp_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "dfdp")
    return out[:NZ * NP].reshape(NZ, NP)


def control_gradient(double t, z, params=None):
    """``du*/dz`` (NU, NZ): the free control law's gradient."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(max(NU, 1) * NZ)
    cdef double[::1] ov = out
    _check(P_control_grad(t, &zv[0], &pv[0], &ov[0]), "control_gradient")
    return out[:NU * NZ].reshape(NU, NZ)


def constraint_acceleration(c, double t, z, params=None):
    """``(d2g_c/dt2, its z-gradient (NZ,))`` along the free flow, from the generated
    kernel; ``RuntimeError`` (code 3) where it was not generated (a large problem)."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    a = np.zeros(1)
    az = np.zeros(NZ)
    cdef double[::1] av = a
    cdef double[::1] bv = az
    _check(P_constraint_accel(int(c), t, &zv[0], &pv[0], &av[0], &bv[0]), "constraint_acceleration")
    return float(a[0]), az


def control(double t, z, params=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(max(NU, 1))
    cdef double[::1] ov = out
    _check(P_control(t, &zv[0], &pv[0], &ov[0]), "control")
    return out[:NU]


def control_bounds(double t, z, params=None):
    """``(lower, upper)`` (NU each) of the controls; infinite where unbounded."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    lo, hi = np.zeros(max(NU, 1)), np.zeros(max(NU, 1))
    cdef double[::1] lv = lo
    cdef double[::1] hv = hi
    _check(P_control_bounds(t, &zv[0], &pv[0], &lv[0], &hv[0]), "control_bounds")
    return lo[:NU], hi[:NU]


def hamiltonian(double t, z, params=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double H
    _check(P_hamiltonian(t, &zv[0], &pv[0], &H), "hamiltonian")
    return H


def cost_rate(double t, z, params=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double L
    _check(P_cost_rate(t, &zv[0], &pv[0], &L), "cost_rate")
    return L


def switching(double t, z, params=None):
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NSW1)
    cdef double[::1] ov = out
    _check(P_switching(t, &zv[0], &pv[0], &ov[0]), "switching")
    return out[:NSW]


def switching_gradient(double t, z, params=None):
    """``(dS/dt (NSW,), dS/dz (NSW, NZ), dS/dp (NSW, NP))``."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    st, sz, sp_ = np.zeros(NSW1), np.zeros(NSW1 * NZ), np.zeros(NSW1 * NP1)
    cdef double[::1] a = st
    cdef double[::1] b = sz
    cdef double[::1] c = sp_
    _check(P_switching_grad(t, &zv[0], &pv[0], &a[0], &b[0], &c[0]), "switching_gradient")
    return st[:NSW], sz[:NSW * NZ].reshape(NSW, NZ), sp_[:NSW * NP].reshape(NSW, NP)


def constraint(double t, z, params=None):
    """Path-constraint values ``g`` (NC,); ``g <= 0`` is feasible."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NC1)
    cdef double[::1] ov = out
    _check(P_constraint(t, &zv[0], &pv[0], &ov[0]), "constraint")
    return out[:NC]


def constraint_rate(double t, z, params=None, arc=None):
    """``dg/dt`` along the flow on ``arc`` (NC,); default arc: the one ``z`` is on."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(initial_arc(t, zv[:NZ], np.asarray(pv)[:NP] if NP else None)
                            if arc is None else arc)
    out = np.zeros(NC1)
    cdef double[::1] ov = out
    _check(P_constraint_rate_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "constraint_rate")
    return out[:NC]


def kinks(double t, z, params=None, arc=None):
    """The saturation guards (NK,) on ``arc`` (default: the arc at ``(t, z)``)."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(initial_arc(t, zv[:NZ], np.asarray(pv)[:NP] if NP else None)
                            if arc is None else arc)
    out = np.zeros(NK1)
    cdef double[::1] ov = out
    _check(P_kinks_arc(t, &zv[0], &pv[0], &av[0], &ov[0]), "kinks")
    return out[:NK]


def modes(double t, z, params=None):
    """The mode functions (NM,): switching functions, then ``-g`` per path constraint."""
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NM1)
    cdef double[::1] ov = out
    _check(P_modes(t, &zv[0], &pv[0], &ov[0]), "modes")
    return out[:NM]


def initial_arc(double t, z, params=None):
    """The arc at ``(t, z)``: 1 where a mode function is negative.

    That is the upper bound for a bang-bang control where its switching
    function is negative, and the penalty on for a violated path constraint.
    """
    return (modes(t, z, params) < 0).astype(np.intc)


def residual(z0, zf, nu=None, double tf=np.nan, params=None):
    """Boundary residuals (NR,). ``tf`` is used only when the final time is free."""
    cdef double[::1] a = _buffer(z0, NZ, "z0")
    cdef double[::1] b = _buffer(zf, NZ, "zf")
    cdef double[::1] c = _buffer(nu if NNU else None, NNU, "nu")
    cdef double[::1] pv = _params(params)
    out = np.zeros(max(NR, 1))
    cdef double[::1] ov = out
    _check(P_residual(&a[0], &b[0], &c[0], tf, &pv[0], &ov[0]), "residual")
    return out[:NR]


def residual_jacobian(z0, zf, nu=None, double tf=np.nan, params=None):
    """Derivatives of the residuals: dict with ``z0``, ``zf`` (NR, NZ), ``nu`` (NR, NNU),
    ``tf`` (NR,) and ``p`` (NR, NP)."""
    cdef double[::1] a = _buffer(z0, NZ, "z0")
    cdef double[::1] b = _buffer(zf, NZ, "zf")
    cdef double[::1] c = _buffer(nu if NNU else None, NNU, "nu")
    cdef double[::1] pv = _params(params)
    r0, rf = np.zeros(NR * NZ), np.zeros(NR * NZ)
    rn, rt, rp = np.zeros(max(NR * NNU, 1)), np.zeros(max(NR, 1)), np.zeros(max(NR * NP, 1))
    cdef double[::1] v0 = r0
    cdef double[::1] vf = rf
    cdef double[::1] vn = rn
    cdef double[::1] vt = rt
    cdef double[::1] vp = rp
    _check(P_residual_jac(&a[0], &b[0], &c[0], tf, &pv[0], &v0[0], &vf[0], &vn[0], &vt[0], &vp[0]),
           "residual_jacobian")
    return ResidualJacobian(z0=r0.reshape(NR, NZ), zf=rf.reshape(NR, NZ), nu=rn[:NR * NNU].reshape(NR, NNU),
                            tf=rt[:NR], p=rp[:NR * NP].reshape(NR, NP))


def stm_jump(int k, double t, y, params=None, arc=None, param_sensitivity=False):
    """Apply the switch-k jump to ``y = [z, Phi(, Psi)]`` (arc = the arc before); returns a copy."""
    cdef Py_ssize_t ny = NZ + NZ * NZ + (NZ * NP if param_sensitivity else 0)
    out = _buffer(y, ny, "y")
    cdef double[::1] yv = out
    cdef double[::1] pv = _params(params)
    cdef int[::1] av = _arc(arc)
    _check(P_stm_jump(k, t, &yv[0], &pv[0], &av[0], 1 if param_sensitivity else 0), "stm_jump")
    return out


