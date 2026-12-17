# -----------------------------------------------------------------------------
# Singular arcs: a bang-bang control with S = 0 on an interval
# -----------------------------------------------------------------------------

def _singular(k):
    k = int(k)
    if not 0 <= k < NSW:
        raise ValueError(f"switching function index {k} out of range ({NSW})")
    if not SINGULAR_ARCS[k]:
        raise ValueError(f"switching function {k} has no singular-arc kernels "
                         "(see PontryaginSystem.singular_unsupported[k])")
    return k


cdef class SingularDynamics(OdeSystem):
    """``z' = F(t, z, u_s, p)`` on a singular arc of switching function ``k``.

    The control is the singular control, from ``S'' = 0``.
    """

    cdef _b_ctx ctx

    def __init__(self, k, params=None):
        self.n_states = NZ
        if NP:
            self._init_params(_params(params)[:NP], PARAM_NAMES)
        self.ctx.p = self._params_ptr()
        self.ctx.c = _singular(k)
        self.ctx.singular = 1
        self.ctx.with_p = 0
        self.ctx.calls = 0
        self.ctx.max_calls = 0
        self.c_fn = _b_rhs_fn
        self.c_ctx = &self.ctx


def singular_rhs(k, double t, z, params=None):
    """``F(u_s)`` (NZ,) on a singular arc of switching function ``k``."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ)
    cdef double[::1] ov = out
    _check(P_s_rhs(i, t, &zv[0], &pv[0], &ov[0]), "singular_rhs")
    return out


def singular_jacobian(k, double t, z, params=None):
    """``d F(u_s) / dz`` (NZ, NZ)."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(NZ * NZ)
    cdef double[::1] ov = out
    _check(P_s_jac(i, t, &zv[0], &pv[0], &ov[0]), "singular_jacobian")
    return out.reshape(NZ, NZ)


def singular_control(k, double t, z, params=None):
    """The controls (NU,) on a singular arc of switching function ``k``."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    out = np.zeros(max(NU, 1))
    cdef double[::1] ov = out
    _check(P_s_control(i, t, &zv[0], &pv[0], &ov[0]), "singular_control")
    return out[:NU]


def singular_hamiltonian(k, double t, z, params=None):
    """``H`` at the singular control."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double H = 0.0
    _check(P_s_hamiltonian(i, t, &zv[0], &pv[0], &H), "singular_hamiltonian")
    return H


def singular_legendre(k, double t, z, params=None):
    """The Legendre-Clebsch coefficient ``-dS''/du``: ``>= 0`` on a minimizing arc."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    cdef double LC = 0.0
    _check(P_s_legendre(i, t, &zv[0], &pv[0], &LC), "singular_legendre")
    return LC


def singular_junction(k, double t, z, params=None):
    """``(N, dN/dt, dN/dz)`` for ``N = (S, S')``: ``(2,), (2,), (2, NZ)``."""
    cdef int i = _singular(k)
    cdef double[::1] zv = _buffer(z, NZ, "z")
    cdef double[::1] pv = _params(params)
    n = np.zeros(2)
    nt = np.zeros(2)
    nz = np.zeros(2 * NZ)
    cdef double[::1] a = n
    cdef double[::1] b = nt
    cdef double[::1] cc = nz
    _check(P_s_junction(i, t, &zv[0], &pv[0], &a[0]), "singular_junction")
    _check(P_s_junction_grad(i, t, &zv[0], &pv[0], &b[0], &cc[0]), "singular_junction")
    return n, nt, nz.reshape(2, NZ)


def propagate_singular(k, double t0, z0, double t1, params=None, *, stm=False, cost=False,
                       method="DOP853", double rtol=1e-10, double atol=1e-12, first_step=None,
                       double max_step=np.inf, Py_ssize_t max_nfev=0):
    """Integrate along a singular arc of switching function ``k`` from ``t0`` to ``t1``.

    As :func:`propagate_boundary`: no events, and ``S`` and ``S'`` stay
    where they start (at zero, at a junction). Returns the same dict.
    """
    return _propagate_on(_singular(k), 1, t0, z0, t1, params, stm, cost, method, rtol, atol,
                         first_step, max_step, max_nfev)
