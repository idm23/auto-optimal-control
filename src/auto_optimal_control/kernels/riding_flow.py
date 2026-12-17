"""The C of the motion on a riding arc: its right-hand side, its Jacobian and its values."""

from auto_optimal_control.kernels.riding_sets import RidingShape


def flow(shape: RidingShape) -> str:
    """The right-hand side, the law's sensitivity to the state, and the flow's Jacobian.

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, n, m, nz, nr, mset, dim = shape.p, shape.n, shape.m, shape.nz, shape.nr, shape.mset, shape.dim
    return f"""\
#define {p}R_LOCALS \\
    double u[{m}], ms[{mset}], mr[{max(nr, 1)}], K[{dim * dim}], c0[{m}]; int piv[{dim}], d; \\
    int rc = {p}r_solve(c, t, z, p, u, ms, mr, K, piv, c0, &d); \\
    if (rc) return rc

int {p}riding_rhs(int c, double t, const double* z, const double* p, double* dz) {{
    {p}R_LOCALS;
    double Hx[{n}], Lx[{n}], G[{nr * n}];
    {p}r_flow(t, z, p, u, dz, Hx);
    {p}r_lx_of(c, t, z, p, u, mr, Lx, G, 0);
    for (int i = 0; i < {n}; ++i) dz[{n} + i] = -Hx[i] - Lx[i];
    return 0;
}}

/* dy/dz, y = (u, ms), as a {dim} x {nz} array, from the system already factored.
   Lemma SP: a column whose right-hand side is zero (a costate that does not enter the
   law, a row of Fu that is zero) has dy/dz_j = 0; it is not solved, and zero[j] says so. */
static int {p}r_sensitivity(int c, double t, const double* z, const double* p, const double* u,
                            const double* mr, const double* K, const int* piv, int d, double* D,
                            const double* Fu, const double* Hxu, const double* Lxu, double* Gx,
                            unsigned char* zero) {{
    const int s = {p}r_size[c];
    double v[{dim}];
    (void)t; (void)z; (void)p; (void)u; (void)mr;     /* Gx: the caller's (r_gx_of) */
    for (int j = 0; j < {nz}; ++j) {{
        int any = 0;
        for (int i = 0; i < {m}; ++i) {{
            v[i] = j < {n} ? -(Hxu[j * {m} + i] + Lxu[j * {m} + i]) : -Fu[(j - {n}) * {m} + i];
            any |= v[i] != 0.0;
        }}
        for (int i = 0; i < s; ++i) {{
            const int l = {p}r_set[c][i];
            v[{m} + i] = j < {n} ? -{p}r_sign[l] * Gx[{p}r_root[l] * {n} + j] : 0.0;
            any |= v[{m} + i] != 0.0;
        }}
        zero[j] = !any;
        if (!any) {{
            for (int i = 0; i < d; ++i) D[i * {nz} + j] = 0.0;
            continue;
        }}
        for (int i = {m} + s; i < d; ++i) v[i] = 0.0;   /* a held control does not move */
        {p}r_solve_set(c, K, d, piv, v);
        for (int i = 0; i < d; ++i) D[i * {nz} + j] = v[i];
    }}
    return 0;
}}

int {p}riding_jac(int c, double t, const double* z, const double* p, double* A) {{
    {p}R_LOCALS;
    double Fx[{n * n}], Fu[{n * m}], Hxx[{n * n}], Hxu[{n * m}];
    double L2[{n * n + n * m}], Gx[{nr * n}], D[{dim * nz}];
    const double* Lxx = L2;
    const double* Lxu = L2 + {n * n};
    const int s = {p}r_size[c];
    {p}r_derivatives(t, z, p, u, Fx, Fu, Hxx, Hxu);
    {p}r_lagrangian_hess(t, z, p, u, mr, L2);
    {p}r_gx_of(c, t, z, p, u, mr, Gx);
    unsigned char zero[{nz}];
    {p}r_sensitivity(c, t, z, p, u, mr, K, piv, d, D, Fu, Hxu, Lxu, Gx, zero);
    for (int j = 0; j < {nz}; ++j) {{
        for (int i = 0; i < {n}; ++i) {{
            double a = j < {n} ? Fx[i * {n} + j] : 0.0;
            double b = j < {n} ? -(Hxx[i * {n} + j] + Lxx[i * {n} + j]) : -Fx[(j - {n}) * {n} + i];
            if (zero[j]) {{                  /* Lemma SP: the law does not move with z_j */
                A[i * {nz} + j] = a;
                A[({n} + i) * {nz} + j] = b;
                continue;
            }}
            for (int q = 0; q < {m}; ++q) {{
                a += Fu[i * {m} + q] * D[q * {nz} + j];
                b -= (Hxu[i * {m} + q] + Lxu[i * {m} + q]) * D[q * {nz} + j];
            }}
            for (int q = 0; q < s; ++q) {{
                const int l = {p}r_set[c][q];
                b -= {p}r_sign[l] * Gx[{p}r_root[l] * {n} + i] * D[({m} + q) * {nz} + j];
            }}
            A[i * {nz} + j] = a;
            A[({n} + i) * {nz} + j] = b;
        }}
    }}
    return 0;
}}

/* The right-hand side and its Jacobian from one riding solve (the STM right-hand side
   needs both at the same point). Same results as riding_rhs and riding_jac. */
int {p}riding_rhs_jac(int c, double t, const double* z, const double* p, double* dz, double* A) {{
    {p}R_LOCALS;
    double Hx[{n}], Lx[{n}], Gx[{nr * n}];
    {p}r_flow(t, z, p, u, dz, Hx);
    {p}r_gx_of(c, t, z, p, u, mr, Gx);
    {p}r_lx_of(c, t, z, p, u, mr, Lx, Gx, 1);
    for (int i = 0; i < {n}; ++i) dz[{n} + i] = -Hx[i] - Lx[i];
    double Fx[{n * n}], Fu[{n * m}], Hxx[{n * n}], Hxu[{n * m}];
    double L2[{n * n + n * m}], D[{dim * nz}];
    const double* Lxx = L2;
    const double* Lxu = L2 + {n * n};
    const int s = {p}r_size[c];
    {p}r_derivatives(t, z, p, u, Fx, Fu, Hxx, Hxu);
    {p}r_lagrangian_hess(t, z, p, u, mr, L2);
    unsigned char zero[{nz}];
    {p}r_sensitivity(c, t, z, p, u, mr, K, piv, d, D, Fu, Hxu, Lxu, Gx, zero);
    for (int j = 0; j < {nz}; ++j) {{
        for (int i = 0; i < {n}; ++i) {{
            double a = j < {n} ? Fx[i * {n} + j] : 0.0;
            double b = j < {n} ? -(Hxx[i * {n} + j] + Lxx[i * {n} + j]) : -Fx[(j - {n}) * {n} + i];
            if (zero[j]) {{                  /* Lemma SP: the law does not move with z_j */
                A[i * {nz} + j] = a;
                A[({n} + i) * {nz} + j] = b;
                continue;
            }}
            for (int q = 0; q < {m}; ++q) {{
                a += Fu[i * {m} + q] * D[q * {nz} + j];
                b -= (Hxu[i * {m} + q] + Lxu[i * {m} + q]) * D[q * {nz} + j];
            }}
            for (int q = 0; q < s; ++q) {{
                const int l = {p}r_set[c][q];
                b -= {p}r_sign[l] * Gx[{p}r_root[l] * {n} + i] * D[({m} + q) * {nz} + j];
            }}
            A[i * {nz} + j] = a;
            A[({n} + i) * {nz} + j] = b;
        }}
    }}
    return 0;
}}

"""


def values(shape: RidingShape) -> str:
    """The Hamiltonian, the running cost, the controls and the multipliers.

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, m = shape.p, shape.m
    return f"""\
int {p}riding_hamiltonian(int c, double t, const double* z, const double* p, double* H) {{
    {p}R_LOCALS;
    double L;
    {p}r_value(t, z, p, u, H, &L);
    return 0;
}}

int {p}riding_cost_rate(int c, double t, const double* z, const double* p, double* L) {{
    {p}R_LOCALS;
    double H;
    {p}r_value(t, z, p, u, &H, L);
    return 0;
}}

int {p}riding_control(int c, double t, const double* z, const double* p, double* out) {{
    {p}R_LOCALS;
    for (int i = 0; i < {m}; ++i) out[i] = u[i];
    return 0;
}}

int {p}riding_multiplier(int c, double t, const double* z, const double* p, double* mu) {{
    {p}R_LOCALS;
    for (int i = 0; i < {p}r_size[c]; ++i) mu[i] = ms[i];
    return 0;
}}

"""
