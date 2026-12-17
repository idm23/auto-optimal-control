"""The C of the riding law's derivatives: in the parameters, in time and in the state."""

from auto_optimal_control.kernels.riding_sets import RidingShape


def parameter_gradients(shape: RidingShape) -> str:
    """The law, the flow, the Hamiltonian and the multipliers differentiated in the parameters (Lemma RP).

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, n, m, nz, np = shape.p, shape.n, shape.m, shape.nz, shape.np
    np1, nq, nr, mset, dim = shape.np1, shape.nq, shape.nr, shape.mset, shape.dim
    return f"""\
/* dy/dq (Lemma RP), y = (u, ms, nu), q = (p, t): a {dim} x {nq} array Y, the parameters'
   columns and then the time's. The riding law's sensitivity, from the system its solve
   already factored, one more right-hand side per column: K dy/dq = -dr/dq, with dr/dq =
   ((H_u + L_u)_q; sign (rate)_q; the held bounds' own). The solve's u, ms and mr are
   returned too. */
static int {p}r_dydp(int c, double t, const double* z, const double* p, double* u, double* ms,
                     double* mr, double* Y) {{
    double K[{dim * dim}], c0[{m}], v[{dim}];
    int piv[{dim}], d;
    int rc = {p}r_solve(c, t, z, p, u, ms, mr, K, piv, c0, &d);
    if (rc) return rc;
    double Fp[{n * nq}], Hxp[{n * nq}], Hup[{m * nq}], lop[{m * nq}], hip[{m * nq}];
    double Hq[{nq}], LP[{(n + m) * nq}], Gp[{nr * nq}];
    const int s = {p}r_size[c];
    const int* held = {p}r_warm[c % {p}R_WARM_SLOTS];
    {p}r_pderivatives(t, z, p, u, Fp, Hxp, Hup, lop, hip, Hq);
    {p}r_lagrangian_p(t, z, p, u, mr, LP);
    {p}r_rate_p(t, z, p, u, mr, Gp);
    for (int i = 0; i < {dim * nq}; ++i) Y[i] = 0.0;
    for (int j = 0; j < {nq}; ++j) {{
        for (int i = 0; i < {m}; ++i) v[i] = -(Hup[i * {nq} + j] + LP[({n} + i) * {nq} + j]);
        for (int q = 0; q < s; ++q) {{
            const int l = {p}r_set[c][q];
            v[{m} + q] = -{p}r_sign[l] * Gp[{p}r_root[l] * {nq} + j];
        }}
        int row = {m} + s;
        for (int i = 0; i < {m}; ++i) {{
            if (!held[i]) continue;
            v[row++] = held[i] > 0 ? hip[i * {nq} + j] : lop[i * {nq} + j];
        }}
        {p}r_solve_set(c, K, d, piv, v);
        for (int i = 0; i < d; ++i) Y[i * {nq} + j] = v[i];
    }}
    return 0;
}}

/* Columns j0..j1 of dF_b/dq into out (stride `stride`): f_q + f_u u_q, and the costates'
   -((H_x + L_x)_q + (H_xu + L_xu) u_q + sum sign Gx ms_q). */
static int {p}r_flow_q(int c, double t, const double* z, const double* p, int j0, int j1,
                       int stride, double* out) {{
    double u[{m}], ms[{mset}], mr[{max(nr, 1)}], Y[{dim * nq}];
    int rc = {p}r_dydp(c, t, z, p, u, ms, mr, Y);
    if (rc) return rc;
    double Fx[{n * n}], Fu[{n * m}], Hxx[{n * n}], Hxu[{n * m}];
    double L2[{n * n + n * m}], Gx[{nr * n}];
    double Fp[{n * nq}], Hxp[{n * nq}], Hup[{m * nq}], lop[{m * nq}], hip[{m * nq}];
    double Hq[{nq}], LP[{(n + m) * nq}];
    const double* Lxu = L2 + {n * n};
    const int s = {p}r_size[c];
    {p}r_derivatives(t, z, p, u, Fx, Fu, Hxx, Hxu);
    {p}r_lagrangian_hess(t, z, p, u, mr, L2);
    {p}r_gx_of(c, t, z, p, u, mr, Gx);
    {p}r_pderivatives(t, z, p, u, Fp, Hxp, Hup, lop, hip, Hq);
    {p}r_lagrangian_p(t, z, p, u, mr, LP);
    for (int j = j0; j < j1; ++j) {{
        for (int i = 0; i < {n}; ++i) {{
            double a = Fp[i * {nq} + j];
            double b = -(Hxp[i * {nq} + j] + LP[i * {nq} + j]);
            for (int q = 0; q < {m}; ++q) {{
                a += Fu[i * {m} + q] * Y[q * {nq} + j];
                b -= (Hxu[i * {m} + q] + Lxu[i * {m} + q]) * Y[q * {nq} + j];
            }}
            for (int q = 0; q < s; ++q) {{
                const int l = {p}r_set[c][q];
                b -= {p}r_sign[l] * Gx[{p}r_root[l] * {n} + i] * Y[({m} + q) * {nq} + j];
            }}
            out[i * stride + (j - j0)] = a;
            out[({n} + i) * stride + (j - j0)] = b;
        }}
    }}
    (void)Fx; (void)Hxx;
    return 0;
}}

/* dF_b/dp (NZ x NP1). */
int {p}riding_dfdp(int c, double t, const double* z, const double* p, double* B) {{
    for (int i = 0; i < {nz * np1}; ++i) B[i] = 0.0;
    return {p}r_flow_q(c, t, z, p, 0, {np}, {np1}, B);
}}

/* dF_b/dt at fixed z (NZ): the time's column. */
int {p}riding_dfdt(int c, double t, const double* z, const double* p, double* Ft) {{
    return {p}r_flow_q(c, t, z, p, {np}, {np} + 1, 1, Ft);
}}

/* dH_b/dp: H_p at the riding control, and H_u u_p (H_u = R u + c is not zero on the arc). */
int {p}riding_hamiltonian_pgrad(int c, double t, const double* z, const double* p, double* Hp) {{
    double u[{m}], ms[{mset}], mr[{max(nr, 1)}], Y[{dim * nq}];
    int rc = {p}r_dydp(c, t, z, p, u, ms, mr, Y);
    if (rc) return rc;
    double Fp[{n * nq}], Hxp[{n * nq}], Hup[{m * nq}], lop[{m * nq}], hip[{m * nq}];
    double Hq[{nq}], R[{m * m}], c1[{m}], Huv[{m}];
    {p}r_pderivatives(t, z, p, u, Fp, Hxp, Hup, lop, hip, Hq);
    {p}r_quadratic(t, z, p, R, c1);
    for (int i = 0; i < {m}; ++i) {{
        Huv[i] = c1[i];
        for (int j = 0; j < {m}; ++j) Huv[i] += R[i * {m} + j] * u[j];
    }}
    for (int j = 0; j < {np1}; ++j) Hp[j] = 0.0;
    for (int j = 0; j < {np}; ++j) {{
        double g = Hq[j];
        for (int i = 0; i < {m}; ++i) g += Huv[i] * Y[i * {nq} + j];
        Hp[j] = g;
    }}
    return 0;
}}

/* dmu/dp of the set's multipliers (MSET x NP1): their rows of dy/dp. */
int {p}riding_multiplier_pgrad(int c, double t, const double* z, const double* p, double* Mp) {{
    double u[{m}], ms[{mset}], mr[{max(nr, 1)}], Y[{dim * nq}];
    int rc = {p}r_dydp(c, t, z, p, u, ms, mr, Y);
    if (rc) return rc;
    for (int i = 0; i < {mset * np1}; ++i) Mp[i] = 0.0;
    for (int i = 0; i < {p}r_size[c]; ++i)
        for (int j = 0; j < {np}; ++j) Mp[i * {np1} + j] = Y[({m} + i) * {nq} + j];
    return 0;
}}

"""


def state_gradients(shape: RidingShape) -> str:
    """The multipliers' and the Hamiltonian's gradients in the state.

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
static int {p}r_gradients(int c, double t, const double* z, const double* p, double* u,
                          double* ms, double* c0, double* D, double* Fu) {{
    double mr[{max(nr, 1)}], K[{dim * dim}], Fx[{n * n}], Hxx[{n * n}], Hxu[{n * m}];
    double L2[{n * n + n * m}], Gx[{nr * n}];
    int piv[{dim}], d;
    int rc = {p}r_solve(c, t, z, p, u, ms, mr, K, piv, c0, &d);
    if (rc) return rc;
    {p}r_derivatives(t, z, p, u, Fx, Fu, Hxx, Hxu);
    {p}r_lagrangian_hess(t, z, p, u, mr, L2);
    {p}r_gx_of(c, t, z, p, u, mr, Gx);
    unsigned char zero[{nz}];
    return {p}r_sensitivity(c, t, z, p, u, mr, K, piv, d, D, Fu, Hxu, L2 + {n * n}, Gx, zero);
}}

int {p}riding_multiplier_grad(int c, double t, const double* z, const double* p, double* Mt,
                              double* Mz) {{
    double u[{m}], ms[{mset}], c0[{m}], D[{dim * nz}], Fu[{n * m}];
    int rc = {p}r_gradients(c, t, z, p, u, ms, c0, D, Fu);
    if (rc) return rc;
    for (int i = 0; i < {mset}; ++i) Mt[i] = 0.0;
    for (int i = 0; i < {mset * nz}; ++i) Mz[i] = 0.0;
    for (int i = 0; i < {p}r_size[c]; ++i)
        for (int j = 0; j < {nz}; ++j) Mz[i * {nz} + j] = D[({m} + i) * {nz} + j];
    return 0;
}}

int {p}riding_hamiltonian_grad(int c, double t, const double* z, const double* p, double* Ht,
                               double* Hz) {{
    double u[{m}], ms[{mset}], c0[{m}], D[{dim * nz}], Fu[{n * m}];
    double dx[{n}], Hx[{n}], Huv[{m}], R[{m * m}], c1[{m}];
    int rc = {p}r_gradients(c, t, z, p, u, ms, c0, D, Fu);
    if (rc) return rc;
    {p}r_flow(t, z, p, u, dx, Hx);
    {p}r_quadratic(t, z, p, R, c1);
    for (int i = 0; i < {m}; ++i) {{
        Huv[i] = c1[i];
        for (int j = 0; j < {m}; ++j) Huv[i] += R[i * {m} + j] * u[j];
    }}
    Ht[0] = 0.0;
    for (int j = 0; j < {nz}; ++j) {{
        double g = j < {n} ? Hx[j] : dx[j - {n}];
        for (int i = 0; i < {m}; ++i) g += Huv[i] * D[i * {nz} + j];
        Hz[j] = g;
    }}
    return 0;
}}
"""
