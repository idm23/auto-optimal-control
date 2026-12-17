"""The C that solves one riding system: the limits of a set, with some controls at their bounds."""

from auto_optimal_control.kernels.riding_sets import RidingShape


def diagonal_solver(shape: RidingShape) -> str:
    """Lemma KD's elimination, where ``d2H/du2`` is diagonal.

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, m, nr, mset, dim, diagonal = shape.p, shape.m, shape.nr, shape.mset, shape.dim, shape.diagonal
    return f"""\
#if {int(diagonal)}
/* Lemma KD: d2H/du2 = R is diagonal, so the system is solved by eliminating the free
   controls: with F the free controls, the multipliers solve the s x s system
   S mu = A_F R_F^-1 f_F + A_H u_H - g, S = A_F R_F^-1 A_F^T, and then
   u_F = R_F^-1 (f_F - A_F^T mu) and nu_H = f_H - R_H u_H - A_H^T mu. The same unknowns,
   in the same order (u, mu, nu), as the dense system. The factors are kept in K:
   R's diagonal (m), the signed rows (s x m) and S's LU (s x s); in piv: which controls
   are held (m), then S's pivots (s). */
static void {p}r_kd_solve(const double* K, int d, const int* piv, double* v) {{
    int nh = 0;
    for (int i = 0; i < {m}; ++i) if (piv[i]) ++nh;
    const int s = d - {m} - nh;
    const double* r = K;
    const double* a = K + {m};
    const double* S = K + {m} + s * {m};
    const int* sp = piv + {m};
    double u[{m}], nu[{m}], w[{mset}];
    int h = {m} + s;
    for (int i = 0; i < {m}; ++i) u[i] = piv[i] ? v[h++] : 0.0;
    for (int q = 0; q < s; ++q) {{
        double x = -v[{m} + q];
        for (int i = 0; i < {m}; ++i)
            x += a[q * {m} + i] * (piv[i] ? u[i] : v[i] / r[i]);
        w[q] = x;
    }}
    for (int c = 0; c < s; ++c) {{
        double t_ = w[sp[c]];
        w[sp[c]] = w[c];
        w[c] = t_;
        for (int q = c + 1; q < s; ++q) w[q] -= S[q * s + c] * w[c];
    }}
    for (int c = s - 1; c >= 0; --c) {{
        for (int j = c + 1; j < s; ++j) w[c] -= S[c * s + j] * w[j];
        w[c] /= S[c * s + c];
    }}
    nh = 0;
    for (int i = 0; i < {m}; ++i) {{
        double at = 0.0;
        for (int q = 0; q < s; ++q) at += a[q * {m} + i] * w[q];
        if (piv[i]) nu[nh++] = v[i] - r[i] * u[i] - at;
        else u[i] = (v[i] - at) / r[i];
    }}
    for (int i = 0; i < {m}; ++i) v[i] = u[i];
    for (int q = 0; q < s; ++q) v[{m} + q] = w[q];
    for (int i = 0; i < nh; ++i) v[{m} + s + i] = nu[i];
}}

/* One system: the limits of the set, and the controls held at bounds (held[i] = -1, +1). */
static int {p}r_system_kd(int id, const double* R, const double* limits, const double* c0,
                       const double* lo, const double* hi, const int* held, double* K, int* piv,
                       double* v, int* dout) {{
    const int s = {p}r_size[id];
    int d = {m} + s;
    for (int i = 0; i < {m}; ++i) if (held[i]) ++d;
    if (d > {dim}) return 4;
    double* r = K;
    double* a = K + {m};
    double* S = K + {m} + s * {m};
    int* sp = piv + {m};
    for (int i = 0; i < {m}; ++i) {{
        r[i] = R[i * {m} + i];
        if (!(r[i] > 0.0)) return 4;
        piv[i] = held[i] != 0;
        v[i] = -c0[i];
    }}
    for (int i = 0; i < s; ++i) {{
        const int c = {p}r_set[id][i];
        const int k = {p}r_root[c];
        const double sign = {p}r_sign[c];
        for (int j = 0; j < {m}; ++j) {{
            a[i * {m} + j] = sign * limits[k * {m} + j];
        }}
        v[{m} + i] = -sign * limits[{nr * m} + k];
    }}
    int row = {m} + s;
    for (int i = 0; i < {m}; ++i) {{
        if (!held[i]) continue;
        v[row] = held[i] > 0 ? hi[i] : lo[i];
        ++row;
    }}
    double big = 0.0;
    for (int q = 0; q < s; ++q)
        for (int l = 0; l < s; ++l) {{
            double x = 0.0;
            for (int i = 0; i < {m}; ++i)
                if (!held[i]) x += a[q * {m} + i] * a[l * {m} + i] / r[i];
            S[q * s + l] = x;
            if (fabs(x) > big) big = fabs(x);
        }}
    for (int c = 0; c < s; ++c) {{
        int best = c;
        for (int q = c + 1; q < s; ++q) if (fabs(S[q * s + c]) > fabs(S[best * s + c])) best = q;
        if (!(fabs(S[best * s + c]) > 1e-13 * big))
            return 4;                                      /* limits not independent */
        sp[c] = best;
        if (best != c)
            for (int j = c; j < s; ++j) {{  /* as the dense LU: the solve swaps as it goes */
                double t_ = S[c * s + j];
                S[c * s + j] = S[best * s + j];
                S[best * s + j] = t_;
            }}
        for (int q = c + 1; q < s; ++q) {{
            double w_ = S[q * s + c] / S[c * s + c];
            S[q * s + c] = w_;
            if (w_ != 0.0) for (int j = c + 1; j < s; ++j) S[q * s + j] -= w_ * S[c * s + j];
        }}
    }}
    *dout = d;
    {p}r_kd_solve(K, d, piv, v);
    return 0;
}}
#endif
"""


def dense_solver(shape: RidingShape) -> str:
    """The dense LU, and the choice between the two (rule R86).

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, m, nr, dim, diagonal = shape.p, shape.m, shape.nr, shape.dim, shape.diagonal
    return f"""\
/* Dense LU with partial pivoting; K has d rows of stride {dim}. */
static int {p}r_lu(double* K, int d, int* piv) {{
    double largest = 0.0;
    for (int i = 0; i < d * {dim}; ++i) if (fabs(K[i]) > largest) largest = fabs(K[i]);
    for (int c = 0; c < d; ++c) {{
        int best = c;
        for (int r = c + 1; r < d; ++r)
            if (fabs(K[r * {dim} + c]) > fabs(K[best * {dim} + c])) best = r;
        if (!(fabs(K[best * {dim} + c]) > 1e-13 * largest)) return 4;  /* limits not independent */
        piv[c] = best;
        if (best != c)
            for (int j = c; j < d; ++j) {{  /* the multipliers stay: the solve swaps as it goes */
                double s = K[c * {dim} + j];
                K[c * {dim} + j] = K[best * {dim} + j];
                K[best * {dim} + j] = s;
            }}
        for (int r = c + 1; r < d; ++r) {{
            double w = K[r * {dim} + c] / K[c * {dim} + c];
            K[r * {dim} + c] = w;
            if (w != 0.0) for (int j = c + 1; j < d; ++j) K[r * {dim} + j] -= w * K[c * {dim} + j];
        }}
    }}
    return 0;
}}

static void {p}r_lu_solve(const double* K, int d, const int* piv, double* v) {{
    for (int c = 0; c < d; ++c) {{
        double s = v[piv[c]];
        v[piv[c]] = v[c];
        v[c] = s;
        for (int r = c + 1; r < d; ++r) v[r] -= K[r * {dim} + c] * v[c];
    }}
    for (int c = d - 1; c >= 0; --c) {{
        for (int j = c + 1; j < d; ++j) v[c] -= K[c * {dim} + j] * v[j];
        v[c] /= K[c * {dim} + c];
    }}
}}

/* One system: the limits of the set, and the controls held at bounds (held[i] = -1, +1). */
static int {p}r_system_dense(int id, const double* R, const double* limits, const double* c0,
                       const double* lo, const double* hi, const int* held, double* K, int* piv,
                       double* v, int* dout) {{
    const int s = {p}r_size[id];
    int d = {m} + s;
    for (int i = 0; i < {m}; ++i) if (held[i]) ++d;
    if (d > {dim}) return 4;
    for (int i = 0; i < d * {dim}; ++i) K[i] = 0.0;
    for (int i = 0; i < {m}; ++i) {{
        for (int j = 0; j < {m}; ++j) K[i * {dim} + j] = R[i * {m} + j];
        v[i] = -c0[i];
    }}
    for (int i = 0; i < s; ++i) {{
        const int c = {p}r_set[id][i];
        const int k = {p}r_root[c];
        const double sign = {p}r_sign[c];
        for (int j = 0; j < {m}; ++j) {{
            K[({m} + i) * {dim} + j] = sign * limits[k * {m} + j];
            K[j * {dim} + {m} + i] = sign * limits[k * {m} + j];
        }}
        v[{m} + i] = -sign * limits[{nr * m} + k];
    }}
    int row = {m} + s;
    for (int i = 0; i < {m}; ++i) {{
        if (!held[i]) continue;
        K[row * {dim} + i] = 1.0;
        K[i * {dim} + row] = 1.0;
        v[row] = held[i] > 0 ? hi[i] : lo[i];
        ++row;
    }}
    *dout = d;
    int rc = {p}r_lu(K, d, piv);
    if (rc) return rc;
    {p}r_lu_solve(K, d, piv, v);
    return 0;
}}

/* Rule R86 (Lemma KD) for a set of one limit, where S is a scalar; a larger set keeps
   the dense LU, since S = A_F R_F^-1 A_F^T squares the conditioning of the limits' rows,
   which nearly dependent torque limits make poor. */
static int {p}r_system(int id, const double* R, const double* limits, const double* c0,
                       const double* lo, const double* hi, const int* held, double* K, int* piv,
                       double* v, int* dout) {{
#if {int(diagonal)}
    if ({p}r_size[id] == 1)
        return {p}r_system_kd(id, R, limits, c0, lo, hi, held, K, piv, v, dout);
#endif
    return {p}r_system_dense(id, R, limits, c0, lo, hi, held, K, piv, v, dout);
}}

/* A further right-hand side of the system r_system factored for set id. */
static void {p}r_solve_set(int id, const double* K, int d, const int* piv, double* v) {{
#if {int(diagonal)}
    if ({p}r_size[id] == 1) {{ {p}r_kd_solve(K, d, piv, v); return; }}
#endif
    {p}r_lu_solve(K, d, piv, v);
}}

"""
