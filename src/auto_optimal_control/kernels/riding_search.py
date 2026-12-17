"""The C that finds which controls are held at their bounds, and follows them as events."""

from auto_optimal_control.kernels.riding_sets import RidingShape

# Slots in the riding's warm-start cache (per thread): see ``r_warm`` in the C.
WARM_SLOTS = 64


def active_set_search(shape: RidingShape) -> str:
    """The riding law as a small quadratic program, searched from the last held set.

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, m, nr, nsets, dim = shape.p, shape.m, shape.nr, shape.nsets, shape.dim
    return f"""\
/* Whether the solution of a system is the one: controls within bounds, and multipliers
   of the bounds with the right signs. If not, which and to say what to change next. */
static int {p}r_check(int id, const double* v, const double* lo, const double* hi,
                      const int* held, int* which, int* to) {{
    const int s = {p}r_size[id];
    double worst = 0.0;
    *which = -1;
    int row = {m} + s;
    for (int i = 0; i < {m}; ++i) {{
        const double margin = 1e-13 * (1.0 + fabs(v[i]));
        if (!held[i]) {{
            double over = v[i] - hi[i], under = lo[i] - v[i];
            if (over > margin && over > worst) {{ worst = over; *which = i; *to = 1; }}
            if (under > margin && under > worst) {{ worst = under; *which = i; *to = -1; }}
        }}
    }}
    if (*which >= 0) return 0;
    for (int i = 0; i < {m}; ++i) {{
        if (!held[i]) continue;
        /* R u + c + A^T mu + nu = 0, with nu >= 0 at an upper bound and <= 0 at a lower. */
        const double wrong = held[i] > 0 ? -v[row] : v[row];
        if (wrong > 1e-12 * (1.0 + fabs(v[row])) && wrong > worst) {{ worst = wrong; *which = i; *to = 0; }}
        ++row;
    }}
    return *which < 0;
}}

/* The controls u and the multipliers: per limit of the set (ms) and summed per root (mr).
   With bounds this is a small strictly convex quadratic program, whose solution is
   unique: an active set from nothing held, and every combination if that cycles. */
/* The last held set found per set of limits, as a warm start: a small direct-mapped
   cache (per thread), so its size does not grow with the number of sets. A slot holds
   one set's (id + 1, held set); another set mapping to it only costs a cold start. */
#define {p}R_WARM_SLOTS {WARM_SLOTS}
static _Thread_local int {p}r_warm[{p}R_WARM_SLOTS][{max(m, 1)}];
static _Thread_local int {p}r_warm_id[{p}R_WARM_SLOTS];
/* A held set fixed by the integrator between held-set events (boundary_held_fix): the
   riding law is then one linear system, smooth in z, with no search. */
static _Thread_local int {p}r_fixed_on = 0;
static _Thread_local int {p}r_fixed[{max(m, 1)}];

static int {p}r_solve(int id, double t, const double* z, const double* p, double* u, double* ms,
                      double* mr, double* K, int* piv, double* c0, int* dout) {{
    if (id < 0 || id >= {nsets}) return 3;
    const int s = {p}r_size[id];
    double R[{m * m}], limits[{nr * m + nr}], v[{dim}], lo[{m}], hi[{m}];
    int held[{m}], rc = 0, solved = 0;
    {p}r_quadratic(t, z, p, R, c0);
    {p}r_limits_of(id, t, z, p, limits);
    {p}control_bounds(t, z, p, lo, hi);
    /* The program is strictly convex, so its solution is unique and does not depend on
       where the active-set search starts. Along an integration the held set rarely
       changes between calls, so the search starts from the last one found for this set
       of limits (per thread), and from nothing held if that does not converge. */
    if ({p}r_fixed_on) {{
        for (int i = 0; i < {m}; ++i) held[i] = {p}r_fixed[i];
        rc = {p}r_system(id, R, limits, c0, lo, hi, held, K, piv, v, dout);
        if (rc) return rc;
        solved = 1;
    }}
    for (int start = 0; start < 2 && !solved; ++start) {{
        if (start == 0 && {p}r_warm_id[id % {p}R_WARM_SLOTS] != id + 1) continue;
        for (int i = 0; i < {m}; ++i) held[i] = start == 0 ? {p}r_warm[id % {p}R_WARM_SLOTS][i] : 0;
        rc = 0;
        for (int iter = 0; iter < {4 * m + 8} && !solved; ++iter) {{
            int which, to;
            rc = {p}r_system(id, R, limits, c0, lo, hi, held, K, piv, v, dout);
            if (rc) break;
            if ({p}r_check(id, v, lo, hi, held, &which, &to)) solved = 1;
            else held[which] = to;
        }}
    }}
    if (!solved) {{
        int pow3 = 1;
        for (int i = 0; i < {m}; ++i) pow3 *= 3;
        for (int code = 0; code < pow3 && !solved; ++code) {{
            int c_ = code, which, to;
            for (int i = 0; i < {m}; ++i) {{ held[i] = c_ % 3 - 1; c_ /= 3; }}
            if ({p}r_system(id, R, limits, c0, lo, hi, held, K, piv, v, dout)) continue;
            if ({p}r_check(id, v, lo, hi, held, &which, &to)) solved = 1;
        }}
        if (!solved && s == 1) {{
            /* Rule R14: on the edge of the holdable set, up to rounding (Lemma I), the only
               control that holds the limit is the box's corner, and every control is held,
               so mu is not fixed by the equations (Lemma B fails). It is fixed by continuity
               from the holdable side, where the control with the largest |a_k| is the last
               still interior: its own equation gives mu. */
            const int c = {p}r_set[id][0];
            const int kr = {p}r_root[c];
            double base = limits[{nr * m} + kr], reach = 0.0, amax = 0.0;
            int best = 0;
            for (int i = 0; i < {m}; ++i) {{
                const double ai = limits[kr * {m} + i];
                base += ai * 0.5 * (lo[i] + hi[i]);
                reach += fabs(ai) * 0.5 * (hi[i] - lo[i]);
                if (fabs(ai) > amax) {{ amax = fabs(ai); best = i; }}
            }}
            if (amax > 0.0 && reach - fabs(base) > -1e-6 * (reach + 1e-300)) {{
                /* every control held at the corner but the one with the largest |a_k|,
                   which the limit then fixes: a consistent, nonsingular system */
                for (int i = 0; i < {m}; ++i) {{
                    const double ai = limits[kr * {m} + i];
                    held[i] = (i == best) ? 0 : ((ai * base > 0.0) ? -1 : (ai * base < 0.0 ? 1 : 0));
                }}
                if (!{p}r_system(id, R, limits, c0, lo, hi, held, K, piv, v, dout)) solved = 1;
            }}
        }}
        if (!solved) return 4;     /* these limits cannot be ridden within the bounds */
    }}
    for (int i = 0; i < {m}; ++i) {{ u[i] = v[i]; {p}r_warm[id % {p}R_WARM_SLOTS][i] = held[i]; }}
    {p}r_warm_id[id % {p}R_WARM_SLOTS] = id + 1;
    for (int k = 0; k < {nr}; ++k) mr[k] = 0.0;
    for (int i = 0; i < s; ++i) {{
        const int c = {p}r_set[id][i];
        ms[i] = v[{m} + i];
        mr[{p}r_root[c]] += {p}r_sign[c] * v[{m} + i];
    }}
    return 0;
}}

"""


def held_set_events(shape: RidingShape) -> str:
    """The held set as an integrator's events: its start, its guards and its flips.

    Parameters
    ----------
    shape : RidingShape
        The system's sizes.

    Returns
    -------
    str
        The C text.
    """
    p, m, nr, nsets, mset, dim = shape.p, shape.m, shape.nr, shape.nsets, shape.mset, shape.dim
    return f"""\
/* Held-set events. Between them the riding law is one linear system (the held set
   fixed); each guard is positive while its control's part of that system is the
   program's solution: for a free control its distance to the nearer bound, for a held
   one its bound's multiplier with the sign that holds it. A guard crosses zero where
   the held set changes, so an integrator can stop there instead of stepping across the
   kink (the flow is continuous through it: no jump in z or the STM). Each guard is
   offset by a little more than the active-set check's own tolerance, so the set the
   full solve accepts starts every guard positive. */
int {p}boundary_held_start(int c, double t, const double* z, const double* p, int* held) {{
    double u[{m}], ms[{mset}], mr[{max(nr, 1)}], K[{dim * dim}], c0[{m}];
    int piv[{dim}], d;
    const int saved = {p}r_fixed_on;
    {p}r_fixed_on = 0;
    int rc = {p}r_solve(c, t, z, p, u, ms, mr, K, piv, c0, &d);
    {p}r_fixed_on = saved;
    if (rc) return rc;
    for (int i = 0; i < {m}; ++i) held[i] = {p}r_warm[c % {p}R_WARM_SLOTS][i];
    return 0;
}}

int {p}boundary_held_fix(int c, const int* held) {{
    (void)c;
    if (held == 0) {{ {p}r_fixed_on = 0; return 0; }}
    for (int i = 0; i < {m}; ++i) {p}r_fixed[i] = held[i];
    {p}r_fixed_on = 1;
    return 0;
}}

int {p}boundary_held_guards(int c, double t, const double* z, const double* p, double* g) {{
    if (c < 0 || c >= {nsets}) return 3;
    const int s = {p}r_size[c];
    double R[{m * m}], limits[{nr * m + nr}], v[{dim}], lo[{m}], hi[{m}], K[{dim * dim}], c0[{m}];
    int piv[{dim}], d;
    {p}r_quadratic(t, z, p, R, c0);
    {p}r_limits_of(c, t, z, p, limits);
    {p}control_bounds(t, z, p, lo, hi);
    int rc = {p}r_system(c, R, limits, c0, lo, hi, {p}r_fixed, K, piv, v, &d);
    if (rc) return rc;
    int row = {m} + s;
    for (int i = 0; i < {m}; ++i) {{
        if (!{p}r_fixed[i]) {{
            const double up = hi[i] - v[i], down = v[i] - lo[i];
            g[i] = (up < down ? up : down) + 1e-11 * (1.0 + fabs(v[i]));
        }} else {{
            g[i] = ({p}r_fixed[i] > 0 ? v[row] : -v[row]) + 1e-11 * (1.0 + fabs(v[row]));
            ++row;
        }}
    }}
    return 0;
}}

/* The held set just past guard k's root: the search starts from the fixed set with
   control k flipped (freed, or held at the bound it reached), and must end on a set
   other than the fixed one. It becomes the fixed set. */
int {p}boundary_held_flip(int c, double t, const double* z, const double* p, int k, int* held) {{
    if (c < 0 || c >= {nsets} || k < 0 || k >= {m}) return 3;
    double lo[{m}], hi[{m}], u[{m}], ms[{mset}], mr[{max(nr, 1)}], K[{dim * dim}], c0[{m}];
    int piv[{dim}], d, old[{m}];
    for (int i = 0; i < {m}; ++i) old[i] = {p}r_fixed[i];
    {p}control_bounds(t, z, p, lo, hi);
    int start[{m}];
    for (int i = 0; i < {m}; ++i) start[i] = old[i];
    if (start[k]) start[k] = 0;
    else {{
        double R[{m * m}], limits[{nr * m + nr}], v[{dim}];
        {p}r_quadratic(t, z, p, R, c0);
        {p}r_limits_of(c, t, z, p, limits);
        int rc = {p}r_system(c, R, limits, c0, lo, hi, old, K, piv, v, &d);
        if (rc) return rc;
        start[k] = (hi[k] - v[k] < v[k] - lo[k]) ? 1 : -1;
    }}
    for (int i = 0; i < {m}; ++i) {p}r_warm[c % {p}R_WARM_SLOTS][i] = start[i];
    {p}r_warm_id[c % {p}R_WARM_SLOTS] = c + 1;
    {p}r_fixed_on = 0;
    int rc = {p}r_solve(c, t, z, p, u, ms, mr, K, piv, c0, &d);
    if (rc) return rc;
    int same = 1;
    for (int i = 0; i < {m}; ++i) {{
        held[i] = {p}r_warm[c % {p}R_WARM_SLOTS][i];
        if (held[i] != old[i]) same = 0;
    }}
    if (same) return 5;              /* no change: the caller integrates without events */
    for (int i = 0; i < {m}; ++i) {p}r_fixed[i] = held[i];
    {p}r_fixed_on = 1;
    return 0;
}}

"""
