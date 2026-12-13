"""One kernel for every set of limits ridden at once, solved at run time.

Generating an arc's kernels symbolically needs its controls and multipliers in
closed form, once per set of limits. A six-joint arm has 728 sets, each with
the inverse of a matrix of mass-matrix entries in it. But the equations are
linear in the controls and multipliers, so C can solve them where they are
needed. For limits of order ``q_i``, ``g_i^(q_i) = A_i(x) u + b_i(x)`` (a torque
limit with jerk control has order 1, a rate limit 2, a position limit 3), and a Hamiltonian
quadratic in ``u`` with ``d2H/du2 = R``::

    [ R  A^T ] [ u  ]     [ -dH/du at u = 0 ]
    [ A  0   ] [ mu ]  =  [ -b              ]

and the arc's Jacobian differentiates that system: with ``y = (u, mu)`` and
``r(z, y) = 0`` the equations above, ``dy/dz = -K^-1 dr/dz``.

Bounds on the controls make this a small quadratic program: strictly convex, so
its solution is unique and a function of ``z``. It is found by holding controls at
their bounds and solving the same system with those rows added, until the controls are
in bounds and the bounds' multipliers have the right signs. A held control does not
move with ``z``, so the rule for ``dy/dz`` is unchanged.

Everything about the limits comes from steps of a
:class:`hybrid_variational_compiler.Graph`, the tape of of their state parts, the
*roots* (``tau`` for both ``tau - tau_max`` and ``-tau - tau_max``): the rate along the dynamics in one forward pass,
its gradient in one reverse pass, and the second derivatives of
``sum_k mu_k h_k^(q_k)``, one scalar however many limits are active.
"""

import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import sympy as sp
from hybrid_variational_compiler import cgen

from auto_optimal_control.expressions import substitute
from auto_optimal_control.problem import Box

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.codegen import _Function
    from auto_optimal_control.pontryagin import PontryaginSystem

# Slots in the riding's warm-start cache (per thread): see ``r_warm`` in the C.
WARM_SLOTS = 64


def _names(
    pmp: "PontryaginSystem", mapping: Mapping[sp.Symbol, sp.Symbol], extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    names = {s.name: str(c) for s, c in mapping.items()}
    names.update(extra or {})
    return names


_HELPER_ARGS = [("double", "t"), ("const double*", "z"), ("const double*", "p"),
                ("const double*", "u"), ("const double*", "mu")]


def _tape_function(
    tape: "Graph",
    name: str,
    args: str,
    outputs: Sequence[tuple[str, int]],
    names: Mapping[str, str],
    zero: Sequence[tuple[str, int]] = (),
    rewriter: "Rewriter | None" = None,
) -> str:
    """A C function of ``outputs``, pairs of a left-hand side and a tape step."""
    helpers, body, operand = cgen.block(tape, [s for _, s in outputs], names, f"h_{name}",
                                        _HELPER_ARGS, rewriter=rewriter)
    lines = [f"static void {name}({args}) {{",
             "    (void)t; (void)z; (void)p; (void)u; (void)mu;"]
    lines += [f"    for (int i_ = 0; i_ < {size}; ++i_) {array}[i_] = 0.0;" for array, size in zero]
    lines += body
    lines += [f"    {lhs} = {operand(s)};" for lhs, s in outputs
              if not (zero and s == tape.zero)]
    lines.append("}")
    return "\n".join([*helpers, "\n".join(lines)])


def riding_kernels(
    pmp: "PontryaginSystem", p: str, make_function: "type[_Function]", mapping: Mapping[sp.Symbol, sp.Symbol],
    rewriter: "Rewriter | None" = None,
) -> "tuple[list[_Function], str, str]":
    """The C of ``P_riding_*`` and the small symbolic functions it calls.

    ``make_function`` is :class:`~auto_optimal_control.codegen._Function`.
    Returns ``(functions, text)``: ``functions`` to render with the others,
    ``text`` to place after them.
    """
    tape_function = functools.partial(_tape_function, rewriter=rewriter)
    system = pmp.riding
    assert system is not None, "riding kernels for a system with a riding"
    tape = system.tape
    x, lam, u = pmp.states, pmp.costates, pmp.controls
    n, m, nr, nc = len(x), len(u), len(system.roots), len(pmp.path_constraints)
    nz = 2 * n
    problem = pmp.problem
    f = list(problem.dynamics)
    h = problem.running_cost + sp.Add(*[lam_k * e for lam_k, e in zip(lam, f, strict=True)])

    # -- the small symbolic parts: only the problem's own H and f ---------------
    u_c = {s: sp.Symbol(f"u[{k}]") for k, s in enumerate(u)}
    mapped = {**mapping, **u_c}
    tzpu = "double t, const double* z, const double* p, const double* u"
    functions = []

    def small(name: str, args: str, outs: Sequence[tuple[str, sp.Expr]], zero: Sequence[tuple[str, int]] = ()) -> None:
        fn = make_function(f"int {p}r_{name}({args})", ["t", "z", "p", *name_args(args)],
                           mapping=mapped)
        for array, size in zero:
            fn.zero_fill(array, size)
        for lhs, e in outs:
            fn.out(lhs, e)
        functions.append(fn)

    def name_args(args: str) -> list[str]:
        return [a.split("*")[-1].split()[-1] for a in args.split(",")][3:]

    at0 = dict.fromkeys(u, 0)
    small("quadratic", "double t, const double* z, const double* p, double* R, double* c",
          [(f"R[{i * m + j}]", sp.diff(h, a, b)) for i, a in enumerate(u) for j, b in enumerate(u)]
          + [(f"c[{i}]", substitute(sp.diff(h, a), at0)) for i, a in enumerate(u)])
    small("flow", f"{tzpu}, double* dx, double* Hx",
          [(f"dx[{i}]", e) for i, e in enumerate(f)]
          + [(f"Hx[{i}]", sp.diff(h, s)) for i, s in enumerate(x)])
    small("value", f"{tzpu}, double* H, double* L",
          [("H[0]", h), ("L[0]", problem.running_cost)])
    small("derivatives", f"{tzpu}, double* Fx, double* Fu, double* Hxx, double* Hxu",
          [(f"Fx[{i * n + j}]", sp.diff(e, s)) for i, e in enumerate(f) for j, s in enumerate(x)]
          + [(f"Fu[{i * m + j}]", sp.diff(e, a)) for i, e in enumerate(f) for j, a in enumerate(u)]
          + [(f"Hxx[{i * n + j}]", sp.diff(h, a, b))
             for i, a in enumerate(x) for j, b in enumerate(x)]
          + [(f"Hxu[{i * m + j}]", sp.diff(h, a, b))
             for i, a in enumerate(x) for j, b in enumerate(u)],
          zero=[("Fx", n * n), ("Fu", n * m), ("Hxx", n * n), ("Hxu", n * m)])
    # The parameters' parts (riding_dfdp): f_p, (H_x)_p, (H_u)_p at u, and the bounds'; and
    # the time's, as one more column after them (riding_dfdt: a rate row's t-derivative).
    params = list(pmp.params)
    np = len(params)
    np1 = max(np, 1)
    qs = [*params, problem.time]
    nq = np + 1
    boxes = {cs.control: cs for cs in problem.control_sets if isinstance(cs, Box)}

    def bound_p(u_: sp.Symbol, side: str) -> list[sp.Expr]:
        cs = boxes.get(u_)
        e = None if cs is None else sp.sympify(getattr(cs, side))
        if e is None or e.has(sp.oo, -sp.oo, sp.zoo):
            return [sp.Integer(0)] * nq
        return [sp.diff(e, q) for q in qs]

    small("pderivatives",
          f"{tzpu}, double* Fp, double* Hxp, double* Hup, double* lop, double* hip, double* Hq",
          [(f"Fp[{i * nq + j}]", sp.diff(e, q)) for i, e in enumerate(f) for j, q in enumerate(qs)]
          + [(f"Hxp[{i * nq + j}]", sp.diff(h, s, q))
             for i, s in enumerate(x) for j, q in enumerate(qs)]
          + [(f"Hup[{i * nq + j}]", sp.diff(h, a, q))
             for i, a in enumerate(u) for j, q in enumerate(qs)]
          + [(f"lop[{i * nq + j}]", d) for i, a in enumerate(u)
             for j, d in enumerate(bound_p(a, "lower"))]
          + [(f"hip[{i * nq + j}]", d) for i, a in enumerate(u)
             for j, d in enumerate(bound_p(a, "upper"))]
          + [(f"Hq[{j}]", sp.diff(h, q)) for j, q in enumerate(qs)],
          zero=[("Fp", n * nq), ("Hxp", n * nq), ("Hup", m * nq), ("lop", m * nq),
                ("hip", m * nq), ("Hq", nq)])

    # -- the tape parts ----------------------------------------------------------
    names = _names(pmp, mapping, {s.name: f"u[{k}]" for k, s in enumerate(u)})
    names.update({f"mu_root_{k}": f"mu[{k}]" for k in range(nr)})
    xn = [s.name for s in x]
    un = [s.name for s in u]
    seeds = {s.name: tape.from_sympy(e) for s, e in zip(x, f, strict=True)}
    seeds0 = {s.name: tape.from_sympy(substitute(e, at0)) for s, e in zip(x, f, strict=True)}
    # A root of order q is ridden through g^(q): its first q - 1 derivatives are free
    # of the controls (taken at u = 0, which is the same), the q-th is affine in them.
    lowered = []
    for r, q in zip(system.roots, system.orders or (1,) * nr, strict=True):
        for _ in range(q - 1):
            r = tape.directional(r, seeds0)
        lowered.append(r)
    rates = [tape.directional(r, seeds) for r in lowered]
    b = [tape.directional(r, seeds0) for r in lowered]
    a_mat = []
    for a in u:
        slope = {s.name: tape.from_sympy(sp.diff(e, a)) for s, e in zip(x, f, strict=True)}
        a_mat.append([tape.directional(r, slope) for r in lowered])

    # sum_k mu_k h_k^(q_k): one scalar, so its gradient is one reverse pass.
    total = tape.zero
    for k, rate in enumerate(rates):
        total = tape.add(total, tape.mul(tape.input(f"mu_root_{k}"), rate))
    lx = tape.gradient(total, xn)
    lxx = {}
    for i in range(n):
        for j in range(i, n):
            lxx[i, j] = tape.diff(lx[i], xn[j])
    lxu = [[tape.diff(lx[i], a) for a in un] for i in range(n)]
    gx = [tape.gradient(rate, xn) for rate in rates]
    # Their parameters' parts (riding_dfdp): (L_x)_p, (L_u)_p and the rates' own.
    pn = [s.name for s in qs]
    lu = [tape.diff(total, a) for a in un]
    lxp = [[tape.diff(lx[i], q) for q in pn] for i in range(n)]
    lup = [[tape.diff(lu[i], q) for q in pn] for i in range(m)]
    gp = [[tape.diff(rate, q) for q in pn] for rate in rates]

    args = ("double t, const double* z, const double* p, const double* u, const double* mu, "
            "double* restrict o")
    parts = [
        tape_function(tape, f"{p}r_limits", args,
                       [(f"o[{k * m + j}]", a_mat[j][k]) for k in range(nr) for j in range(m)]
                       + [(f"o[{nr * m + k}]", b[k]) for k in range(nr)],
                       names, zero=[("o", nr * m + nr)]),
        tape_function(tape, f"{p}r_lagrangian_x", args,
                       [(f"o[{i}]", lx[i]) for i in range(n)], names, zero=[("o", n)]),
        tape_function(tape, f"{p}r_rate_grad", args,
                       [(f"o[{k * n + i}]", gx[k][i]) for k in range(nr) for i in range(n)],
                       names, zero=[("o", nr * n)]),
        tape_function(tape, f"{p}r_lagrangian_p", args,
                       [(f"o[{i * nq + j}]", lxp[i][j]) for i in range(n) for j in range(nq)]
                       + [(f"o[{(n + i) * nq + j}]", lup[i][j]) for i in range(m)
                          for j in range(nq)],
                       names, zero=[("o", (n + m) * nq)]),
        tape_function(tape, f"{p}r_rate_p", args,
                       [(f"o[{k * nq + j}]", gp[k][j]) for k in range(nr) for j in range(nq)],
                       names, zero=[("o", nr * nq)]),
        tape_function(tape, f"{p}r_lagrangian_hess", args,
                       [(f"o[{i * n + j}]", s) for (i, j), s in lxx.items()]
                       + [(f"o[{j * n + i}]", s) for (i, j), s in lxx.items() if i != j]
                       + [(f"o[{n * n + i * m + j}]", lxu[i][j]) for i in range(n)
                          for j in range(m)],
                       names, zero=[("o", n * n + n * m)]),
    ]
    # Lemma SP2: a set's riding needs only its own roots' rows and gradients (mu_k = 0
    # off the set). Each root gets its own functions; a set uses them where the tape says
    # its roots' parts are cheaper than the whole (the roots share the arm's recursion).
    lim_steps = [len(tape.reachable([a_mat[j][k] for j in range(m)] + [b[k]])) for k in range(nr)]
    grad_steps = [len(tape.reachable(gx[k])) for k in range(nr)]
    lim_all = len(tape.reachable([a_mat[j][k] for k in range(nr) for j in range(m)] + b))
    lx_all = len(tape.reachable(lx))
    gx_all = len(tape.reachable([g for row in gx for g in row]))
    for k in range(nr):
        parts.append(tape_function(tape, f"{p}r_limits_root{k}", args,
                                    [(f"o[{k * m + j}]", a_mat[j][k]) for j in range(m)]
                                    + [(f"o[{nr * m + k}]", b[k])], names))
        parts.append(tape_function(tape, f"{p}r_grad_root{k}", args,
                                    [(f"o[{k * n + i}]", gx[k][i]) for i in range(n)], names))

    # -- the sets ---------------------------------------------------------------
    sets = [(c,) for c in range(nc)] + [idx for idx, _ in pmp.boundary_sets]
    mset = max(len(s) for s in sets)
    bounded = bool(problem.control_sets)
    table = ",\n    ".join("{" + ", ".join(str(i) for i in (*s, *([-1] * (mset - len(s))))) + "}"
                           for s in sets)
    sizes = ", ".join(str(len(s)) for s in sets)
    roots = ", ".join(str(r) for r in system.root_of)
    signs = ", ".join(str(float(s)) for s in system.sign_of)
    dim = m + mset + (m if bounded else 0)
    # Lemma KD: with d2H/du2 diagonal, the riding system is solved by eliminating the
    # free controls (an s x s system for the multipliers) instead of a dense LU.
    diagonal = m > 0 and all(sp.simplify(sp.diff(h, a, b)) == 0
                             for i, a in enumerate(u) for b in u[i + 1:])

    def roots_of(s: Sequence[int]) -> list[int]:
        return sorted({system.root_of[c] for c in s})

    def local(s: Sequence[int], steps: Sequence[int], whole: int) -> int:
        return int(sum(steps[k] for k in roots_of(s)) < 0.8 * whole)

    local_lim = ", ".join(str(local(s, lim_steps, lim_all)) for s in sets)
    local_lx = ", ".join(str(local(s, grad_steps, lx_all)) for s in sets)
    local_gx = ", ".join(str(local(s, grad_steps, gx_all)) for s in sets)
    lim_fns = ", ".join(f"{p}r_limits_root{k}" for k in range(nr))
    grad_fns = ", ".join(f"{p}r_grad_root{k}" for k in range(nr))

    text = f"""
static const signed char {p}r_set[{len(sets)}][{mset}] = {{
    {table}
}};
static const signed char {p}r_size[{len(sets)}] = {{{sizes}}};
static const signed char {p}r_root[{nc}] = {{{roots}}};
static const double {p}r_sign[{nc}] = {{{signs}}};

/* Lemma SP2: per set, whether its rows, its Lx and its gradients come from its own roots'
   functions (1) or from the whole (0), by the tape's count of steps. */
static const signed char {p}r_local_lim[{len(sets)}] = {{{local_lim}}};
static const signed char {p}r_local_lx[{len(sets)}] = {{{local_lx}}};
static const signed char {p}r_local_gx[{len(sets)}] = {{{local_gx}}};
typedef void (*{p}r_part_fn)(double, const double*, const double*, const double*, const double*,
                            double* restrict);
static const {p}r_part_fn {p}r_lim_fn[{nr}] = {{{lim_fns}}};
static const {p}r_part_fn {p}r_grad_fn[{nr}] = {{{grad_fns}}};

/* The limits' rows (A, b) of set id: those of its roots, or every root's. */
static void {p}r_limits_of(int id, double t, const double* z, const double* p, double* limits) {{
    if (!{p}r_local_lim[id]) {{ {p}r_limits(t, z, p, 0, 0, limits); return; }}
    for (int i = 0; i < {p}r_size[id]; ++i)
        {p}r_lim_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, 0, 0, limits);
}}

/* The gradients of the rates of set id's roots (rows root * n of Gx; others unset). */
static void {p}r_gx_of(int id, double t, const double* z, const double* p, const double* u,
                       const double* mr, double* Gx) {{
    if (!{p}r_local_gx[id]) {{ {p}r_rate_grad(t, z, p, u, mr, Gx); return; }}
    for (int i = 0; i < {p}r_size[id]; ++i)
        {p}r_grad_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, u, mr, Gx);
}}

/* Lx = grad_x sum_k mu_k g_k^(q_k): from set id's roots' gradients (Gx, if computed),
   or by the whole tape's reverse pass. */
static void {p}r_lx_of(int id, double t, const double* z, const double* p, const double* u,
                       const double* mr, double* Lx, double* Gx, int have_gx) {{
    if (!{p}r_local_lx[id]) {{ {p}r_lagrangian_x(t, z, p, u, mr, Lx); return; }}
    if (!have_gx)
        for (int i = 0; i < {p}r_size[id]; ++i)
            {p}r_grad_fn[{p}r_root[{p}r_set[id][i]]](t, z, p, u, mr, Gx);
    for (int i = 0; i < {n}; ++i) Lx[i] = 0.0;
    for (int q = 0; q < {p}r_size[id]; ++q) {{
        const int k = {p}r_root[{p}r_set[id][q]];
        for (int i = 0; i < {n}; ++i) Lx[i] += mr[k] * Gx[k * {n} + i];
    }}
}}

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
    if (id < 0 || id >= {len(sets)}) return 3;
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
    if (c < 0 || c >= {len(sets)}) return 3;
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
    if (c < 0 || c >= {len(sets)} || k < 0 || k >= {m}) return 3;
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
    return functions, "\n\n".join(parts), text
