"""The riding's own expressions: small symbolic functions, and the limits' parts on a tape."""

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy as sp
from hybrid_variational_compiler import cgen

from auto_optimal_control.kernels.functions import CFunction
from auto_optimal_control.problem import Box
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.symbolic.system import PontryaginSystem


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


@dataclass(frozen=True)
class TapeCosts:
    """How many steps of the tape each part takes: what Lemma SP2's choice compares."""

    #: Per root, its limits' row and its rate's gradient.
    limits: list[int]
    gradients: list[int]
    #: The whole: every root's rows, the reverse pass for ``Lx``, and every gradient.
    all_limits: int
    lagrangian_x: int
    all_gradients: int


def riding_hamiltonian(pmp: "PontryaginSystem") -> sp.Expr:
    """The Hamiltonian ``L + lambda . f`` of the problem, without its limits.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.

    Returns
    -------
    sympy.Expr
        The expression, in the states, the costates and the controls.
    """
    problem = pmp.problem
    return problem.running_cost + sp.Add(
        *[lam_k * e for lam_k, e in zip(pmp.costates, list(problem.dynamics), strict=True)])


def small_functions(
    pmp: "PontryaginSystem", p: str, mapping: Mapping[sp.Symbol, sp.Symbol],
) -> list[CFunction]:
    """The functions of the problem's own ``H`` and ``f``: ``P_r_quadratic``, ``riding_flow.flow``, ...

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    p : str
        The functions' prefix.
    mapping : mapping
        The problem's symbols as the functions' arguments.

    Returns
    -------
    list of CFunction
        To render with the other kernels.
    """
    problem = pmp.problem
    x, u = pmp.states, pmp.controls
    n, m = len(x), len(u)
    f = list(problem.dynamics)
    h = riding_hamiltonian(pmp)
    u_c = {s: sp.Symbol(f"u[{k}]") for k, s in enumerate(u)}
    mapped = {**mapping, **u_c}
    tzpu = "double t, const double* z, const double* p, const double* u"
    functions = []

    def small(name: str, args: str, outs: Sequence[tuple[str, sp.Expr]], zero: Sequence[tuple[str, int]] = ()) -> None:
        fn = CFunction(f"int {p}r_{name}({args})", ["t", "z", "p", *name_args(args)],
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
    qs = [*pmp.params, problem.time]
    nq = len(qs)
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
    return functions


def tape_parts(
    pmp: "PontryaginSystem", p: str, mapping: Mapping[sp.Symbol, sp.Symbol], rewriter: "Rewriter | None" = None,
) -> tuple[list[str], TapeCosts]:
    """The functions of the limits: their rows, their rates' gradients, and the Lagrangian's.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    p : str
        The functions' prefix.
    mapping : mapping
        The problem's symbols as the functions' arguments.
    rewriter : hybrid_variational_compiler.rewrite.Rewriter, optional
        Finds cheaper programs for the steps printed.

    Returns
    -------
    tuple
        The functions' texts, and what each part costs.
    """
    tape_function = functools.partial(_tape_function, rewriter=rewriter)
    system = pmp.riding
    assert system is not None, "riding kernels for a system with a riding"
    tape = system.tape
    x, u = pmp.states, pmp.controls
    n, m, nr = len(x), len(u), len(system.roots)
    f = list(pmp.problem.dynamics)
    at0 = dict.fromkeys(u, 0)
    qs = [*pmp.params, pmp.problem.time]
    nq = len(qs)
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
    return parts, TapeCosts(lim_steps, grad_steps, lim_all, lx_all, gx_all)
