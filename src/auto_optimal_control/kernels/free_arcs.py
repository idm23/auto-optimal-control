"""The kernels of the free arcs, the boundary conditions and the Hamiltonian."""

from collections.abc import Mapping, Sequence

import sympy as sp

from auto_optimal_control.kernels.context import KernelText
from auto_optimal_control.kernels.functions import CFunction, Writer
from auto_optimal_control.kernels.printing import smooth
from auto_optimal_control.problem import Box
from auto_optimal_control.symbolic.expressions import as_expr


def free_flow(gen: "KernelText") -> None:
    """The dynamics on a fixed arc, and their derivatives in the state, the parameters and time.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    z_c, nz, p_c, np, t_sym, f_arc = gen.z_c, gen.nz, gen.p_c, gen.np, gen.t_sym, gen.f_arc
    f_arc_c, per_arc, arc_graph = gen.f_arc_c, gen.per_arc, gen.arc_graph
    f = CFunction(f"int {gen.p}rhs({gen.tzp}, double* dz)", ["t", "z", "p"])
    for i, e in enumerate(gen.rhs):
        f.out(f"dz[{i}]", e)
    gen.functions.append(f)

    def write_rhs(f: CFunction, off: Mapping[sp.Symbol, sp.Expr]) -> None:
        if arc_graph is not None:
            f.graph = arc_graph
            for i, k in enumerate(arc_graph.outputs(off)):
                f.out_step(f"dz[{i}]", k)
            return
        assert f_arc is not None, "an arc without a graph has its rates written out"
        for i, e in enumerate(f_arc):
            f.out(f"dz[{i}]", as_expr(e.xreplace(off)))

    def write_derivative(array: str, wrt: str, symbols: Sequence[sp.Symbol], width: int) -> "Writer":
        def write(f: CFunction, off: Mapping[sp.Symbol, sp.Expr]) -> None:
            f.zero_fill(array, nz * width)
            if arc_graph is not None:
                f.graph = arc_graph
                for i, row in enumerate(arc_graph.jacobian(off, wrt)):
                    for j, k in enumerate(row):
                        f.out_step(f"{array}[{i * width + j}]", k)
                return
            assert f_arc_c is not None, "an arc without a graph has its rates written out"
            for i, e in enumerate(f_arc_c):
                for j, s in enumerate(symbols):
                    f.out(f"{array}[{i * width + j}]", sp.diff(e.xreplace(off), s))
        return write

    write_jac = write_derivative("A", "z", z_c, nz)
    write_dfdp = write_derivative("B", "p", p_c, np)
    write_dfdt = write_derivative("Ft", "t", [t_sym], 1)

    per_arc("rhs_arc", "dz", write_rhs)
    per_arc("jac_arc", "A", write_jac)
    per_arc("dfdp_arc", "B", write_dfdp)
    per_arc("dfdt_arc", "Ft", write_dfdt)


def switching(gen: "KernelText") -> None:
    """The switching functions and their gradients.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    p, tzp, s_mat, functions, mapping, nsw = gen.p, gen.tzp, gen.s_mat, gen.functions, gen.mapping, gen.nsw
    nz, np, t_sym, z_c, p_c = gen.nz, gen.np, gen.t_sym, gen.z_c, gen.p_c

    f = CFunction(f"int {p}switching({tzp}, double* S)", ["t", "z", "p", "S"])
    for k, e in enumerate(s_mat):
        f.out(f"S[{k}]", e)
    functions.append(f)

    s_c = [as_expr(e.xreplace(mapping)) for e in s_mat]
    f = CFunction(f"int {p}switching_grad({tzp}, double* St, double* Sz, double* Sp)",
                  ["t", "z", "p", "St", "Sz", "Sp"])
    f.zero_fill("St", nsw)
    f.zero_fill("Sz", nsw * nz)
    f.zero_fill("Sp", nsw * np)
    for k, e in enumerate(s_c):
        f.out(f"St[{k}]", sp.diff(e, t_sym))
        for j, zj in enumerate(z_c):
            f.out(f"Sz[{k * nz + j}]", sp.diff(e, zj))
        for j, pj in enumerate(p_c):
            f.out(f"Sp[{k * np + j}]", sp.diff(e, pj))
    functions.append(f)


def constraints(gen: "KernelText") -> None:
    """The path constraints, their rates along an arc, the kinks and the mode functions.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    p, tzp, g, functions, flag_lines, k_arc = gen.p, gen.tzp, gen.g, gen.functions, gen.flag_lines, gen.k_arc
    pmp, xdot_arc, s_mat = gen.pmp, gen.xdot_arc, gen.s_mat
    f = CFunction(f"int {p}constraint({tzp}, double* g)", ["t", "z", "p", "g"])
    for c, e in enumerate(g):
        f.out(f"g[{c}]", e)
    functions.append(f)

    f = CFunction(f"int {p}kinks_arc({tzp}, const int* arc, double* K)",
                  ["t", "z", "p", "arc", "K"])
    f.pre = flag_lines
    for i, e in enumerate(k_arc):
        f.out(f"K[{i}]", e)
    functions.append(f)

    gdot = [smooth(sp.diff(c.expr, pmp.time)
                    + sum(sp.diff(c.expr, x) * xd for x, xd in zip(pmp.states, xdot_arc, strict=True)))
            for c in pmp.path_constraints]
    f = CFunction(f"int {p}constraint_rate_arc({tzp}, const int* arc, double* gd)",
                  ["t", "z", "p", "arc", "gd"])
    f.pre = flag_lines
    for c, e in enumerate(gdot):
        f.out(f"gd[{c}]", e)
    functions.append(f)

    f = CFunction(f"int {p}modes({tzp}, double* M)", ["t", "z", "p", "M"])
    for k, e in enumerate(s_mat + [-e for e in g]):
        f.out(f"M[{k}]", e)
    functions.append(f)


def free_control(gen: "KernelText") -> None:
    """The free law, its gradient, and the limits' second derivatives along the free flow.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    p, tzp, pmp, functions, nu, nz = gen.p, gen.tzp, gen.pmp, gen.functions, gen.nu, gen.nz
    mapping, z_c, rhs, g, arc_kernels, t_sym = gen.mapping, gen.z_c, gen.rhs, gen.g, gen.arc_kernels, gen.t_sym

    f = CFunction(f"int {p}control({tzp}, double* u)", ["t", "z", "p", "u"])
    for k, u in enumerate(pmp.controls):
        f.out(f"u[{k}]", smooth(pmp.control_law[u]))
    functions.append(f)

    # du*/dz (NU x NZ): the free law's gradient (the anchors' Newton in the costates).
    f = CFunction(f"int {p}control_grad({tzp}, double* Uz)", ["t", "z", "p", "Uz"])
    f.zero_fill("Uz", max(nu, 1) * nz)
    for k, u in enumerate(pmp.controls):
        e = smooth(pmp.control_law[u]).xreplace(mapping)
        for j, zj in enumerate(z_c):
            f.out(f"Uz[{k * nz + j}]", sp.diff(e, zj))
    functions.append(f)

    # d2g/dt2 along the free flow and its z-gradient, per limit (the anchors' peak): the
    # free flow applied twice, symbolically. Generated where the flow is small; a large
    # problem (whose law has the inverse of a mass matrix in it) gets the error code 3.
    f_free = [e.xreplace(mapping) for e in rhs]
    small_flow = all(sp.count_ops(e) <= 400 for e in f_free)

    def along(e: sp.Expr) -> sp.Expr:
        return sp.diff(e, t_sym) + sum(sp.diff(e, zj) * Fj for zj, Fj in zip(z_c, f_free, strict=True))

    accel_cases = []
    for c_i, g_e in enumerate(g):
        name = f"{p}g{c_i}_accel"
        f = CFunction(f"int {name}({tzp}, double* a, double* az)", ["t", "z", "p", "a", "az"])
        f.zero_fill("az", nz)
        if small_flow:
            gdd = along(along(as_expr(g_e.xreplace(mapping))))
            f.out("a[0]", gdd)
            for j, zj in enumerate(z_c):
                f.out(f"az[{j}]", sp.diff(gdd, zj))
            functions.append(f)
            accel_cases.append(f"    case {c_i}: return {name}(t, z, p, a, az);\n")
    sig = f"int {p}constraint_accel(int c, {tzp}, double* a, double* az)"
    arc_kernels.append((sig, f"{sig} {{\n    (void)t; (void)z; (void)p; (void)a; (void)az;\n"
                             f"    switch (c) {{\n{''.join(accel_cases)}    default: return 3;\n    }}\n}}\n"))


def bounds_and_costs(gen: "KernelText") -> None:
    """The controls' bounds, the Hamiltonian and the running cost.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    pmp, p, tzp, functions, per_arc, l_arc = gen.pmp, gen.p, gen.tzp, gen.functions, gen.per_arc, gen.l_arc
    bounds = {cs.control: (cs.lower, cs.upper) for cs in pmp.problem.control_sets
              if isinstance(cs, Box)}
    f = CFunction(f"int {p}control_bounds({tzp}, double* lo, double* hi)",
                  ["t", "z", "p", "lo", "hi"])
    for k, u in enumerate(pmp.controls):
        lo, hi = bounds.get(u, (-sp.oo, sp.oo))
        f.out(f"lo[{k}]", sp.sympify(lo))
        f.out(f"hi[{k}]", sp.sympify(hi))
    functions.append(f)

    f = CFunction(f"int {p}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
    f.out("H[0]", smooth(pmp.hamiltonian))
    functions.append(f)

    f = CFunction(f"int {p}cost_rate({tzp}, double* L)", ["t", "z", "p"])
    f.out("L[0]", smooth(pmp.running_cost))
    functions.append(f)

    per_arc("cost_rate_arc", "L", lambda f, off: f.out("L[0]", l_arc.xreplace(off)))


def boundary_residual(gen: "KernelText") -> None:
    """The boundary conditions' residual and its Jacobian.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    bc, p, functions, bc_map, nr, nz, nnu = gen.bc, gen.p, gen.functions, gen.bc_map, gen.nr, gen.nz, gen.nnu
    np, free_tf, p_c = gen.np, gen.free_tf, gen.p_c
    bc_sig = "const double* z0, const double* zf, const double* nu, double tf, const double* p"
    bc_args = ["z0", "zf", "nu", "tf", "p"]
    res = [smooth(r) for r in bc.residuals]
    f = CFunction(f"int {p}residual({bc_sig}, double* R)", bc_args)
    for i, r in enumerate(res):
        f.out(f"R[{i}]", r)
    functions.append(f)

    r_c = [r.xreplace(bc_map) for r in res]
    z0_c = [bc_map[s] for s in bc.x0 + bc.lam0]
    zf_c = [bc_map[s] for s in bc.xf + bc.lamf]
    nu_c = [bc_map[s] for s in bc.nu]
    f = CFunction(f"int {p}residual_jac({bc_sig}, double* Rz0, double* Rzf, double* Rnu, "
                  "double* Rtf, double* Rp)", [*bc_args, "Rz0", "Rzf", "Rnu", "Rtf", "Rp"])
    f.zero_fill("Rz0", nr * nz)
    f.zero_fill("Rzf", nr * nz)
    f.zero_fill("Rnu", nr * nnu)
    f.zero_fill("Rtf", nr)
    f.zero_fill("Rp", nr * np)
    for i, r in enumerate(r_c):
        for j, s in enumerate(z0_c):
            f.out(f"Rz0[{i * nz + j}]", sp.diff(r, s))
        for j, s in enumerate(zf_c):
            f.out(f"Rzf[{i * nz + j}]", sp.diff(r, s))
        for j, s in enumerate(nu_c):
            f.out(f"Rnu[{i * nnu + j}]", sp.diff(r, s))
        if free_tf:
            f.out(f"Rtf[{i}]", sp.diff(r, sp.Symbol("tf")))
        for j, s in enumerate(p_c):
            f.out(f"Rp[{i * np + j}]", sp.diff(r, s))
    functions.append(f)


def hamiltonian_gradients(gen: "KernelText") -> None:
    """The Hamiltonian's gradients in time, the state and the parameters.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    pmp, mapping, p, tzp, nz, t_sym, z_c = gen.pmp, gen.mapping, gen.p, gen.tzp, gen.nz, gen.t_sym, gen.z_c
    functions, np, p_c = gen.functions, gen.np, gen.p_c
    h_c = smooth(pmp.hamiltonian).xreplace(mapping)
    f = CFunction(f"int {p}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                  ["t", "z", "p", "Ht", "Hz"])
    f.zero_fill("Hz", nz)
    f.out("Ht[0]", sp.diff(h_c, t_sym))
    for j, zj in enumerate(z_c):
        f.out(f"Hz[{j}]", sp.diff(h_c, zj))
    functions.append(f)
    f = CFunction(f"int {p}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
    f.zero_fill("Hp", max(np, 1))
    for j, pj in enumerate(p_c):
        f.out(f"Hp[{j}]", sp.diff(h_c, pj))
    functions.append(f)
