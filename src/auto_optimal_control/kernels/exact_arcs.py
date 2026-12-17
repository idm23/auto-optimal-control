"""The kernels of exact boundary arcs, their tangency conditions, and singular arcs."""

import sympy as sp

from auto_optimal_control.kernels.context import KernelText
from auto_optimal_control.kernels.functions import CFunction
from auto_optimal_control.kernels.printing import arc_smooth, smooth
from auto_optimal_control.kernels.riding import riding_kernels
from auto_optimal_control.symbolic.expressions import as_expr
from auto_optimal_control.symbolic.system import BoundaryArc, StateConstraint


def exact_arcs(gen: "KernelText") -> None:
    """The kernels of the exact boundary arcs.

    Per supported constraint ``c``, the dynamics riding ``g = 0`` and the tangency conditions
    ``N = (g, ..., g^(q-1))`` with their first and second derivatives (for the costate jump
    and its Jacobian): one set per constraint with an exact arc (id ``c``), then one per set of
    limits ridden at once (id ``NC + k``). Tangency is per constraint.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    pmp, nc = gen.pmp, gen.nc
    riding = [(c, sc.boundary, sc) for c, sc in enumerate(pmp.path_constraints)
              if sc.boundary is not None]
    riding += [(nc + k, arc, None) for k, (_, arc) in enumerate(pmp.boundary_sets)]
    gen.arc_ids = [c for c, _, _ in riding]
    if gen.numeric:
        small, gen.riding_tape, gen.riding_text = riding_kernels(pmp, gen.p, gen.mapping, gen.rewriter)
        gen.functions += small
    first_of_root: dict[int, tuple[int, list[sp.Expr]]] = {}
    for c, arc, sc in riding:
        if not gen.numeric:
            assert isinstance(arc, BoundaryArc), "without run-time riding every arc is derived"
            boundary_arc(gen, c, arc)
        if sc is not None:
            gen.exact.append(c)
            tangency(gen, c, sc, first_of_root)


def boundary_arc(gen: "KernelText", c: int, arc: BoundaryArc) -> None:
    """The kernels riding the limits of one arc: dynamics, Hamiltonian, control and multipliers.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    c : int
        The arc's id.
    arc : BoundaryArc
        The arc.
    """
    mapping, tzp, functions, nz, z_c, t_sym = gen.mapping, gen.tzp, gen.functions, gen.nz, gen.z_c, gen.t_sym
    pmp, np, p_c, mset = gen.pmp, gen.np, gen.p_c, gen.mset
    p = gen.p
    tag = f"{p}b{c}_"
    fb = [arc_smooth(e) for e in arc.dynamics]
    fb_c = [e.xreplace(mapping) for e in fb]
    f = CFunction(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
    for i, e in enumerate(fb):
        f.out(f"dz[{i}]", e)
    functions.append(f)
    f = CFunction(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
    f.zero_fill("A", nz * nz)
    for i, e in enumerate(fb_c):
        for j, zj in enumerate(z_c):
            f.out(f"A[{i * nz + j}]", sp.diff(e, zj))
    functions.append(f)
    hb_c = arc_smooth(arc.hamiltonian).xreplace(mapping)
    f = CFunction(f"int {tag}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
    f.out("H[0]", arc_smooth(arc.hamiltonian))
    functions.append(f)
    f = CFunction(f"int {tag}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                  ["t", "z", "p", "Ht", "Hz"])
    f.zero_fill("Hz", nz)
    f.out("Ht[0]", sp.diff(hb_c, t_sym))
    for j, zj in enumerate(z_c):
        f.out(f"Hz[{j}]", sp.diff(hb_c, zj))
    functions.append(f)
    f = CFunction(f"int {tag}cost_rate({tzp}, double* L)", ["t", "z", "p"])
    f.out("L[0]", arc_smooth(arc.running_cost))
    functions.append(f)
    f = CFunction(f"int {tag}control({tzp}, double* u)", ["t", "z", "p", "u"])
    for k, u in enumerate(pmp.controls):
        f.out(f"u[{k}]", arc_smooth(arc.control[u]))
    functions.append(f)
    # dF_b/dt at fixed z: the time's own part of the riding flow (a rate row's
    # t-derivative).
    f = CFunction(f"int {tag}dfdt({tzp}, double* Ft)", ["t", "z", "p", "Ft"])
    f.zero_fill("Ft", nz)
    for i, e in enumerate(fb_c):
        f.out(f"Ft[{i}]", sp.diff(e, t_sym))
    functions.append(f)
    # dF_b/dp: the parameter sensitivities on the arc (Psi' = A Psi + B).
    f = CFunction(f"int {tag}dfdp({tzp}, double* B)", ["t", "z", "p", "B"])
    f.zero_fill("B", nz * max(np, 1))
    for i, e in enumerate(fb_c):
        for j, pj in enumerate(p_c):
            f.out(f"B[{i * max(np, 1) + j}]", sp.diff(e, pj))
    functions.append(f)
    mults = arc.multipliers or (arc.multiplier,)
    f = CFunction(f"int {tag}multiplier({tzp}, double* mu)", ["t", "z", "p"])
    for i, m in enumerate(mults):
        f.out(f"mu[{i}]", arc_smooth(m))
    functions.append(f)
    f = CFunction(f"int {tag}multiplier_grad({tzp}, double* Mt, double* Mz)",
                  ["t", "z", "p", "Mt", "Mz"])
    f.zero_fill("Mt", mset)
    f.zero_fill("Mz", mset * nz)
    for i, m in enumerate(mults):
        m_c = arc_smooth(m).xreplace(mapping)
        f.out(f"Mt[{i}]", sp.diff(m_c, t_sym))
        for j, zj in enumerate(z_c):
            f.out(f"Mz[{i * nz + j}]", sp.diff(m_c, zj))
    functions.append(f)
    # The parameters' parts of H_b and the multipliers (the multi-arc dR/dp).
    f = CFunction(f"int {tag}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
    f.zero_fill("Hp", max(np, 1))
    for j, pj in enumerate(p_c):
        f.out(f"Hp[{j}]", sp.diff(hb_c, pj))
    functions.append(f)
    f = CFunction(f"int {tag}multiplier_pgrad({tzp}, double* Mp)", ["t", "z", "p", "Mp"])
    f.zero_fill("Mp", mset * max(np, 1))
    for i, m in enumerate(mults):
        m_c = arc_smooth(m).xreplace(mapping)
        for j, pj in enumerate(p_c):
            f.out(f"Mp[{i * max(np, 1) + j}]", sp.diff(m_c, pj))
    functions.append(f)


def tangency(
    gen: "KernelText", c: int, sc: "StateConstraint", first_of_root: dict[int, tuple[int, list[sp.Expr]]],
) -> None:
    """A limit's tangency conditions ``N = (g, ..., g^(q-1))`` with their first and second derivatives.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    c : int
        Index of the limit.
    sc : StateConstraint
        The limit.
    first_of_root : dict[int, tuple[int, list[sp.Expr]]]
        The limit already printed for each root, and its conditions.
    """
    mapping, tzp, qmax, functions, np = gen.mapping, gen.tzp, gen.qmax, gen.functions, gen.np
    n, p_c, t_sym, p, shared_derivatives = gen.n, gen.p_c, gen.t_sym, gen.p, gen.shared_derivatives
    pmp, x_c = gen.pmp, gen.z_c[:gen.n]
    tag = f"{p}b{c}_"
    n_c = [as_expr(smooth(e).xreplace(mapping)) for e in sc.tangency]
    f = CFunction(f"int {tag}tangency({tzp}, double* N)", ["t", "z", "p", "N"])
    f.zero_fill("N", qmax)
    for i, e in enumerate(n_c):
        f.out(f"N[{i}]", e)
    functions.append(f)
    # dN/dp (QMAX x NP) and d2N/dx dp (QMAX x n x NP): the multi-arc dR/dp's rows
    # and jumps.
    np1_ = max(np, 1)
    f = CFunction(f"int {tag}tangency_pgrad({tzp}, double* Np, double* Nxp)",
                  ["t", "z", "p", "Np", "Nxp"])
    f.zero_fill("Np", qmax * np1_)
    f.zero_fill("Nxp", qmax * n * np1_)
    for i, e in enumerate(n_c):
        for jp, pj in enumerate(p_c):
            f.out(f"Np[{i * np1_ + jp}]", sp.diff(e, pj))
            for j, xj in enumerate(x_c):
                f.out(f"Nxp[{(i * n + j) * np1_ + jp}]", sp.diff(e, xj, pj))
    functions.append(f)
    # The two limits on one tape step differ by a sign and terms free of the state: the
    # later one scales the derivatives of the first, the largest kernels of the system.
    if pmp.riding is not None:
        root = pmp.riding.root_of[c]
        first = first_of_root.setdefault(root, (c, n_c))
        scale = float(pmp.riding.sign_of[c] * pmp.riding.sign_of[first[0]])
        if first[0] != c and len(first[1]) == len(n_c) and not any(
                (e - scale * o).free_symbols & {t_sym, *x_c} for e, o in zip(n_c, first[1], strict=True)):
            base = f"{p}b{first[0]}_"
            for name, sizes in (("tangency_grad", (("Nt", qmax), ("Nx", qmax * n))),
                                ("tangency_hess", (("Nxx", qmax * n * n), ("Nxt", qmax * n)))):
                names = [a for a, _ in sizes]
                sig = (f"int {tag}{name}({tzp}, double* {names[0]}, double* {names[1]})")
                scaling = "".join(f"    for (int i = 0; i < {size}; ++i) {a}[i] *= {scale!r};\n"
                                  for a, size in sizes)
                shared_derivatives.append((sig, f"{sig} {{\n    int rc = {base}{name}"
                                                f"(t, z, p, {names[0]}, {names[1]});\n"
                                                f"{scaling}    return rc;\n}}\n"))
            return
    f = CFunction(f"int {tag}tangency_grad({tzp}, double* Nt, double* Nx)",
                  ["t", "z", "p", "Nt", "Nx"])
    f.zero_fill("Nt", qmax)
    f.zero_fill("Nx", qmax * n)
    for i, e in enumerate(n_c):
        f.out(f"Nt[{i}]", sp.diff(e, t_sym))
        for j, xj in enumerate(x_c):
            f.out(f"Nx[{i * n + j}]", sp.diff(e, xj))
    functions.append(f)
    f = CFunction(f"int {tag}tangency_hess({tzp}, double* Nxx, double* Nxt)",
                  ["t", "z", "p", "Nxx", "Nxt"])
    f.zero_fill("Nxx", qmax * n * n)
    f.zero_fill("Nxt", qmax * n)
    for i, e in enumerate(n_c):
        for j, xj in enumerate(x_c):
            d = sp.diff(e, xj)
            f.out(f"Nxt[{i * n + j}]", sp.diff(d, t_sym))
            for k2, xk in enumerate(x_c[j:], j):
                f.out(f"Nxx[{(i * n + j) * n + k2}]", sp.diff(d, xk))
                if k2 != j:
                    f.post.append(f"    Nxx[{(i * n + k2) * n + j}] = "
                                  f"Nxx[{(i * n + j) * n + k2}];")
    functions.append(f)


def singular_arcs(gen: "KernelText") -> None:
    """The kernels of the singular arcs.

    Per bang-bang control ``k`` with a derived :class:`~auto_optimal_control.pontryagin.SingularArc`,
    the dynamics at the singular control and the junction conditions ``(S, S')``.

    Parameters
    ----------
    gen : KernelText
        The kernels' text as it is built.
    """
    pmp, mapping, p, tzp, functions, nz = gen.pmp, gen.mapping, gen.p, gen.tzp, gen.functions, gen.nz
    z_c, t_sym = gen.z_c, gen.t_sym
    for k_sw, arc in enumerate(pmp.singular_arcs):
        if arc is None:
            continue
        gen.singular.append(k_sw)
        fs = [smooth(e) for e in arc.dynamics]
        fs_c = [as_expr(e.xreplace(mapping)) for e in fs]
        tag = f"{p}s{k_sw}_"
        f = CFunction(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
        for i, e in enumerate(fs):
            f.out(f"dz[{i}]", e)
        functions.append(f)
        f = CFunction(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
        f.zero_fill("A", nz * nz)
        for i, e in enumerate(fs_c):
            for j, zj in enumerate(z_c):
                f.out(f"A[{i * nz + j}]", sp.diff(e, zj))
        functions.append(f)
        f = CFunction(f"int {tag}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
        f.out("H[0]", smooth(arc.hamiltonian))
        functions.append(f)
        f = CFunction(f"int {tag}cost_rate({tzp}, double* L)", ["t", "z", "p"])
        f.out("L[0]", smooth(arc.running_cost))
        functions.append(f)
        f = CFunction(f"int {tag}control({tzp}, double* u)", ["t", "z", "p", "u"])
        for kk, u in enumerate(pmp.controls):
            f.out(f"u[{kk}]", smooth(arc.law[u]))
        functions.append(f)
        f = CFunction(f"int {tag}legendre({tzp}, double* LC)", ["t", "z", "p"])
        f.out("LC[0]", smooth(arc.legendre_clebsch))
        functions.append(f)
        j_c = [smooth(e).xreplace(mapping) for e in arc.junction]
        f = CFunction(f"int {tag}junction({tzp}, double* N)", ["t", "z", "p", "N"])
        for i, e in enumerate(j_c):
            f.out(f"N[{i}]", e)
        functions.append(f)
        f = CFunction(f"int {tag}junction_grad({tzp}, double* Nt, double* Nz)",
                      ["t", "z", "p", "Nt", "Nz"])
        f.zero_fill("Nt", 2)
        f.zero_fill("Nz", 2 * nz)
        for i, e in enumerate(j_c):
            f.out(f"Nt[{i}]", sp.diff(e, t_sym))
            for j, zj in enumerate(z_c):
                f.out(f"Nz[{i * nz + j}]", sp.diff(e, zj))
        functions.append(f)
