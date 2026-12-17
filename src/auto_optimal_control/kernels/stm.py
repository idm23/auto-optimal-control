"""The variational equations of the free arcs: the sparse and the dense state transition matrix."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.kernels.context import KernelText


def stm_pattern(
    f: Sequence[AbstractSet[sp.Basic]], s_mat: Sequence[sp.Expr], flags: Sequence[sp.Symbol], z: Sequence[sp.Symbol],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """What ``Phi`` can hold on the fixed arcs of ``propagate``.

    ``depends[i, k]`` is true when ``F[i]`` involves ``z[k]``, and ``reach[i, j]`` when
    ``z[i]`` can respond to its start ``z[j]``: by the flow, or by the jump at switch
    ``k``, which adds ``dF @ grad S_k`` to ``Phi`` wherever ``F`` holds flag ``k``.

    Parameters
    ----------
    f : Sequence[AbstractSet[sp.Basic]]
        The symbols each ``F[i]`` involves, with the path constraints' penalties off (on, they would tie everything
        together).
    s_mat : Sequence[sp.Expr]
        The switching functions.
    flags : Sequence[sp.Symbol]
        The symbol of each mode's flag.
    z : Sequence[sp.Symbol]
        States, then costates.

    Returns
    -------
    tuple[NDArray[np.bool_], NDArray[np.bool_]]
        ``(depends, reach)``, both ``NZ x NZ``.
    """
    index: dict[sp.Basic, int] = {s: i for i, s in enumerate(z)}
    n = len(z)
    depends = np.zeros((n, n), dtype=bool)
    for i, used in enumerate(f):
        depends[i, [index[s] for s in used if s in index]] = True
    edges = depends | np.eye(n, dtype=bool)
    # ``flags`` holds the switches' flags, then the penalties': pair the switches with their surfaces.
    for flag, e in zip(flags[:len(s_mat)], s_mat, strict=True):
        rows = [i for i, used in enumerate(f) if flag in used]
        edges[np.ix_(rows, [index[s] for s in e.free_symbols if s in index])] = True
    reach = edges
    while True:
        wider = (reach.astype(int) @ reach.astype(int)) > 0
        if (wider == reach).all():
            return depends, reach
        reach = wider


def sparse_stm_text(
    p: str, nz: int, depends: NDArray[np.bool_], reach: NDArray[np.bool_],
) -> tuple[int, int, tuple[str, str, str], str]:
    """``Phi`` as a list of the entries it can hold. FNI steps a flat vector, so it need not know.

    All of a step's work, its stages and its error, scales with the length of that vector, and
    on a free arc of a large problem most of ``Phi`` is zero for good. A jump goes through the
    dense code: jumps are rare.

    Parameters
    ----------
    p : str
        The kernels' prefix.
    nz : int
        Length of ``z``.
    depends : NDArray[np.bool_]
        Which state's rate involves which state (:func:`stm_pattern`).
    reach : NDArray[np.bool_]
        Which state can respond to which start.

    Returns
    -------
    tuple[int, int, tuple[str, str, str], str]
        The length of ``Phi``, whether it is sparse (0 or 1), the two functions' signatures and their text.
    """
    nphi = int(reach.sum())
    sig = (f"int {p}stm_sparse_rhs(double t, const double* y, const double* p, const int* arc, "
           "double* dy)",
           f"int {p}stm_sparse_jump(int k, double t, double* y, const double* p, const int* arc)",
           f"void {p}stm_indices(int* out)")
    if nphi > nz * nz // 2:                    # not worth an indirection per entry
        return nz * nz, 0, sig, f"""
{sig[0]} {{ return {p}stm_rhs(t, y, p, arc, 0, dy); }}
{sig[1]} {{ return {p}stm_jump(k, t, y, p, arc, 0); }}
{sig[2]} {{ for (int i = 0; i < {nz * nz}; ++i) out[i] = i; }}
"""
    position = {(int(i), int(j)): s for s, (i, j) in enumerate(zip(*np.nonzero(reach), strict=True))}
    index, ptr, a, b = [], [0], [], []
    for (i, j), _ in position.items():
        index.append(i * nz + j)
        for k in np.nonzero(depends[i])[0]:
            if (int(k), j) in position:
                a.append(i * nz + int(k))
                b.append(position[int(k), j])
        ptr.append(len(a))
    def table(name: str, values: Sequence[int]) -> str:
        return (f"static const int {p}stm_{name}[{max(len(values), 1)}] = "
                f"{{{', '.join(map(str, values or [0]))}}};")
    return nphi, 1, sig, f"""
{table("index", index)}
{table("ptr", ptr)}
{table("a", a)}
{table("b", b)}

{sig[0]} {{
    double A[{nz * nz}];
    const double* phi = y + {nz};
    double* dphi = dy + {nz};
    int rc = {p}rhs_arc(t, y, p, arc, dy);
    if (rc) return rc;
    rc = {p}jac_arc(t, y, p, arc, A);
    if (rc) return rc;
    for (int s = 0; s < {nphi}; ++s) {{
        double v = 0.0;
        for (int e = {p}stm_ptr[s]; e < {p}stm_ptr[s + 1]; ++e) v += A[{p}stm_a[e]] * phi[{p}stm_b[e]];
        dphi[s] = v;
    }}
    return 0;
}}

{sig[1]} {{
    double full[{nz + nz * nz}] = {{0.0}};
    for (int i = 0; i < {nz}; ++i) full[i] = y[i];
    for (int s = 0; s < {nphi}; ++s) full[{nz} + {p}stm_index[s]] = y[{nz} + s];
    int rc = {p}stm_jump(k, t, full, p, arc, 0);
    for (int s = 0; s < {nphi}; ++s) y[{nz} + s] = full[{nz} + {p}stm_index[s]];
    return rc;
}}

{sig[2]} {{ for (int s = 0; s < {nphi}; ++s) out[s] = {p}stm_index[s]; }}
"""


def stm_and_macros(gen: "KernelText") -> tuple[dict[str, int], tuple[str, str, str], str]:
    """The sizes the wrapper reads, and the sparse transition matrix on the free arcs.

    Parameters
    ----------
    gen : KernelText
        The system being printed.

    Returns
    -------
    tuple
        The sizes by name, the sparse functions' signatures, and their text.
    """
    pmp, arc_graph, z_c, flags, no_penalty = gen.pmp, gen.arc_graph, gen.z_c, gen.flags, gen.no_penalty
    f_arc_c, p, nz, s_c, penalty_flags, np = gen.f_arc_c, gen.p, gen.nz, gen.s_c, gen.penalty_flags, gen.np
    nsw, nc, nm, nk, nu, nnu, nr, qmax = gen.nsw, gen.nc, gen.nm, gen.nk, gen.nu, gen.nnu, gen.nr, gen.qmax
    mset, free_tf, numeric = gen.mset, gen.free_tf, gen.numeric
    nset = len(pmp.boundary_sets)
    if arc_graph is not None:
        c_symbol = {s.name: z_c[i] for i, s in enumerate(pmp.z)}
        c_symbol.update({flag.name: flag for flag in flags})
        used: list[AbstractSet[sp.Basic]] = [
            {c_symbol[name] for name in arc_graph.graph.input_names(k) if name in c_symbol}
            for k in arc_graph.outputs(no_penalty)]
    else:
        assert f_arc_c is not None, "an arc without a graph has its rates written out"
        used = [e.xreplace(no_penalty).free_symbols for e in f_arc_c]
    nphi, sparse_stm_, sparse_sigs, sparse_stm = sparse_stm_text(
        p, nz, *stm_pattern(used, s_c, flags, z_c))
    macros = {"NZ": nz, "NP": np, "NSW": nsw, "NC": nc, "NM": nm, "NK": nk, "NU": nu, "NNU": nnu, "NR": nr,
              "QMAX": qmax,
              "NSET": nset, "MSET": mset, "FREE_TF": int(free_tf), "NPHI": nphi, "SPARSE_STM": sparse_stm_,
              "PENALTY_FLAGS": int(penalty_flags), "NH": nu if numeric else 0}
    return macros, sparse_sigs, sparse_stm


def dense_stm(gen: "KernelText") -> tuple[list[str], str]:
    """The dense transition matrix's right-hand side and its jump at a switch.

    Parameters
    ----------
    gen : KernelText
        The system being printed.

    Returns
    -------
    tuple
        The functions' signatures, and their text.
    """
    np, nsw, nm, p, nz = gen.np, gen.nsw, gen.nm, gen.p, gen.nz
    np1, nsw1, nm1 = max(np, 1), max(nsw, 1), max(nm, 1)
    stm = f"""
int {p}stm_rhs(double t, const double* y, const double* p, const int* arc, int with_p, double* dy) {{
    double A[{nz * nz}];
    double B[{nz * np1}];
    const double* Phi = y + {nz};
    double* dPhi = dy + {nz};
    int rc = {p}rhs_arc(t, y, p, arc, dy);
    if (rc) return rc;
    rc = {p}jac_arc(t, y, p, arc, A);
    if (rc) return rc;
    for (int i = 0; i < {nz}; ++i) {{  /* A is mostly zeros on the free arcs of a large problem */
        double* row = dPhi + i * {nz};
        for (int j = 0; j < {nz}; ++j) row[j] = 0.0;
        for (int k = 0; k < {nz}; ++k) {{
            const double a = A[i * {nz} + k];
            if (a == 0.0) continue;
            const double* from = Phi + k * {nz};
            for (int j = 0; j < {nz}; ++j) row[j] += a * from[j];
        }}
    }}
    if (with_p && {np} > 0) {{
        const double* Psi = Phi + {nz * nz};
        double* dPsi = dPhi + {nz * nz};
        rc = {p}dfdp_arc(t, y, p, arc, B);
        if (rc) return rc;
        for (int i = 0; i < {nz}; ++i) {{
            for (int j = 0; j < {np}; ++j) {{
                double s = B[i * {np1} + j];
                for (int k = 0; k < {nz}; ++k) s += A[i * {nz} + k] * Psi[k * {np1} + j];
                dPsi[i * {np1} + j] = s;
            }}
        }}
    }}
    return 0;
}}

int {p}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p) {{
    int arc_after[{nm1}];
    double Fm[{nz}], Fp[{nz}], dF[{nz}];
    double St[{nsw1}], Sz[{nsw1 * nz}], Sp[{nsw1 * np1}];
    double* Phi = y + {nz};
    double Sdot;
    int rc;
    if (k >= {nsw} && k < {nm}) return 0;  /* path constraint: F is continuous */
    if (k < 0 || k >= {nsw}) return 1;
    for (int i = 0; i < {nm}; ++i) arc_after[i] = arc[i];
    arc_after[k] = !arc[k];
    rc = {p}rhs_arc(t, y, p, arc, Fm);
    if (rc) return rc;
    rc = {p}rhs_arc(t, y, p, arc_after, Fp);
    if (rc) return rc;
    rc = {p}switching_grad(t, y, p, St, Sz, Sp);
    if (rc) return rc;
    const double* g = Sz + k * {nz};
    Sdot = St[k];
    for (int i = 0; i < {nz}; ++i) {{
        Sdot += g[i] * Fm[i];
        dF[i] = Fp[i] - Fm[i];
    }}
    if (Sdot == 0.0) return 2;            /* tangential switch: no jump defined */
    for (int j = 0; j < {nz}; ++j) {{
        double c = 0.0;
        for (int i = 0; i < {nz}; ++i) c += g[i] * Phi[i * {nz} + j];
        c /= Sdot;
        for (int i = 0; i < {nz}; ++i) Phi[i * {nz} + j] += dF[i] * c;
    }}
    if (with_p && {np} > 0) {{
        double* Psi = Phi + {nz * nz};
        for (int j = 0; j < {np}; ++j) {{
            double c = Sp[k * {np1} + j];
            for (int i = 0; i < {nz}; ++i) c += g[i] * Psi[i * {np1} + j];
            c /= Sdot;
            for (int i = 0; i < {nz}; ++i) Psi[i * {np1} + j] += dF[i] * c;
        }}
    }}
    return 0;
}}
"""
    if nsw == 0:
        # No switches: keep the symbol so callers link, but nothing can jump.
        stm = stm.split(f"int {p}stm_jump")[0] + (
            f"int {p}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p) {{\n"
            "    (void)t; (void)y; (void)p; (void)arc; (void)with_p;\n"
            f"    return (k >= 0 && k < {nm}) ? 0 : 1;\n}}\n")
    signatures = [
        f"int {p}stm_rhs(double t, const double* y, const double* p, const int* arc, int with_p, double* dy)",
        f"int {p}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p)",
    ]
    return signatures, stm
