"""From an arc's id to its kernels: the generated switches."""

from collections.abc import Sequence

from auto_optimal_control.kernels.context import KernelText


def dispatchers(
    gen: "KernelText", group: str, letter: str, ids: Sequence[int], specs: Sequence[tuple[str, str, str]],
) -> tuple[list[str], list[str]]:
    """The switches from an arc's id to its own kernels, and its STM right-hand sides.

    Parameters
    ----------
    gen : KernelText
        The system being printed.
    group : str
        ``"boundary"`` or ``"singular"``.
    letter : str
        The letter of the group's own kernels (``P_b<c>_*``, ``P_s<k>_*``).
    ids : sequence of int
        The ids with kernels of their own.
    specs : sequence of tuple
        Per kernel, its name, its output parameters as declared and as passed.

    Returns
    -------
    tuple
        The functions' texts, and their signatures.
    """
    p, tzp, nz, np, numeric = gen.p, gen.tzp, gen.nz, gen.np, gen.numeric
    out, sigs = [], []
    for name, outs, out_args in specs:
        sig = f"int {p}{group}_{name}(int c, {tzp}, {outs})"
        sigs.append(sig)
        if numeric and group == "boundary" and not name.startswith("tangency"):
            out.append(f"{sig} {{\n    return {p}riding_{name}(c, t, z, p, {out_args});\n}}\n")
            continue
        cases = "".join(f"    case {c}: return {p}{letter}{c}_{name}(t, z, p, {out_args});\n"
                        for c in ids)
        voids = "".join(f" (void){a.strip()};" for a in out_args.split(","))
        out.append(f"{sig} {{\n    (void)t; (void)z; (void)p;{voids}\n"
                   f"    switch (c) {{\n{cases}    default: return 3;\n    }}\n}}\n")
    stm_sig = (f"int {p}{group}_stm_rhs(int c, double t, const double* y, const double* p, "
               "double* dy)")
    sigs.append(stm_sig)
    if numeric and group == "boundary":
        # One riding solve for both (the riding problem is the costly part).
        fused = (f"    int rc = {p}riding_rhs_jac(c, t, y, p, dy, A);\n"
                 "    if (rc) return rc;")
    else:
        fused = (f"    int rc = {p}{group}_rhs(c, t, y, p, dy);\n    if (rc) return rc;\n"
                 f"    rc = {p}{group}_jac(c, t, y, p, A);\n    if (rc) return rc;")
    out.append(f"""{stm_sig} {{
    double A[{nz * nz}];
    const double* Phi = y + {nz};
    double* dPhi = dy + {nz};
{fused}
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
    return 0;
}}
""")
    if group == "boundary":
        # With the parameter sensitivities: y = [z, Phi, Psi], Psi' = A Psi + dF_b/dp.
        p_sig = (f"int {p}{group}_stm_p_rhs(int c, double t, const double* y, const double* p, "
                 "double* dy)")
        sigs.append(p_sig)
        out.append(f"""{p_sig} {{
    double A[{nz * nz}];
    double B[{nz * max(np, 1)}];
    const double* Psi = y + {nz + nz * nz};
    double* dPsi = dy + {nz + nz * nz};
    int rc = {p}{group}_stm_rhs(c, t, y, p, dy);
    if (rc) return rc;
    rc = {p}{group}_jac(c, t, y, p, A);
    if (rc) return rc;
    rc = {p}{group}_dfdp(c, t, y, p, B);
    if (rc) return rc;
    for (int i = 0; i < {nz}; ++i)
        for (int j = 0; j < {np}; ++j) {{
            double s = B[i * {max(np, 1)} + j];
            for (int k = 0; k < {nz}; ++k) s += A[i * {nz} + k] * Psi[k * {max(np, 1)} + j];
            dPsi[i * {max(np, 1)} + j] = s;
        }}
    return 0;
}}
""")
    return out, sigs


def dispatch(gen: "KernelText") -> tuple[list[str], list[str]]:
    """The dispatchers of the boundary and the singular arcs.

    Parameters
    ----------
    gen : KernelText
        The system being printed.

    Returns
    -------
    tuple
        The functions' texts, and their signatures.
    """
    arc_ids, exact, singular = gen.arc_ids, gen.exact, gen.singular
    common_specs = [
        ("rhs", "double* dz", "dz"), ("jac", "double* A", "A"), ("hamiltonian", "double* H", "H"),
        ("cost_rate", "double* L", "L"), ("control", "double* u", "u"),
    ]
    dispatch, dispatch_sigs = dispatchers(gen, "boundary", "b", arc_ids, [
        *common_specs,
        ("hamiltonian_grad", "double* Ht, double* Hz", "Ht, Hz"),
        ("dfdp", "double* B", "B"),
        ("dfdt", "double* Ft", "Ft"),
        ("hamiltonian_pgrad", "double* Hp", "Hp"),
        ("multiplier_pgrad", "double* Mp", "Mp"),
        ("multiplier", "double* mu", "mu"),
        ("multiplier_grad", "double* Mt, double* Mz", "Mt, Mz"),
    ])
    tang, tang_sigs = dispatchers(gen, "boundary", "b", exact, [
        ("tangency", "double* N", "N"),
        ("tangency_grad", "double* Nt, double* Nx", "Nt, Nx"),
        ("tangency_hess", "double* Nxx, double* Nxt", "Nxx, Nxt"),
        ("tangency_pgrad", "double* Np, double* Nxp", "Np, Nxp"),
    ])
    # The tangency group needs no STM right-hand sides of its own.
    dispatch += tang[:-2]
    dispatch_sigs += tang_sigs[:-2]
    more, more_sigs = dispatchers(gen, "singular", "s", singular, [
        *common_specs,
        ("legendre", "double* LC", "LC"), ("junction", "double* N", "N"),
        ("junction_grad", "double* Nt, double* Nz", "Nt, Nz"),
    ])
    dispatch += more
    dispatch_sigs += more_sigs
    return dispatch, dispatch_sigs
