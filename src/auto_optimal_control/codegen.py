"""Print a :class:`~auto_optimal_control.pontryagin.PontryaginSystem` as plain C99.

:func:`generate_c` returns a header and a source file that depend only on
``<math.h>``. Every function returns ``0`` on success. Arrays are row-major;
``z = [x, lambda]`` (``NZ = 2 n`` entries), ``p`` is the parameter vector.

Functions, for a prefix ``P`` (``aoc_<name>_``)::

    int P_rhs(t, z, p, dz)                   z' = F(t, z, p), bang-bang controls switch inside
    int P_rhs_arc(t, z, p, arc, dz)          F on a fixed arc: arc[k] = 1 puts bang-bang
                                             control k at its upper bound, 0 at its lower one;
                                             arc[NSW + c] = 1 turns path constraint c's
                                             penalty on (NM = NSW + NC flags in all)
    int P_jac_arc(t, z, p, arc, A)           A = dF/dz        (NZ x NZ)
    int P_dfdp_arc(t, z, p, arc, B)          B = dF/dp        (NZ x NP)
    int P_stm_rhs(t, y, p, arc, with_p, dy)  y = [z, Phi (NZ x NZ), Psi (NZ x NP) if with_p]:
                                             Phi' = A Phi, Psi' = A Psi + B
    int P_stm_jump(k, t, y, p, arc, with_p)  apply the jump of Phi (and Psi) when mode k
                                             changes sign; arc is the arc before. A path
                                             constraint (k >= NSW) has no jump.
    int P_switching(t, z, p, S)              switching functions (NSW)
    int P_switching_grad(t, z, p, St, Sz, Sp)  dS/dt (NSW), dS/dz (NSW x NZ), dS/dp (NSW x NP)
    int P_constraint(t, z, p, g)             path constraints g (NC); g <= 0 is feasible
    int P_modes(t, z, p, M)                  the NM mode functions: S, then -g. Flag k of
                                             the arc is 1 exactly where M[k] < 0
    int P_kinks_arc(t, z, p, arc, K)         guards (NK): zero where a clipped
                                             control meets its bound, so F has a kink there,
                                             then the problem's own kinks (its dynamics').
                                             Integration restarts at each
    int P_constraint_rate_arc(t, z, p, arc, gd)  dg/dt along the flow on a fixed arc (NC).
                                             Its zeros are the peaks and troughs of g:
                                             between them g is monotone and crosses zero
                                             at most once
    int P_control(t, z, p, u)                optimal control u* (NU)
    int P_control_bounds(t, z, p, lo, hi)    each control's bounds (NU each; +-HUGE_VAL
                                             where unbounded)
    int P_hamiltonian(t, z, p, H)            H at u* (one value)
    int P_cost_rate(t, z, p, L)              running cost at u* (one value)
    int P_cost_rate_arc(t, z, p, arc, L)     running cost on a fixed arc
    int P_residual(z0, zf, nu, tf, p, R)     boundary residuals (NR); tf is ignored when the
                                             final time is fixed
    int P_residual_jac(z0, zf, nu, tf, p, Rz0, Rzf, Rnu, Rtf, Rp)
                                             dR/dz0, dR/dzf (NR x NZ), dR/dnu (NR x NNU),
                                             dR/dtf (NR), dR/dp (NR x NP)

Exact boundary arcs of path constraint ``c`` get ``P_b<c>_*`` functions
(dispatched by ``P_boundary_*(c, ...)``), and singular arcs of switching
function ``k`` get ``P_s<k>_*`` (dispatched by ``P_singular_*(k, ...)``):
the dynamics at the singular control, its Jacobian, the control, ``H``, the
running cost, the Legendre-Clebsch coefficient ``-dS''/du``, and the
junction conditions ``(S, S')`` with their gradients in ``t`` and ``z``.

The jump uses the saltation matrix. Let switching function ``S`` cross zero
at ``t_s``, with ``F-`` and ``F+`` the dynamics on the arcs before and after
it and ``Sdot = dS/dt + dS/dz . F-``. Then
``Phi+ = Phi- + (F+ - F-) (dS/dz Phi-) / Sdot`` and
``Psi+ = Psi- + (F+ - F-) (dS/dz Psi- + dS/dp) / Sdot``.

A path constraint's penalty ``w/2 max(0, g)^2`` and its gradient vanish at
``g = 0``, so ``F`` is continuous across a crossing and the STM has no jump.
"""

from typing import TYPE_CHECKING

from auto_optimal_control.kernels import free_arcs
from auto_optimal_control.kernels.assembly import held_signatures, render_body, render_header
from auto_optimal_control.kernels.context import KernelText
from auto_optimal_control.kernels.dispatch import dispatch
from auto_optimal_control.kernels.exact_arcs import exact_arcs, singular_arcs
from auto_optimal_control.kernels.stm import dense_stm, stm_and_macros

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.symbolic.system import PontryaginSystem


def generate_c(
    pmp: "PontryaginSystem", name: str | None = None, rewriter: "Rewriter | None" = None,
) -> tuple[str, str, str, dict[str, int]]:
    """Print a system as C99.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    name : str, optional
        The kernels' name; the problem's by default.
    rewriter : hybrid_variational_compiler.rewrite.Rewriter, optional
        With one, the graph steps are printed by the cheaper programs it finds: the header
        is the same.

    Returns
    -------
    tuple
        ``(prefix, header, source, macros)``: the functions' prefix, the two files' texts and
        the sizes by name.
    """
    gen = KernelText(pmp, name, rewriter)
    free_arcs.free_flow(gen)
    free_arcs.switching(gen)
    free_arcs.constraints(gen)
    free_arcs.free_control(gen)
    free_arcs.bounds_and_costs(gen)
    free_arcs.boundary_residual(gen)
    free_arcs.hamiltonian_gradients(gen)
    exact_arcs(gen)
    singular_arcs(gen)

    dispatchers, dispatch_sigs = dispatch(gen)
    held_sigs = held_signatures(gen)
    body = render_body(gen, held_sigs)
    macros, sparse_sigs, sparse_stm = stm_and_macros(gen)
    stm_sigs, stm = dense_stm(gen)
    header = render_header(gen, macros, [*stm_sigs, *sparse_sigs, *dispatch_sigs, *held_sigs])
    source = "\n".join([
        f"/* Generated by auto-optimal-control for problem {pmp.problem.name!r}. Do not edit. */",
        "#include <math.h>",
        '#include "{header}"',
        "",
        body,
        stm,
        sparse_stm,
        "\n".join(dispatchers),
        "\n".join(text for _, text in (*gen.arc_kernels, *gen.shared_derivatives)),
    ])
    return gen.p, header, source, macros
