"""What every part of the C generator shares: the sizes, the symbols and the functions so far."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import sympy as sp
from hybrid_variational_compiler import Unsupported

from auto_optimal_control.kernels.arc_graph import ArcGraph, arc_costate_rates, arc_dynamics, arc_laws, corner_guards
from auto_optimal_control.kernels.functions import CFunction, Writer
from auto_optimal_control.kernels.printing import c_identifier, smooth
from auto_optimal_control.symbolic.expressions import as_expr

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.symbolic.system import PontryaginSystem


class KernelText:
    """One system being printed as C: its sizes, its symbols, and the functions printed so far.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    name : str, optional
        The kernels' name; the problem's by default.
    rewriter : hybrid_variational_compiler.rewrite.Rewriter, optional
        Finds cheaper programs for the graph steps printed.
    """

    def __init__(
        self, pmp: "PontryaginSystem", name: str | None = None, rewriter: "Rewriter | None" = None,
    ) -> None:
        self.pmp, self.rewriter = pmp, rewriter
        self.ident = c_identifier(name or pmp.problem.name)
        self.p = f"aoc_{self.ident}_"
        self.n = len(pmp.states)
        self.nz, self.np = 2 * self.n, len(pmp.params)
        self.nsw, self.nu = len(pmp.switching_functions), len(pmp.controls)
        self.nc = len(pmp.path_constraints)
        self.nm = self.nsw + self.nc
        self.qmax = 3                       # the highest constraint order with exact arcs
        self.bc = bc = pmp.boundary
        self.nnu, self.nr = len(bc.nu), len(bc.residuals)
        self.free_tf = pmp.problem.free_final_time
        self.mset = max([1] + [len(idx) for idx, _ in pmp.boundary_sets])
        #: Whether the arcs are ridden at run time (``riding.py``).
        self.numeric = pmp.riding is not None

        self.t_sym = sp.Symbol("t")
        self.tzp = "double t, const double* z, const double* p"
        #: The problem's symbols as the functions' arguments, and the boundary functions'.
        self.mapping = {pmp.time: self.t_sym}
        self.mapping.update({s: sp.Symbol(f"z[{i}]") for i, s in enumerate(pmp.z)})
        self.mapping.update({s: sp.Symbol(f"p[{j}]") for j, s in enumerate(pmp.params)})
        self.bc_map = {s: sp.Symbol(f"p[{j}]") for j, s in enumerate(pmp.params)}
        self.bc_map.update({s: sp.Symbol(f"z0[{i}]") for i, s in enumerate(bc.x0 + bc.lam0)})
        self.bc_map.update({s: sp.Symbol(f"zf[{i}]") for i, s in enumerate(bc.xf + bc.lamf)})
        self.bc_map.update({s: sp.Symbol(f"nu[{j}]") for j, s in enumerate(bc.nu)})
        if self.free_tf:
            assert isinstance(bc.tf, sp.Symbol), "a free final time is a symbol"
            self.bc_map[bc.tf] = sp.Symbol("tf")
        self.z_c = [self.mapping[s] for s in pmp.z]
        self.p_c = [self.mapping[s] for s in pmp.params]

        self.flags = [sp.Symbol(f"on{k}") for k in range(self.nm)]
        self.flag_lines = [line for k in range(self.nm) for line in
                           (f"    const double on{k} = arc[{k}] ? 1.0 : 0.0;", f"    (void)on{k};")]
        self.rhs = [smooth(e) for e in pmp.dynamics]
        self.xdot_arc, self.l_arc = arc_dynamics(pmp, self.flags)
        # F on an arc and its derivatives on a graph (see ArcGraph); in SymPy where a graph
        # cannot record the problem.
        self.arc_graph: ArcGraph | None = None
        self.f_arc: list[sp.Expr] | None = None
        try:
            self.arc_graph = ArcGraph(pmp, self.flags)
        except Unsupported:
            self.f_arc = self.xdot_arc + arc_costate_rates(pmp, self.flags)
        self.f_arc_c = None if self.f_arc is None else [as_expr(e.xreplace(self.mapping)) for e in self.f_arc]
        # the clipped laws' corners, then the problem's own (its dynamics' kinks and jumps)
        self.k_arc = corner_guards(arc_laws(pmp, self.flags)) + list(pmp.problem.kinks)
        self.nk = len(self.k_arc)
        self.s_mat = [smooth(sw.expr) for sw in pmp.switching_functions]
        self.s_c = [as_expr(e.xreplace(self.mapping)) for e in self.s_mat]
        self.g = [smooth(c.expr) for c in pmp.path_constraints]

        #: The functions to render, in order.
        self.functions: list[CFunction] = []
        #: ``(signature, text)`` of the kernels that choose between two others by the flags.
        self.arc_kernels: list[tuple[str, str]] = []
        #: ``(signature, text)`` of the tangency derivatives that scale another limit's.
        self.shared_derivatives: list[tuple[str, str]] = []
        self.riding_tape, self.riding_text = "", ""
        #: The ids with an arc, the limits with exact arcs, and the controls with singular ones.
        self.arc_ids: list[int] = []
        self.exact: list[int] = []
        self.singular: list[int] = []

        # A path constraint's penalty is ``flag * w * g * dg``: its whole tape, Hessian and all, for
        # a flag that is usually zero. So each arc kernel comes in two, chosen by the flags.
        self.no_penalty: dict[sp.Symbol, sp.Expr] = {flag: sp.Integer(0) for flag in self.flags[self.nsw:]}
        if self.arc_graph is not None:
            self.penalty_flags = any(self.arc_graph.uses(i, flag.name) for flag in self.flags[self.nsw:]
                                     for i in range(self.nz))
        else:
            assert self.f_arc is not None, "an arc without a graph has its rates written out"
            self.penalty_flags = any(flag in e.free_symbols for flag in self.flags[self.nsw:] for e in self.f_arc)

    def per_arc(self, name: str, out: str, write: "Writer") -> None:
        """Print ``int {P}{name}(t, z, p, arc, out)``, without a penalty's work when its flag is off.

        Parameters
        ----------
        name : str
            The kernel's name, after the prefix.
        out : str
            Its output array.
        write : callable
            Writes the kernel's outputs into a function, with the flags given substituted.
        """
        def emit(function: str, off: Mapping[sp.Symbol, sp.Expr]) -> None:
            f = CFunction(f"int {self.p}{function}({self.tzp}, const int* arc, double* {out})",
                          ["t", "z", "p", "arc"])
            f.pre = self.flag_lines
            write(f, off)
            self.functions.append(f)
        if not self.penalty_flags:
            emit(name, {})
            return
        emit(name + "_penalized", {})
        emit(name + "_free", self.no_penalty)
        penalty_guard = " || ".join(f"arc[{self.nsw + c}]" for c in range(self.nc))
        sig = f"int {self.p}{name}({self.tzp}, const int* arc, double* {out})"
        self.arc_kernels.append((sig, f"{sig} {{\n    return ({penalty_guard}) ? "
                                      f"{self.p}{name}_penalized(t, z, p, arc, {out}) : "
                                      f"{self.p}{name}_free(t, z, p, arc, {out});\n}}\n"))
