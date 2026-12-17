"""One generated C function: its outputs, computed through common subexpressions."""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import sympy as sp
from hybrid_variational_compiler import cgen
from hybrid_variational_compiler.symbolic import OUTLINED_PREFIX, Outlined

from auto_optimal_control.kernels.arc_graph import ArcGraph
from auto_optimal_control.kernels.printing import c_text
from auto_optimal_control.kernels.steps import TZP, step_of

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

#: Writes one kernel's body into a function, with a penalty's flags substituted.
Writer = Callable[["CFunction", Mapping[sp.Symbol, sp.Expr]], None]


class CFunction:
    """One generated C function: outputs computed through common subexpressions."""

    def __init__(
        self, signature: str, args: Sequence[str], mapping: Mapping[sp.Symbol, sp.Symbol] | None = None,
    ) -> None:
        self.signature = signature
        self.args = args
        self.pre = []
        self.zero = []
        self.outputs: list[tuple[str, sp.Basic]] = []
        self.mapping = mapping
        self.helpers = []
        self.post = []
        self.graph: ArcGraph | None = None          # outputs that are steps of a graph: see out_step
        self.steps = []
        self.printed = []          # (graph, steps) printed, for the externs they call

    def zero_fill(self, array: str, size: int) -> None:
        """Set an output array to zero before the outputs are assigned.

        Parameters
        ----------
        array : str
            The array's name.
        size : int
            Its length.
        """
        if size:
            self.zero.append(f"    for (int i_ = 0; i_ < {size}; ++i_) {array}[i_] = 0.0;")

    def out(self, lhs: str, expr: sp.Basic) -> None:
        """Assign an expression to an output.

        Parameters
        ----------
        lhs : str
            The C expression assigned to.
        expr : sp.Basic
            The value.
        """
        self.outputs.append((lhs, expr))

    def out_step(self, lhs: str, step: int) -> None:
        """Assign step ``step`` of ``self.graph`` (an :class:`ArcGraph`) to ``lhs``.

        Parameters
        ----------
        lhs : str
            The C expression assigned to.
        step : int
            The graph step.
        """
        self.steps.append((lhs, step))

    def render(self, mapping: Mapping[sp.Symbol, sp.Symbol], rewriter: "Rewriter | None" = None) -> str:
        """The function's C, its graph steps rewritten by ``rewriter`` if given.

        Parameters
        ----------
        mapping : Mapping[sp.Symbol, sp.Symbol]
            The C name each symbol is printed as.
        rewriter : Rewriter | None, default None
            Finds cheaper programs for the graph steps.

        Returns
        -------
        str
            The text.
        """
        mapping = self.mapping or mapping
        lines = [self.signature + " {"]
        lines += [f"    (void){a};" for a in self.args]
        lines += self.pre
        lines += self.zero
        keep = [(lhs, e.xreplace(mapping)) for lhs, e in self.outputs]
        keep = [(lhs, e) for lhs, e in keep if not (self.zero and e == 0)]
        if keep:
            repl, reduced = sp.cse([e for _, e in keep], symbols=sp.numbered_symbols("cse"))
            # CSE can pull out a condition of a Piecewise (``zf[3] < 0``), so these are
            # ``Basic``, not all expressions.
            reduced = [sp.sympify(e) for e in reduced]
            lines += self._outlined_lines([e for _, e in repl] + reduced, rewriter)
            for s, e in repl:
                lines.append(f"    const double {s} = {c_text(e)};")
            for (lhs, _), e in zip(keep, reduced, strict=True):
                lines.append(f"    {lhs} = {c_text(e)};")
        if self.steps:
            lines += self._step_lines(rewriter)
        lines += self.post
        lines.append("    return 0;")
        lines.append("}")
        return "\n".join([*self.helpers, "\n".join(lines)])

    def _step_lines(self, rewriter: "Rewriter | None" = None) -> list[str]:
        """Statements computing the outputs given as graph steps."""
        arc = self.graph
        if arc is None:
            raise ValueError("outputs given as graph steps need the arc's graph")
        zero = arc.graph.zero
        keep = [(lhs, k) for lhs, k in self.steps if not (self.zero and k == zero)]
        if not keep:
            return []
        prefix = "g_" + re.sub(r"\W", "_", self.signature.split("(")[0].split()[-1])
        helpers, body, operand = cgen.block(arc.graph, [k for _, k in keep], arc.names,
                                            prefix, arc.c_params, rewriter=rewriter)
        self.printed.append((arc.graph, [k for _, k in keep]))
        self.helpers += helpers
        return body + [f"    {lhs} = {operand(k)};" for lhs, k in keep]

    def _outlined_lines(self, exprs: Sequence[sp.Basic | Outlined], rewriter: "Rewriter | None" = None) -> list[str]:
        """Statements computing the :class:`~hybrid_variational_compiler.symbolic.Outlined` steps used.

        What each input of the tape is called here comes from the functions' own
        arguments. The boundary residuals work on ``tf`` and ``zf``, which go by
        ``t`` and ``z`` in these statements, as they do everywhere else, whether or not a
        step reads them.
        """
        nodes = [node for e in exprs for node in sp.sympify(e).atoms(Outlined)]
        if not nodes:
            return []
        tape = nodes[0].graph
        names = {}
        for node in nodes:
            names.update(zip(tape.input_names(step_of(node)), map(str, node.args[1:]), strict=True))
        # a boundary function (its arguments tf and zf) calls the steps' helpers with t and z
        # even when no step reads them: a start's own steps read only the parameters
        boundary = "zf" in self.args
        if boundary:
            names = {name: "t" if text == "tf" else text.replace("zf[", "z[")
                     for name, text in names.items()}
        steps = sorted({step_of(node) for node in nodes})
        prefix = "h_" + re.sub(r"\W", "_", self.signature.split("(")[0].split()[-1])
        helpers, body, operand = cgen.block(tape, steps, names, prefix, TZP, rewriter=rewriter)
        self.helpers = helpers
        self.printed.append((tape, steps))
        head = ["    const double t = tf; const double* z = zf; (void)t; (void)z;"] if boundary else []
        return head + body + [f"    const double {OUTLINED_PREFIX}{k} = {operand(k)}; "
                              f"(void){OUTLINED_PREFIX}{k};" for k in steps]
