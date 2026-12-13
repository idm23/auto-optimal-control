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

import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import sympy as sp
from hybrid_variational_compiler import Graph, Unsupported, cgen
from hybrid_variational_compiler.symbolic import OUTLINED_PREFIX, Outlined
from numpy.typing import NDArray
from sympy.printing.c import C99CodePrinter

from auto_optimal_control.expressions import as_expr
from auto_optimal_control.functions import greater, lesser
from auto_optimal_control.pontryagin import BoundaryArc, substitute_law
from auto_optimal_control.problem import Box
from auto_optimal_control.riding import riding_kernels

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.pontryagin import PontryaginSystem, StateConstraint


class _Printer(C99CodePrinter):
    """C99 printer that expands small integer and half-integer powers."""

    def print_pow(self, expr: sp.Pow) -> str:
        base, exp = expr.args
        if exp.is_Integer and 2 <= exp <= 4:
            b = self.parenthesize(base, 100)
            return "(" + "*".join([b] * int(exp)) + ")"
        if exp == -1:
            return f"(1.0/{self.parenthesize(base, 100)})"
        if exp.is_Integer and -4 <= exp <= -2:
            b = self.parenthesize(base, 100)
            return "(1.0/(" + "*".join([b] * int(-exp)) + "))"
        if exp == sp.Rational(1, 2):
            return f"sqrt({self._print(base)})"
        if exp == -sp.Rational(1, 2):
            return f"(1.0/sqrt({self._print(base)}))"
        if exp == sp.Rational(3, 2):
            b = self._print(base)
            return f"(({b})*sqrt({b}))"
        if exp == -sp.Rational(3, 2):
            b = self._print(base)
            return f"(1.0/(({b})*sqrt({b})))"
        return super()._print_Pow(expr)

    def print_true(self, expr: sp.logic.boolalg.BooleanTrue) -> str:
        return "1"

    def print_false(self, expr: sp.logic.boolalg.BooleanFalse) -> str:
        return "0"


# SymPy's printers dispatch on ``_print_<class name>``: bind the handlers under those names.
for _name, _handler in {"_print_Pow": _Printer.print_pow, "_print_BooleanTrue": _Printer.print_true,
                        "_print_BooleanFalse": _Printer.print_false}.items():
    setattr(_Printer, _name, _handler)


_PRINTER = _Printer()


def _c(expr: sp.Basic) -> str:
    out = _PRINTER.doprint(expr)
    if not isinstance(out, str):
        raise TypeError(f"{expr!r} printed as {out!r}, not as C")
    return out


def c_identifier(name: str) -> str:
    """A C identifier derived from ``name``."""
    ident = re.sub(r"\W", "_", name or "problem")
    if not ident or ident[0].isdigit():
        ident = "p_" + ident
    return ident


def _abs(a: sp.Expr) -> sp.Expr:
    return sp.Piecewise((a, a >= 0), (-a, True))


def _arc_smooth(expr: sp.Expr) -> sp.Expr:
    """:func:`_smooth` for boundary-arc kernels: Abs as Piecewise, and Min/Max as the
    unevaluated :mod:`~auto_optimal_control.functions` (clipped riding controls
    are built with those already; see there for why).
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = as_expr(expr.replace(sp.Abs, _abs))
    if expr.has(sp.Min, sp.Max):
        expr = as_expr(expr.replace(sp.Min, lesser).replace(sp.Max, greater))
    return expr


def _smooth(expr: sp.Expr) -> sp.Expr:
    """Min/Max (saturated controls) and Abs as Piecewise, so they differentiate and print.

    SymPy differentiates ``Abs`` through ``re``/``im`` unless it can prove the
    argument real; as a Piecewise its derivative is the plain ``sign(a) a'``.
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = as_expr(expr.replace(sp.Abs, _abs))
    if expr.has(sp.Min, sp.Max):
        expr = expr.rewrite(sp.Piecewise)
    return expr


_TZP = [("double", "t"), ("const double*", "z"), ("const double*", "p")]


#: Writes one kernel's body into a function, with a penalty's flags substituted.
Writer = Callable[["_Function", Mapping[sp.Symbol, sp.Expr]], None]


class _Function:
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
        self.graph: _ArcGraph | None = None          # outputs that are steps of a graph: see out_step
        self.steps = []
        self.printed = []          # (graph, steps) printed, for the externs they call

    def zero_fill(self, array: str, size: int) -> None:
        if size:
            self.zero.append(f"    for (int i_ = 0; i_ < {size}; ++i_) {array}[i_] = 0.0;")

    def out(self, lhs: str, expr: sp.Basic) -> None:
        self.outputs.append((lhs, expr))

    def out_step(self, lhs: str, step: int) -> None:
        """Assign step ``step`` of ``self.graph`` (an :class:`_ArcGraph`) to ``lhs``."""
        self.steps.append((lhs, step))

    def render(self, mapping: Mapping[sp.Symbol, sp.Symbol], rewriter: "Rewriter | None" = None) -> str:
        """The function's C, its graph steps rewritten by ``rewriter`` if given."""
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
                lines.append(f"    const double {s} = {_c(e)};")
            for (lhs, _), e in zip(keep, reduced, strict=True):
                lines.append(f"    {lhs} = {_c(e)};")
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
            names.update(zip(tape.input_names(_step_of(node)), map(str, node.args[1:]), strict=True))
        # a boundary function (its arguments tf and zf) calls the steps' helpers with t and z
        # even when no step reads them: a start's own steps read only the parameters
        boundary = "zf" in self.args
        if boundary:
            names = {name: "t" if text == "tf" else text.replace("zf[", "z[")
                     for name, text in names.items()}
        steps = sorted({_step_of(node) for node in nodes})
        prefix = "h_" + re.sub(r"\W", "_", self.signature.split("(")[0].split()[-1])
        helpers, body, operand = cgen.block(tape, steps, names, prefix, _TZP, rewriter=rewriter)
        self.helpers = helpers
        self.printed.append((tape, steps))
        head = ["    const double t = tf; const double* z = zf; (void)t; (void)z;"] if boundary else []
        return head + body + [f"    const double {OUTLINED_PREFIX}{k} = {operand(k)}; "
                              f"(void){OUTLINED_PREFIX}{k};" for k in steps]


class _ArcGraph:
    """The state-costate dynamics on an arc, ``F = [f, -dH/dx]``, built on a graph.

    ``H`` is recorded once with the controls as inputs, and the costate rates
    are its gradient in the states, one reverse pass; the arc's control laws
    are substituted after. SymPy's ``diff`` writes each ``dH/dx`` out and its
    Jacobian takes most of code generation on large dynamics; here ``F`` and its
    derivatives take milliseconds and are about half the size. The steps are
    printed with :func:`hybrid_variational_compiler.cgen.block`.

    The graph is the one the problem's :class:`Outlined` steps belong to, if
    there are any. Input names are the symbols' names; ``names`` gives the C
    text of each in a kernel ``(t, z, p, arc)``. Raises :class:`Unsupported`
    where a graph cannot record the problem.
    """

    c_params: ClassVar[list[tuple[str, str]]] = [*_TZP, ("const int*", "arc")]

    def __init__(self, pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> None:
        laws = _arc_laws(pmp, flags)
        penalties = _arc_penalties(pmp, flags)
        ham = pmp.hamiltonian_full - pmp.penalty
        exprs = [ham, *laws, *pmp.problem.dynamics, *(c.expr for _, c in penalties),
                 *(c.penalty for _, c in penalties)]
        graphs = {node.graph for e in exprs for node in sp.sympify(e).atoms(Outlined)}
        if len(graphs) > 1:
            raise Unsupported("outlined steps of more than one graph")
        g = self.graph = graphs.pop() if graphs else Graph()
        self.names = {pmp.time.name: "t"}
        self.names.update({s.name: f"z[{i}]" for i, s in enumerate(pmp.z)})
        self.names.update({s.name: f"p[{j}]" for j, s in enumerate(pmp.params)})
        self.names.update({s.name: f"(arc[{k}] ? 1.0 : 0.0)" for k, s in enumerate(flags)})
        taken = [pmp.time, *pmp.z, *pmp.params, *flags]
        if len({s.name for s in (*taken, *pmp.control_law)}) != len(taken) + len(pmp.control_law):
            raise Unsupported("two symbols share a name")

        states = [x.name for x in pmp.states]
        n = len(states)
        rhs = [g.from_sympy(f) for f in pmp.problem.dynamics]
        rhs += [g.neg(d) for d in g.gradient(g.from_sympy(ham), states)]
        for flag, c in penalties:
            gq = g.from_sympy(c.expr)
            w = g.mul(g.from_sympy(flag * c.penalty), gq)
            rhs[n:] = [g.sub(e, g.mul(w, d)) for e, d in zip(rhs[n:], g.gradient(gq, states), strict=True)]
        self.F = g.substitute(rhs, {u.name: g.from_sympy(law)
                                    for u, law in zip(pmp.control_law, laws, strict=True)})
        for k in self.F:
            if not set(g.input_names(k)) <= self.names.keys():
                raise Unsupported(f"F depends on {set(g.input_names(k)) - self.names.keys()}")
        self.time, self.z = pmp.time.name, [s.name for s in pmp.z]
        self.params = [s.name for s in pmp.params]
        self._free = {}
        self._cache = {}

    def uses(self, k: int, name: str) -> bool:
        """Whether ``F[k]`` depends on input ``name``."""
        return self.graph.depends_on(self.F[k], name)

    def outputs(self, off: Mapping[sp.Symbol, sp.Expr]) -> list[int]:
        """``F``'s steps with the flags in ``off`` (symbols) set to zero."""
        key = frozenset(s.name for s in off)
        if key not in self._free:
            zero = dict.fromkeys(key, self.graph.zero)
            self._free[key] = self.graph.substitute(self.F, zero) if zero else self.F
        return self._free[key]

    def jacobian(self, off: Mapping[sp.Symbol, sp.Expr], wrt: str) -> list[list[int]]:
        """``dF/dz``, ``dF/dp`` or ``dF/dt`` (``wrt``: ``"z"``, ``"p"``, ``"t"``) as rows of steps."""
        key = (frozenset(s.name for s in off), wrt)
        if key not in self._cache:
            rhs = self.outputs(off)
            if wrt == "t":
                self._cache[key] = [[self.graph.diff(e, self.time)] for e in rhs]
            else:
                names = self.z if wrt == "z" else self.params
                self._cache[key] = self.graph.jacobian(rhs, names)
        return self._cache[key]


def _arc_penalties(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> "list[tuple[sp.Symbol, StateConstraint]]":
    """``(flag, constraint)`` for each path constraint with a penalty."""
    nsw = len(pmp.switching_functions)
    return [(flag, c) for c, flag in zip(pmp.path_constraints, flags[nsw:], strict=True)
            if c.penalty is not None]


def _arc_dynamics(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> tuple[list[sp.Expr], sp.Expr]:
    """State rates and running cost with each mode fixed by a 0/1 flag.

    On an arc, bang-bang control k equals ``flag_k * upper + (1 - flag_k) *
    lower``, a smooth expression, so derivatives with respect to parameters in
    the bounds come out right. Path constraint c's penalty is
    ``flag_{NSW + c} * w / 2 * g**2``. The costate rates are
    :func:`_arc_costate_rates`, or :class:`_ArcGraph`'s.
    """
    law = {u: _smooth(e) for u, e in zip(pmp.control_law, _arc_laws(pmp, flags), strict=True)}
    xdot = [substitute_law(f, law) for f in pmp.problem.dynamics]
    cost = substitute_law(pmp.problem.running_cost, law) + pmp.barrier
    for flag, c in _arc_penalties(pmp, flags):
        cost += flag * c.penalty / 2 * c.expr ** 2
    return [_smooth(e) for e in xdot], _smooth(cost)


def _arc_costate_rates(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> list[sp.Expr]:
    """``-dH/dx`` at the arc's laws, in SymPy (where :class:`_ArcGraph` cannot record ``H``)."""
    law = {u: _smooth(e) for u, e in zip(pmp.control_law, _arc_laws(pmp, flags), strict=True)}
    ham = pmp.hamiltonian_full - pmp.penalty      # the penalty is added per arc below
    lamdot = [-substitute_law(sp.diff(ham, x), law) for x in pmp.states]
    for flag, c in _arc_penalties(pmp, flags):
        lamdot = [e - flag * c.penalty * c.expr * sp.diff(c.expr, x)
                  for e, x in zip(lamdot, pmp.states, strict=True)]
    return [_smooth(e) for e in lamdot]


def _step_of(node: Outlined) -> int:
    """The graph step an outlined node stands for (its first argument)."""
    step = node.args[0]
    if not isinstance(step, sp.Integer):
        raise TypeError(f"{node!r} names no step")
    return int(step)


def _kinks(laws: Sequence[sp.Expr]) -> list[sp.Expr]:
    """Where a clipped law switches branch: ``a - b`` for each ``Min(a, b)`` or ``Max(a, b)``."""
    out, seen = [], set()
    for law in laws:
        for node in sorted(sp.sympify(law).atoms(sp.Min, sp.Max), key=sp.default_sort_key):
            args = node.args
            for i in range(len(args)):
                for j in range(i + 1, len(args)):
                    guard = _smooth(as_expr(args[i]) - as_expr(args[j]))
                    # One guard for a corner, up to sign. Two that only simplify to the same
                    # thing would cost an extra guard; simplifying every pair costs far more.
                    key = sp.expand(guard)
                    if guard.free_symbols and key not in seen:
                        seen |= {key, -key}
                        out.append(guard)
    return out


def _stm_pattern(
    f: Sequence[AbstractSet[sp.Basic]], s_mat: Sequence[sp.Expr], flags: Sequence[sp.Symbol], z: Sequence[sp.Symbol],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """What ``Phi`` can hold on the fixed arcs of ``propagate``.

    ``F`` is the symbols each ``F[i]`` involves.
    ``(depends, reach)``, both ``NZ x NZ``: ``depends[i, k]`` when ``F[i]`` involves ``z[k]``,
    and ``reach[i, j]`` when ``z[i]`` can respond to its start ``z[j]``: by the flow, or by the
    jump at switch ``k``, which adds ``dF @ grad S_k`` to ``Phi`` wherever ``F`` holds flag ``k``.
    ``F`` has the path constraints' penalties off: on, they would tie everything together.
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


def _sparse_stm(
    p: str, nz: int, depends: NDArray[np.bool_], reach: NDArray[np.bool_],
) -> tuple[int, int, tuple[str, str, str], str]:
    """``Phi`` as a list of the entries it can hold. FNI steps a flat vector, so it need not know.

    All of a step's work, its stages and its error, scales with the length of that vector, and
    on a free arc of a large problem most of ``Phi`` is zero for good. A jump goes through the
    dense code: jumps are rare.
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


def _arc_laws(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> list[sp.Expr]:
    """The control laws on an arc, bang-bang controls fixed by their flags (Min/Max kept).

    Other laws may contain a bang-bang law; it is replaced there too."""
    nsw = len(pmp.switching_functions)
    bang = {sw.control: flag * sw.upper + (1 - flag) * sw.lower
            for sw, flag in zip(pmp.switching_functions, flags[:nsw], strict=True)}
    on_arc = {pmp.control_law[u]: value for u, value in bang.items()}
    return [bang[u] if u in bang else as_expr(e.xreplace(on_arc)) for u, e in pmp.control_law.items()]


def generate_c(
    pmp: "PontryaginSystem", name: str | None = None, rewriter: "Rewriter | None" = None,
) -> tuple[str, str, str, dict[str, int]]:
    """Return ``(prefix, header, source)`` C99 text for ``pmp``. With a ``rewriter``
    (:class:`hybrid_variational_compiler.rewrite.Rewriter`) the graph steps are
    printed by the cheaper programs it finds: the header is the same."""
    ident = c_identifier(name or pmp.problem.name)
    p = f"aoc_{ident}_"
    n = len(pmp.states)
    nz, np = 2 * n, len(pmp.params)
    nsw, nu = len(pmp.switching_functions), len(pmp.controls)
    nc = len(pmp.path_constraints)
    nm = nsw + nc
    qmax = 3                       # the highest constraint order with exact arcs
    bc = pmp.boundary
    nnu, nr = len(bc.nu), len(bc.residuals)
    free_tf = pmp.problem.free_final_time

    t_sym = sp.Symbol("t")
    mapping = {pmp.time: t_sym}
    mapping.update({s: sp.Symbol(f"z[{i}]") for i, s in enumerate(pmp.z)})
    mapping.update({s: sp.Symbol(f"p[{j}]") for j, s in enumerate(pmp.params)})
    bc_map = {s: sp.Symbol(f"p[{j}]") for j, s in enumerate(pmp.params)}
    bc_map.update({s: sp.Symbol(f"z0[{i}]") for i, s in enumerate(bc.x0 + bc.lam0)})
    bc_map.update({s: sp.Symbol(f"zf[{i}]") for i, s in enumerate(bc.xf + bc.lamf)})
    bc_map.update({s: sp.Symbol(f"nu[{j}]") for j, s in enumerate(bc.nu)})
    if free_tf:
        assert isinstance(bc.tf, sp.Symbol), "a free final time is a symbol"
        bc_map[bc.tf] = sp.Symbol("tf")

    flags = [sp.Symbol(f"on{k}") for k in range(nm)]
    flag_lines = [line for k in range(nm) for line in
                  (f"    const double on{k} = arc[{k}] ? 1.0 : 0.0;", f"    (void)on{k};")]

    rhs = [_smooth(e) for e in pmp.dynamics]
    xdot_arc, l_arc = _arc_dynamics(pmp, flags)
    # F on an arc and its derivatives on a graph (see _ArcGraph); in SymPy where a graph
    # cannot record the problem.
    try:
        arc_graph = _ArcGraph(pmp, flags)
        f_arc = None
    except Unsupported:
        arc_graph = None
        f_arc = xdot_arc + _arc_costate_rates(pmp, flags)
    # the clipped laws' corners, then the problem's own (its dynamics' kinks and jumps)
    k_arc = _kinks(_arc_laws(pmp, flags)) + list(pmp.problem.kinks)
    nk = len(k_arc)
    z_c = [mapping[s] for s in pmp.z]
    p_c = [mapping[s] for s in pmp.params]
    s_mat = [_smooth(sw.expr) for sw in pmp.switching_functions]
    g = [_smooth(c.expr) for c in pmp.path_constraints]

    tzp = "double t, const double* z, const double* p"
    functions = []

    f = _Function(f"int {p}rhs({tzp}, double* dz)", ["t", "z", "p"])
    for i, e in enumerate(rhs):
        f.out(f"dz[{i}]", e)
    functions.append(f)

    # A path constraint's penalty is ``flag * w * g * dg``: its whole tape, Hessian and all, for
    # a flag that is usually zero. So each arc kernel comes in two, chosen by the flags.
    no_penalty = {flag: sp.Integer(0) for flag in flags[nsw:]}
    if arc_graph is not None:
        penalty_flags = any(arc_graph.uses(i, flag.name) for flag in flags[nsw:]
                            for i in range(nz))
    else:
        assert f_arc is not None, "an arc without a graph has its rates written out"
        penalty_flags = any(flag in e.free_symbols for flag in flags[nsw:] for e in f_arc)
    penalty_guard = " || ".join(f"arc[{nsw + c}]" for c in range(nc))
    arc_kernels = []

    def per_arc(name: str, out: str, write: "Writer") -> None:
        """``int {P}{name}(t, z, p, arc, out)``, without a penalty's work when its flag is off."""
        def emit(function: str, off: Mapping[sp.Symbol, sp.Expr]) -> None:
            f = _Function(f"int {p}{function}({tzp}, const int* arc, double* {out})",
                          ["t", "z", "p", "arc"])
            f.pre = flag_lines
            write(f, off)
            functions.append(f)
        if not penalty_flags:
            emit(name, {})
            return
        emit(name + "_penalized", {})
        emit(name + "_free", no_penalty)
        sig = f"int {p}{name}({tzp}, const int* arc, double* {out})"
        arc_kernels.append((sig, f"{sig} {{\n    return ({penalty_guard}) ? "
                                 f"{p}{name}_penalized(t, z, p, arc, {out}) : "
                                 f"{p}{name}_free(t, z, p, arc, {out});\n}}\n"))

    def write_rhs(f: _Function, off: Mapping[sp.Symbol, sp.Expr]) -> None:
        if arc_graph is not None:
            f.graph = arc_graph
            for i, k in enumerate(arc_graph.outputs(off)):
                f.out_step(f"dz[{i}]", k)
            return
        assert f_arc is not None, "an arc without a graph has its rates written out"
        for i, e in enumerate(f_arc):
            f.out(f"dz[{i}]", as_expr(e.xreplace(off)))

    def write_derivative(array: str, wrt: str, symbols: Sequence[sp.Symbol], width: int) -> "Writer":
        def write(f: _Function, off: Mapping[sp.Symbol, sp.Expr]) -> None:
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

    f_arc_c = None if f_arc is None else [as_expr(e.xreplace(mapping)) for e in f_arc]
    per_arc("rhs_arc", "dz", write_rhs)
    per_arc("jac_arc", "A", write_jac)
    per_arc("dfdp_arc", "B", write_dfdp)
    per_arc("dfdt_arc", "Ft", write_dfdt)

    f = _Function(f"int {p}switching({tzp}, double* S)", ["t", "z", "p", "S"])
    for k, e in enumerate(s_mat):
        f.out(f"S[{k}]", e)
    functions.append(f)

    s_c = [as_expr(e.xreplace(mapping)) for e in s_mat]
    f = _Function(f"int {p}switching_grad({tzp}, double* St, double* Sz, double* Sp)",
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

    f = _Function(f"int {p}constraint({tzp}, double* g)", ["t", "z", "p", "g"])
    for c, e in enumerate(g):
        f.out(f"g[{c}]", e)
    functions.append(f)

    f = _Function(f"int {p}kinks_arc({tzp}, const int* arc, double* K)",
                  ["t", "z", "p", "arc", "K"])
    f.pre = flag_lines
    for i, e in enumerate(k_arc):
        f.out(f"K[{i}]", e)
    functions.append(f)

    gdot = [_smooth(sp.diff(c.expr, pmp.time)
                    + sum(sp.diff(c.expr, x) * xd for x, xd in zip(pmp.states, xdot_arc, strict=True)))
            for c in pmp.path_constraints]
    f = _Function(f"int {p}constraint_rate_arc({tzp}, const int* arc, double* gd)",
                  ["t", "z", "p", "arc", "gd"])
    f.pre = flag_lines
    for c, e in enumerate(gdot):
        f.out(f"gd[{c}]", e)
    functions.append(f)

    f = _Function(f"int {p}modes({tzp}, double* M)", ["t", "z", "p", "M"])
    for k, e in enumerate(s_mat + [-e for e in g]):
        f.out(f"M[{k}]", e)
    functions.append(f)

    f = _Function(f"int {p}control({tzp}, double* u)", ["t", "z", "p", "u"])
    for k, u in enumerate(pmp.controls):
        f.out(f"u[{k}]", _smooth(pmp.control_law[u]))
    functions.append(f)

    # du*/dz (NU x NZ): the free law's gradient (the anchors' Newton in the costates).
    f = _Function(f"int {p}control_grad({tzp}, double* Uz)", ["t", "z", "p", "Uz"])
    f.zero_fill("Uz", max(nu, 1) * nz)
    for k, u in enumerate(pmp.controls):
        e = _smooth(pmp.control_law[u]).xreplace(mapping)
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
        f = _Function(f"int {name}({tzp}, double* a, double* az)", ["t", "z", "p", "a", "az"])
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

    bounds = {cs.control: (cs.lower, cs.upper) for cs in pmp.problem.control_sets
              if isinstance(cs, Box)}
    f = _Function(f"int {p}control_bounds({tzp}, double* lo, double* hi)",
                  ["t", "z", "p", "lo", "hi"])
    for k, u in enumerate(pmp.controls):
        lo, hi = bounds.get(u, (-sp.oo, sp.oo))
        f.out(f"lo[{k}]", sp.sympify(lo))
        f.out(f"hi[{k}]", sp.sympify(hi))
    functions.append(f)

    f = _Function(f"int {p}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
    f.out("H[0]", _smooth(pmp.hamiltonian))
    functions.append(f)

    f = _Function(f"int {p}cost_rate({tzp}, double* L)", ["t", "z", "p"])
    f.out("L[0]", _smooth(pmp.running_cost))
    functions.append(f)

    per_arc("cost_rate_arc", "L", lambda f, off: f.out("L[0]", l_arc.xreplace(off)))

    bc_sig = "const double* z0, const double* zf, const double* nu, double tf, const double* p"
    bc_args = ["z0", "zf", "nu", "tf", "p"]
    res = [_smooth(r) for r in bc.residuals]
    f = _Function(f"int {p}residual({bc_sig}, double* R)", bc_args)
    for i, r in enumerate(res):
        f.out(f"R[{i}]", r)
    functions.append(f)

    r_c = [r.xreplace(bc_map) for r in res]
    z0_c = [bc_map[s] for s in bc.x0 + bc.lam0]
    zf_c = [bc_map[s] for s in bc.xf + bc.lamf]
    nu_c = [bc_map[s] for s in bc.nu]
    f = _Function(f"int {p}residual_jac({bc_sig}, double* Rz0, double* Rzf, double* Rnu, "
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

    # Exact boundary arcs: per supported constraint c, the dynamics riding
    # g = 0 and the tangency conditions N = (g, ..., g^(q-1)) with their first
    # and second derivatives (for the costate jump and its Jacobian).
    x_c = z_c[:n]
    h_c = _smooth(pmp.hamiltonian).xreplace(mapping)
    f = _Function(f"int {p}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                  ["t", "z", "p", "Ht", "Hz"])
    f.zero_fill("Hz", nz)
    f.out("Ht[0]", sp.diff(h_c, t_sym))
    for j, zj in enumerate(z_c):
        f.out(f"Hz[{j}]", sp.diff(h_c, zj))
    functions.append(f)
    f = _Function(f"int {p}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
    f.zero_fill("Hp", max(np, 1))
    for j, pj in enumerate(p_c):
        f.out(f"Hp[{j}]", sp.diff(h_c, pj))
    functions.append(f)

    mset = max([1] + [len(idx) for idx, _ in pmp.boundary_sets])
    exact = []
    # Arc kernels: one per constraint with an exact arc (id c), then one per
    # set of limits ridden at once (id NC + k). Tangency is per constraint.
    riding = [(c, sc.boundary, sc) for c, sc in enumerate(pmp.path_constraints)
              if sc.boundary is not None]
    riding += [(nc + k, arc, None) for k, (_, arc) in enumerate(pmp.boundary_sets)]
    arc_ids = [c for c, _, _ in riding]
    ridden = pmp.riding
    numeric = ridden is not None
    riding_tape, riding_text = "", ""
    if numeric:
        small, riding_tape, riding_text = riding_kernels(pmp, p, _Function, mapping, rewriter)
        functions += small
    first_of_root, shared_derivatives = {}, []
    for c, arc, sc in riding:
        tag = f"{p}b{c}_"
        if not numeric:
            assert isinstance(arc, BoundaryArc), "without run-time riding every arc is derived"
            fb = [_arc_smooth(e) for e in arc.dynamics]
            fb_c = [e.xreplace(mapping) for e in fb]
            f = _Function(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
            for i, e in enumerate(fb):
                f.out(f"dz[{i}]", e)
            functions.append(f)
            f = _Function(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
            f.zero_fill("A", nz * nz)
            for i, e in enumerate(fb_c):
                for j, zj in enumerate(z_c):
                    f.out(f"A[{i * nz + j}]", sp.diff(e, zj))
            functions.append(f)
            hb_c = _arc_smooth(arc.hamiltonian).xreplace(mapping)
            f = _Function(f"int {tag}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
            f.out("H[0]", _arc_smooth(arc.hamiltonian))
            functions.append(f)
            f = _Function(f"int {tag}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                          ["t", "z", "p", "Ht", "Hz"])
            f.zero_fill("Hz", nz)
            f.out("Ht[0]", sp.diff(hb_c, t_sym))
            for j, zj in enumerate(z_c):
                f.out(f"Hz[{j}]", sp.diff(hb_c, zj))
            functions.append(f)
            f = _Function(f"int {tag}cost_rate({tzp}, double* L)", ["t", "z", "p"])
            f.out("L[0]", _arc_smooth(arc.running_cost))
            functions.append(f)
            f = _Function(f"int {tag}control({tzp}, double* u)", ["t", "z", "p", "u"])
            for k, u in enumerate(pmp.controls):
                f.out(f"u[{k}]", _arc_smooth(arc.control[u]))
            functions.append(f)
            # dF_b/dt at fixed z: the time's own part of the riding flow (a rate row's
            # t-derivative).
            f = _Function(f"int {tag}dfdt({tzp}, double* Ft)", ["t", "z", "p", "Ft"])
            f.zero_fill("Ft", nz)
            for i, e in enumerate(fb_c):
                f.out(f"Ft[{i}]", sp.diff(e, t_sym))
            functions.append(f)
            # dF_b/dp: the parameter sensitivities on the arc (Psi' = A Psi + B).
            f = _Function(f"int {tag}dfdp({tzp}, double* B)", ["t", "z", "p", "B"])
            f.zero_fill("B", nz * max(np, 1))
            for i, e in enumerate(fb_c):
                for j, pj in enumerate(p_c):
                    f.out(f"B[{i * max(np, 1) + j}]", sp.diff(e, pj))
            functions.append(f)
            mults = arc.multipliers or (arc.multiplier,)
            f = _Function(f"int {tag}multiplier({tzp}, double* mu)", ["t", "z", "p"])
            for i, m in enumerate(mults):
                f.out(f"mu[{i}]", _arc_smooth(m))
            functions.append(f)
            f = _Function(f"int {tag}multiplier_grad({tzp}, double* Mt, double* Mz)",
                          ["t", "z", "p", "Mt", "Mz"])
            f.zero_fill("Mt", mset)
            f.zero_fill("Mz", mset * nz)
            for i, m in enumerate(mults):
                m_c = _arc_smooth(m).xreplace(mapping)
                f.out(f"Mt[{i}]", sp.diff(m_c, t_sym))
                for j, zj in enumerate(z_c):
                    f.out(f"Mz[{i * nz + j}]", sp.diff(m_c, zj))
            functions.append(f)
            # The parameters' parts of H_b and the multipliers (the multi-arc dR/dp).
            f = _Function(f"int {tag}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
            f.zero_fill("Hp", max(np, 1))
            for j, pj in enumerate(p_c):
                f.out(f"Hp[{j}]", sp.diff(hb_c, pj))
            functions.append(f)
            f = _Function(f"int {tag}multiplier_pgrad({tzp}, double* Mp)", ["t", "z", "p", "Mp"])
            f.zero_fill("Mp", mset * max(np, 1))
            for i, m in enumerate(mults):
                m_c = _arc_smooth(m).xreplace(mapping)
                for j, pj in enumerate(p_c):
                    f.out(f"Mp[{i * max(np, 1) + j}]", sp.diff(m_c, pj))
            functions.append(f)
        if sc is None:
            continue
        exact.append(c)
        n_c = [_smooth(e).xreplace(mapping) for e in sc.tangency]
        f = _Function(f"int {tag}tangency({tzp}, double* N)", ["t", "z", "p", "N"])
        f.zero_fill("N", qmax)
        for i, e in enumerate(n_c):
            f.out(f"N[{i}]", e)
        functions.append(f)
        # dN/dp (QMAX x NP) and d2N/dx dp (QMAX x n x NP): the multi-arc dR/dp's rows
        # and jumps.
        np1_ = max(np, 1)
        f = _Function(f"int {tag}tangency_pgrad({tzp}, double* Np, double* Nxp)",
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
        if ridden is not None:
            root = ridden.root_of[c]
            first = first_of_root.setdefault(root, (c, n_c))
            scale = float(ridden.sign_of[c] * ridden.sign_of[first[0]])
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
                continue
        f = _Function(f"int {tag}tangency_grad({tzp}, double* Nt, double* Nx)",
                      ["t", "z", "p", "Nt", "Nx"])
        f.zero_fill("Nt", qmax)
        f.zero_fill("Nx", qmax * n)
        for i, e in enumerate(n_c):
            f.out(f"Nt[{i}]", sp.diff(e, t_sym))
            for j, xj in enumerate(x_c):
                f.out(f"Nx[{i * n + j}]", sp.diff(e, xj))
        functions.append(f)
        f = _Function(f"int {tag}tangency_hess({tzp}, double* Nxx, double* Nxt)",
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

    # Singular arcs: per bang-bang control k with a derived SingularArc, the
    # dynamics at the singular control and the junction conditions (S, S').
    singular = []
    for k_sw, arc in enumerate(pmp.singular_arcs):
        if arc is None:
            continue
        singular.append(k_sw)
        fs = [_smooth(e) for e in arc.dynamics]
        fs_c = [as_expr(e.xreplace(mapping)) for e in fs]
        tag = f"{p}s{k_sw}_"
        f = _Function(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
        for i, e in enumerate(fs):
            f.out(f"dz[{i}]", e)
        functions.append(f)
        f = _Function(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
        f.zero_fill("A", nz * nz)
        for i, e in enumerate(fs_c):
            for j, zj in enumerate(z_c):
                f.out(f"A[{i * nz + j}]", sp.diff(e, zj))
        functions.append(f)
        f = _Function(f"int {tag}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
        f.out("H[0]", _smooth(arc.hamiltonian))
        functions.append(f)
        f = _Function(f"int {tag}cost_rate({tzp}, double* L)", ["t", "z", "p"])
        f.out("L[0]", _smooth(arc.running_cost))
        functions.append(f)
        f = _Function(f"int {tag}control({tzp}, double* u)", ["t", "z", "p", "u"])
        for kk, u in enumerate(pmp.controls):
            f.out(f"u[{kk}]", _smooth(arc.law[u]))
        functions.append(f)
        f = _Function(f"int {tag}legendre({tzp}, double* LC)", ["t", "z", "p"])
        f.out("LC[0]", _smooth(arc.legendre_clebsch))
        functions.append(f)
        j_c = [_smooth(e).xreplace(mapping) for e in arc.junction]
        f = _Function(f"int {tag}junction({tzp}, double* N)", ["t", "z", "p", "N"])
        for i, e in enumerate(j_c):
            f.out(f"N[{i}]", e)
        functions.append(f)
        f = _Function(f"int {tag}junction_grad({tzp}, double* Nt, double* Nz)",
                      ["t", "z", "p", "Nt", "Nz"])
        f.zero_fill("Nt", 2)
        f.zero_fill("Nz", 2 * nz)
        for i, e in enumerate(j_c):
            f.out(f"Nt[{i}]", sp.diff(e, t_sym))
            for j, zj in enumerate(z_c):
                f.out(f"Nz[{i * nz + j}]", sp.diff(e, zj))
        functions.append(f)

    def dispatchers(
        group: str, letter: str, ids: Sequence[int], specs: Sequence[tuple[str, str, str]],
    ) -> tuple[list[str], list[str]]:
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

    common_specs = [
        ("rhs", "double* dz", "dz"), ("jac", "double* A", "A"), ("hamiltonian", "double* H", "H"),
        ("cost_rate", "double* L", "L"), ("control", "double* u", "u"),
    ]
    dispatch, dispatch_sigs = dispatchers("boundary", "b", arc_ids, [
        *common_specs,
        ("hamiltonian_grad", "double* Ht, double* Hz", "Ht, Hz"),
        ("dfdp", "double* B", "B"),
        ("dfdt", "double* Ft", "Ft"),
        ("hamiltonian_pgrad", "double* Hp", "Hp"),
        ("multiplier_pgrad", "double* Mp", "Mp"),
        ("multiplier", "double* mu", "mu"),
        ("multiplier_grad", "double* Mt, double* Mz", "Mt, Mz"),
    ])
    tang, tang_sigs = dispatchers("boundary", "b", exact, [
        ("tangency", "double* N", "N"),
        ("tangency_grad", "double* Nt, double* Nx", "Nt, Nx"),
        ("tangency_hess", "double* Nxx, double* Nxt", "Nxx, Nxt"),
        ("tangency_pgrad", "double* Np, double* Nxp", "Np, Nxp"),
    ])
    # The tangency group needs no STM right-hand sides of its own.
    dispatch += tang[:-2]
    dispatch_sigs += tang_sigs[:-2]
    more, more_sigs = dispatchers("singular", "s", singular, [
        *common_specs,
        ("legendre", "double* LC", "LC"), ("junction", "double* N", "N"),
        ("junction_grad", "double* Nt, double* Nz", "Nt, Nz"),
    ])
    dispatch += more
    dispatch_sigs += more_sigs

    body = "\n\n".join(fn.render(mapping if not fn.signature.startswith(f"int {p}residual")
                                 else bc_map, rewriter) for fn in functions)
    # The externs the printed steps call (a gravity field's, say), each defined once.
    by_graph = {}
    for fn in functions:
        for graph, steps in fn.printed:
            by_graph.setdefault(id(graph), (graph, []))[1].extend(steps)
    externs = []
    for graph, steps in by_graph.values():
        externs += [text for text in cgen.extern_sources(graph, steps) if text not in externs]
    if externs:
        body = "\n\n".join([*externs, body])
    body = "\n\n".join([riding_tape, body, riding_text]) if numeric else body
    # Held-set events on boundary arcs (riding.py); without run-time riding, stubs.
    held_sigs = [
        f"int {p}boundary_held_start(int c, double t, const double* z, const double* p, int* held)",
        f"int {p}boundary_held_fix(int c, const int* held)",
        f"int {p}boundary_held_guards(int c, double t, const double* z, const double* p, double* g)",
        f"int {p}boundary_held_flip(int c, double t, const double* z, const double* p, int k, int* held)",
    ]
    if not numeric:
        body += "\n\n" + "\n".join(
            f"{sig} {{\n    (void)c;{''.join(f' (void){a};' for a in args)}\n    return 3;\n}}\n"
            for sig, args in zip(held_sigs, (("t", "z", "p", "held"), ("held",),
                                             ("t", "z", "p", "g"), ("t", "z", "p", "k", "held")), strict=True))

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
    nphi, sparse_stm_, sparse_sigs, sparse_stm = _sparse_stm(
        p, nz, *_stm_pattern(used, s_c, flags, z_c))
    penalty_flags_ = int(penalty_flags)
    macros = {"NZ": nz, "NP": np, "NSW": nsw, "NC": nc, "NM": nm, "NK": nk, "NU": nu, "NNU": nnu, "NR": nr,
              "QMAX": qmax,
              "NSET": nset, "MSET": mset, "FREE_TF": int(free_tf), "NPHI": nphi, "SPARSE_STM": sparse_stm_,
              "PENALTY_FLAGS": penalty_flags_, "NH": nu if numeric else 0}
    guard = f"AOC_{ident.upper()}_H"
    header_lines = [
        f"/* Generated by auto-optimal-control for problem {pmp.problem.name!r}. Do not edit. */",
        f"#ifndef {guard}", f"#define {guard}", "",
    ]
    header_lines += [f"#define {p.upper()}{k} {v}" for k, v in macros.items()]
    header_lines.append("")
    for fn in functions:
        header_lines.append(fn.signature + ";")
    stm_sigs = [
        f"int {p}stm_rhs(double t, const double* y, const double* p, const int* arc, int with_p, double* dy)",
        f"int {p}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p)",
    ]
    header_lines += [s + ";" for s in (*stm_sigs, *sparse_sigs)]
    header_lines += [s + ";" for s in dispatch_sigs]
    header_lines += [s + ";" for s in held_sigs]
    header_lines += [sig + ";" for sig, _ in (*arc_kernels, *shared_derivatives)]
    header_lines += ["", f"#endif /* {guard} */", ""]
    header = "\n".join(header_lines)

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
    source = "\n".join([
        f"/* Generated by auto-optimal-control for problem {pmp.problem.name!r}. Do not edit. */",
        "#include <math.h>",
        '#include "{header}"',
        "",
        body,
        stm,
        sparse_stm,
        "\n".join(dispatch),
        "\n".join(text for _, text in (*arc_kernels, *shared_derivatives)),
    ])
    return p, header, source, macros
