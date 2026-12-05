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

import numpy as np
import sympy as sp
from sympy.printing.c import C99CodePrinter

from auto_optimal_control.functions import greater, lesser
from auto_optimal_control.pontryagin import substitute_law
from auto_optimal_control.riding import riding_kernels
from hybrid_variational_compiler import Graph, Unsupported, cgen
from hybrid_variational_compiler.symbolic import OUTLINED_PREFIX, Outlined


class _Printer(C99CodePrinter):
    """C99 printer that expands small integer and half-integer powers."""

    def _print_Pow(self, expr):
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

    def _print_BooleanTrue(self, expr):
        return "1"

    def _print_BooleanFalse(self, expr):
        return "0"


_PRINTER = _Printer()


def _c(expr):
    return _PRINTER.doprint(expr)


def c_identifier(name):
    """A C identifier derived from ``name``."""
    ident = re.sub(r"\W", "_", name or "problem")
    if not ident or ident[0].isdigit():
        ident = "p_" + ident
    return ident


def _abs(a):
    return sp.Piecewise((a, a >= 0), (-a, True))


def _arc_smooth(expr):
    """:func:`_smooth` for boundary-arc kernels: Abs as Piecewise, and Min/Max as the
    unevaluated :mod:`~auto_optimal_control.functions` (clipped riding controls
    are built with those already; see there for why).
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = expr.replace(sp.Abs, _abs)
    if expr.has(sp.Min, sp.Max):
        expr = expr.replace(sp.Min, lesser).replace(sp.Max, greater)
    return expr


def _smooth(expr):
    """Min/Max (saturated controls) and Abs as Piecewise, so they differentiate and print.

    SymPy differentiates ``Abs`` through ``re``/``im`` unless it can prove the
    argument real; as a Piecewise its derivative is the plain ``sign(a) a'``.
    """
    expr = sp.sympify(expr)
    if expr.has(sp.Abs):
        expr = expr.replace(sp.Abs, _abs)
    if expr.has(sp.Min, sp.Max):
        expr = expr.rewrite(sp.Piecewise)
    return expr


_TZP = [("double", "t"), ("const double*", "z"), ("const double*", "p")]


class _Function:
    """One generated C function: outputs computed through common subexpressions."""

    def __init__(self, signature, args, mapping=None):
        self.signature = signature
        self.args = args
        self.pre = []
        self.zero = []
        self.outputs = []
        self.mapping = mapping
        self.helpers = []
        self.post = []
        self.graph = None          # outputs that are steps of a graph: see out_step
        self.steps = []
        self.printed = []          # (graph, steps) printed, for the externs they call

    def zero_fill(self, array, size):
        if size:
            self.zero.append(f"    for (int i_ = 0; i_ < {size}; ++i_) {array}[i_] = 0.0;")

    def out(self, lhs, expr):
        self.outputs.append((lhs, expr))

    def out_step(self, lhs, step):
        """Assign step ``step`` of ``self.graph`` (an :class:`_ArcGraph`) to ``lhs``."""
        self.steps.append((lhs, step))

    def render(self, mapping):
        mapping = self.mapping or mapping
        lines = [self.signature + " {"]
        lines += [f"    (void){a};" for a in self.args]
        lines += self.pre
        lines += self.zero
        keep = [(lhs, e.xreplace(mapping)) for lhs, e in self.outputs]
        keep = [(lhs, e) for lhs, e in keep if not (self.zero and e == 0)]
        if keep:
            repl, reduced = sp.cse([e for _, e in keep], symbols=sp.numbered_symbols("cse"))
            lines += self._outlined_lines([e for _, e in repl] + list(reduced))
            for s, e in repl:
                lines.append(f"    const double {s} = {_c(e)};")
            for (lhs, _), e in zip(keep, reduced):
                lines.append(f"    {lhs} = {_c(e)};")
        if self.steps:
            lines += self._step_lines()
        lines += self.post
        lines.append("    return 0;")
        lines.append("}")
        return "\n".join(self.helpers + ["\n".join(lines)])

    def _step_lines(self):
        """Statements computing the outputs given as graph steps."""
        arc = self.graph
        zero = arc.graph.zero
        keep = [(lhs, k) for lhs, k in self.steps if not (self.zero and k == zero)]
        if not keep:
            return []
        prefix = "g_" + re.sub(r"\W", "_", self.signature.split("(")[0].split()[-1])
        helpers, body, operand = cgen.block(arc.graph, [k for _, k in keep], arc.names,
                                            prefix, arc.c_params)
        self.printed.append((arc.graph, [k for _, k in keep]))
        self.helpers += helpers
        return body + [f"    {lhs} = {operand(k)};" for lhs, k in keep]

    def _outlined_lines(self, exprs):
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
            names.update(zip(tape.input_names(int(node.args[0])), map(str, node.args[1:])))
        # a boundary function (its arguments tf and zf) calls the steps' helpers with t and z
        # even when no step reads them: a start's own steps read only the parameters
        boundary = "zf" in self.args
        if boundary:
            names = {name: "t" if text == "tf" else text.replace("zf[", "z[")
                     for name, text in names.items()}
        steps = sorted({int(node.args[0]) for node in nodes})
        prefix = "h_" + re.sub(r"\W", "_", self.signature.split("(")[0].split()[-1])
        helpers, body, operand = cgen.block(tape, steps, names, prefix, _TZP)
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

    c_params = _TZP + [("const int*", "arc")]

    def __init__(self, pmp, flags):
        laws = _arc_laws(pmp, flags)
        penalties = _arc_penalties(pmp, flags)
        H = pmp.hamiltonian_full - pmp.penalty
        exprs = [H, *laws, *pmp.problem.dynamics, *(c.expr for _, c in penalties),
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
        F = [g.from_sympy(f) for f in pmp.problem.dynamics]
        F += [g.neg(d) for d in g.gradient(g.from_sympy(H), states)]
        for flag, c in penalties:
            gq = g.from_sympy(c.expr)
            w = g.mul(g.from_sympy(flag * c.penalty), gq)
            F[n:] = [g.sub(e, g.mul(w, d)) for e, d in zip(F[n:], g.gradient(gq, states))]
        self.F = g.substitute(F, {u.name: g.from_sympy(law)
                                  for u, law in zip(pmp.control_law, laws)})
        for k in self.F:
            if not set(g.input_names(k)) <= self.names.keys():
                raise Unsupported(f"F depends on {set(g.input_names(k)) - self.names.keys()}")
        self.time, self.z = pmp.time.name, [s.name for s in pmp.z]
        self.params = [s.name for s in pmp.params]
        self._free = {}
        self._cache = {}

    def uses(self, k, name):
        """Whether ``F[k]`` depends on input ``name``."""
        return self.graph.depends_on(self.F[k], name)

    def outputs(self, off):
        """``F``'s steps with the flags in ``off`` (symbols) set to zero."""
        key = frozenset(s.name for s in off)
        if key not in self._free:
            zero = {name: self.graph.zero for name in key}
            self._free[key] = self.graph.substitute(self.F, zero) if zero else self.F
        return self._free[key]

    def jacobian(self, off, wrt):
        """``dF/dz``, ``dF/dp`` or ``dF/dt`` (``wrt``: ``"z"``, ``"p"``, ``"t"``) as rows of steps."""
        key = (frozenset(s.name for s in off), wrt)
        if key not in self._cache:
            F = self.outputs(off)
            if wrt == "t":
                self._cache[key] = [[self.graph.diff(e, self.time)] for e in F]
            else:
                names = self.z if wrt == "z" else self.params
                self._cache[key] = self.graph.jacobian(F, names)
        return self._cache[key]


def _arc_penalties(pmp, flags):
    """``(flag, constraint)`` for each path constraint with a penalty."""
    nsw = len(pmp.switching_functions)
    return [(flag, c) for c, flag in zip(pmp.path_constraints, flags[nsw:])
            if c.penalty is not None]


def _arc_dynamics(pmp, flags):
    """State rates and running cost with each mode fixed by a 0/1 flag.

    On an arc, bang-bang control k equals ``flag_k * upper + (1 - flag_k) *
    lower``, a smooth expression, so derivatives with respect to parameters in
    the bounds come out right. Path constraint c's penalty is
    ``flag_{NSW + c} * w / 2 * g**2``. The costate rates are
    :func:`_arc_costate_rates`, or :class:`_ArcGraph`'s.
    """
    law = {u: _smooth(e) for u, e in zip(pmp.control_law, _arc_laws(pmp, flags))}
    xdot = [substitute_law(f, law) for f in pmp.problem.dynamics]
    cost = substitute_law(pmp.problem.running_cost, law) + pmp.barrier
    for flag, c in _arc_penalties(pmp, flags):
        cost += flag * c.penalty / 2 * c.expr ** 2
    return [_smooth(e) for e in xdot], _smooth(cost)


def _arc_costate_rates(pmp, flags):
    """``-dH/dx`` at the arc's laws, in SymPy (where :class:`_ArcGraph` cannot record ``H``)."""
    law = {u: _smooth(e) for u, e in zip(pmp.control_law, _arc_laws(pmp, flags))}
    H = pmp.hamiltonian_full - pmp.penalty      # the penalty is added per arc below
    lamdot = [-substitute_law(sp.diff(H, x), law) for x in pmp.states]
    for flag, c in _arc_penalties(pmp, flags):
        lamdot = [e - flag * c.penalty * c.expr * sp.diff(c.expr, x)
                  for e, x in zip(lamdot, pmp.states)]
    return [_smooth(e) for e in lamdot]


def _kinks(laws):
    """Where a clipped law switches branch: ``a - b`` for each ``Min(a, b)`` or ``Max(a, b)``."""
    out, seen = [], set()
    for law in laws:
        for node in sorted(sp.sympify(law).atoms(sp.Min, sp.Max), key=sp.default_sort_key):
            args = node.args
            for i in range(len(args)):
                for j in range(i + 1, len(args)):
                    guard = _smooth(args[i] - args[j])
                    # One guard for a corner, up to sign. Two that only simplify to the same
                    # thing would cost an extra guard; simplifying every pair costs far more.
                    key = sp.expand(guard)
                    if guard.free_symbols and key not in seen:
                        seen |= {key, -key}
                        out.append(guard)
    return out


def _stm_pattern(F, S, flags, z):
    """What ``Phi`` can hold on the fixed arcs of ``propagate``.

    ``F`` is the symbols each ``F[i]`` involves.
    ``(depends, reach)``, both ``NZ x NZ``: ``depends[i, k]`` when ``F[i]`` involves ``z[k]``,
    and ``reach[i, j]`` when ``z[i]`` can respond to its start ``z[j]``: by the flow, or by the
    jump at switch ``k``, which adds ``dF @ grad S_k`` to ``Phi`` wherever ``F`` holds flag ``k``.
    ``F`` has the path constraints' penalties off: on, they would tie everything together.
    """
    index = {s: i for i, s in enumerate(z)}
    n = len(z)
    depends = np.zeros((n, n), dtype=bool)
    for i, used in enumerate(F):
        depends[i, [index[s] for s in used if s in index]] = True
    edges = depends | np.eye(n, dtype=bool)
    for flag, e in zip(flags, S):
        rows = [i for i, used in enumerate(F) if flag in used]
        edges[np.ix_(rows, [index[s] for s in e.free_symbols if s in index])] = True
    reach = edges
    while True:
        wider = (reach.astype(int) @ reach.astype(int)) > 0
        if (wider == reach).all():
            return depends, reach
        reach = wider


def _sparse_stm(P, NZ, depends, reach):
    """``Phi`` as a list of the entries it can hold. FNI steps a flat vector, so it need not know.

    All of a step's work, its stages and its error, scales with the length of that vector, and
    on a free arc of a large problem most of ``Phi`` is zero for good. A jump goes through the
    dense code: jumps are rare.
    """
    NPHI = int(reach.sum())
    sig = (f"int {P}stm_sparse_rhs(double t, const double* y, const double* p, const int* arc, "
           "double* dy)",
           f"int {P}stm_sparse_jump(int k, double t, double* y, const double* p, const int* arc)",
           f"void {P}stm_indices(int* out)")
    if NPHI > NZ * NZ // 2:                    # not worth an indirection per entry
        return NZ * NZ, 0, sig, f"""
{sig[0]} {{ return {P}stm_rhs(t, y, p, arc, 0, dy); }}
{sig[1]} {{ return {P}stm_jump(k, t, y, p, arc, 0); }}
{sig[2]} {{ for (int i = 0; i < {NZ * NZ}; ++i) out[i] = i; }}
"""
    position = {(int(i), int(j)): s for s, (i, j) in enumerate(zip(*np.nonzero(reach)))}
    index, ptr, a, b = [], [0], [], []
    for (i, j), _ in position.items():
        index.append(i * NZ + j)
        for k in np.nonzero(depends[i])[0]:
            if (int(k), j) in position:
                a.append(i * NZ + int(k))
                b.append(position[int(k), j])
        ptr.append(len(a))
    table = lambda name, values: (f"static const int {P}stm_{name}[{max(len(values), 1)}] = "
                                  f"{{{', '.join(map(str, values or [0]))}}};")
    return NPHI, 1, sig, f"""
{table("index", index)}
{table("ptr", ptr)}
{table("a", a)}
{table("b", b)}

{sig[0]} {{
    double A[{NZ * NZ}];
    const double* phi = y + {NZ};
    double* dphi = dy + {NZ};
    int rc = {P}rhs_arc(t, y, p, arc, dy);
    if (rc) return rc;
    rc = {P}jac_arc(t, y, p, arc, A);
    if (rc) return rc;
    for (int s = 0; s < {NPHI}; ++s) {{
        double v = 0.0;
        for (int e = {P}stm_ptr[s]; e < {P}stm_ptr[s + 1]; ++e) v += A[{P}stm_a[e]] * phi[{P}stm_b[e]];
        dphi[s] = v;
    }}
    return 0;
}}

{sig[1]} {{
    double full[{NZ + NZ * NZ}] = {{0.0}};
    for (int i = 0; i < {NZ}; ++i) full[i] = y[i];
    for (int s = 0; s < {NPHI}; ++s) full[{NZ} + {P}stm_index[s]] = y[{NZ} + s];
    int rc = {P}stm_jump(k, t, full, p, arc, 0);
    for (int s = 0; s < {NPHI}; ++s) y[{NZ} + s] = full[{NZ} + {P}stm_index[s]];
    return rc;
}}

{sig[2]} {{ for (int s = 0; s < {NPHI}; ++s) out[s] = {P}stm_index[s]; }}
"""


def _arc_laws(pmp, flags):
    """The control laws on an arc, bang-bang controls fixed by their flags (Min/Max kept).

    Other laws may contain a bang-bang law; it is replaced there too."""
    nsw = len(pmp.switching_functions)
    bang = {sw.control: flag * sw.upper + (1 - flag) * sw.lower
            for sw, flag in zip(pmp.switching_functions, flags[:nsw])}
    on_arc = {pmp.control_law[u]: value for u, value in bang.items()}
    return [bang[u] if u in bang else e.xreplace(on_arc) for u, e in pmp.control_law.items()]


def generate_c(pmp, name=None):
    """Return ``(prefix, header, source)`` C99 text for ``pmp``."""
    ident = c_identifier(name or pmp.problem.name)
    P = f"aoc_{ident}_"
    n = len(pmp.states)
    NZ, NP = 2 * n, len(pmp.params)
    NSW, NU = len(pmp.switching_functions), len(pmp.controls)
    NC = len(pmp.path_constraints)
    NM = NSW + NC
    QMAX = 3                       # the highest constraint order with exact arcs
    bc = pmp.boundary
    NNU, NR = len(bc.nu), len(bc.residuals)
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
        bc_map[bc.tf] = sp.Symbol("tf")

    flags = [sp.Symbol(f"on{k}") for k in range(NM)]
    flag_lines = [line for k in range(NM) for line in
                  (f"    const double on{k} = arc[{k}] ? 1.0 : 0.0;", f"    (void)on{k};")]

    F = [_smooth(e) for e in pmp.dynamics]
    xdot_arc, L_arc = _arc_dynamics(pmp, flags)
    # F on an arc and its derivatives on a graph (see _ArcGraph); in SymPy where a graph
    # cannot record the problem.
    try:
        arc_graph = _ArcGraph(pmp, flags)
        F_arc = None
    except Unsupported:
        arc_graph = None
        F_arc = xdot_arc + _arc_costate_rates(pmp, flags)
    # the clipped laws' corners, then the problem's own (its dynamics' kinks and jumps)
    K_arc = _kinks(_arc_laws(pmp, flags)) + list(pmp.problem.kinks)
    NK = len(K_arc)
    z_c = [mapping[s] for s in pmp.z]
    p_c = [mapping[s] for s in pmp.params]
    S = [_smooth(sw.expr) for sw in pmp.switching_functions]
    G = [_smooth(c.expr) for c in pmp.path_constraints]

    tzp = "double t, const double* z, const double* p"
    functions = []

    f = _Function(f"int {P}rhs({tzp}, double* dz)", ["t", "z", "p"])
    for i, e in enumerate(F):
        f.out(f"dz[{i}]", e)
    functions.append(f)

    # A path constraint's penalty is ``flag * w * g * dg``: its whole tape, Hessian and all, for
    # a flag that is usually zero. So each arc kernel comes in two, chosen by the flags.
    no_penalty = {flag: sp.Integer(0) for flag in flags[NSW:]}
    if arc_graph is not None:
        penalty_flags = any(arc_graph.uses(i, flag.name) for flag in flags[NSW:]
                            for i in range(NZ))
    else:
        penalty_flags = any(flag in e.free_symbols for flag in flags[NSW:] for e in F_arc)
    penalty_guard = " || ".join(f"arc[{NSW + c}]" for c in range(NC))
    arc_kernels = []

    def per_arc(name, out, write):
        """``int {P}{name}(t, z, p, arc, out)``, without a penalty's work when its flag is off."""
        def emit(function, off):
            f = _Function(f"int {P}{function}({tzp}, const int* arc, double* {out})",
                          ["t", "z", "p", "arc"])
            f.pre = flag_lines
            write(f, off)
            functions.append(f)
        if not penalty_flags:
            emit(name, {})
            return
        emit(name + "_penalized", {})
        emit(name + "_free", no_penalty)
        sig = f"int {P}{name}({tzp}, const int* arc, double* {out})"
        arc_kernels.append((sig, f"{sig} {{\n    return ({penalty_guard}) ? "
                                 f"{P}{name}_penalized(t, z, p, arc, {out}) : "
                                 f"{P}{name}_free(t, z, p, arc, {out});\n}}\n"))

    def write_rhs(f, off):
        if arc_graph is not None:
            f.graph = arc_graph
            for i, k in enumerate(arc_graph.outputs(off)):
                f.out_step(f"dz[{i}]", k)
            return
        for i, e in enumerate(F_arc):
            f.out(f"dz[{i}]", e.xreplace(off))

    def write_derivative(array, wrt, symbols, width):
        def write(f, off):
            f.zero_fill(array, NZ * width)
            if arc_graph is not None:
                f.graph = arc_graph
                for i, row in enumerate(arc_graph.jacobian(off, wrt)):
                    for j, k in enumerate(row):
                        f.out_step(f"{array}[{i * width + j}]", k)
                return
            for i, e in enumerate(F_arc_c):
                for j, s in enumerate(symbols):
                    f.out(f"{array}[{i * width + j}]", sp.diff(e.xreplace(off), s))
        return write

    write_jac = write_derivative("A", "z", z_c, NZ)
    write_dfdp = write_derivative("B", "p", p_c, NP)
    write_dfdt = write_derivative("Ft", "t", [t_sym], 1)

    F_arc_c = None if F_arc is None else [e.xreplace(mapping) for e in F_arc]
    per_arc("rhs_arc", "dz", write_rhs)
    per_arc("jac_arc", "A", write_jac)
    per_arc("dfdp_arc", "B", write_dfdp)
    per_arc("dfdt_arc", "Ft", write_dfdt)

    f = _Function(f"int {P}switching({tzp}, double* S)", ["t", "z", "p", "S"])
    for k, e in enumerate(S):
        f.out(f"S[{k}]", e)
    functions.append(f)

    S_c = [e.xreplace(mapping) for e in S]
    f = _Function(f"int {P}switching_grad({tzp}, double* St, double* Sz, double* Sp)",
                  ["t", "z", "p", "St", "Sz", "Sp"])
    f.zero_fill("St", NSW)
    f.zero_fill("Sz", NSW * NZ)
    f.zero_fill("Sp", NSW * NP)
    for k, e in enumerate(S_c):
        f.out(f"St[{k}]", sp.diff(e, t_sym))
        for j, zj in enumerate(z_c):
            f.out(f"Sz[{k * NZ + j}]", sp.diff(e, zj))
        for j, pj in enumerate(p_c):
            f.out(f"Sp[{k * NP + j}]", sp.diff(e, pj))
    functions.append(f)

    f = _Function(f"int {P}constraint({tzp}, double* g)", ["t", "z", "p", "g"])
    for c, e in enumerate(G):
        f.out(f"g[{c}]", e)
    functions.append(f)

    f = _Function(f"int {P}kinks_arc({tzp}, const int* arc, double* K)",
                  ["t", "z", "p", "arc", "K"])
    f.pre = flag_lines
    for i, e in enumerate(K_arc):
        f.out(f"K[{i}]", e)
    functions.append(f)

    Gdot = [_smooth(sp.diff(c.expr, pmp.time)
                    + sum(sp.diff(c.expr, x) * xd for x, xd in zip(pmp.states, xdot_arc)))
            for c in pmp.path_constraints]
    f = _Function(f"int {P}constraint_rate_arc({tzp}, const int* arc, double* gd)",
                  ["t", "z", "p", "arc", "gd"])
    f.pre = flag_lines
    for c, e in enumerate(Gdot):
        f.out(f"gd[{c}]", e)
    functions.append(f)

    f = _Function(f"int {P}modes({tzp}, double* M)", ["t", "z", "p", "M"])
    for k, e in enumerate(S + [-e for e in G]):
        f.out(f"M[{k}]", e)
    functions.append(f)

    f = _Function(f"int {P}control({tzp}, double* u)", ["t", "z", "p", "u"])
    for k, u in enumerate(pmp.controls):
        f.out(f"u[{k}]", _smooth(pmp.control_law[u]))
    functions.append(f)

    # du*/dz (NU x NZ): the free law's gradient (the anchors' Newton in the costates).
    f = _Function(f"int {P}control_grad({tzp}, double* Uz)", ["t", "z", "p", "Uz"])
    f.zero_fill("Uz", max(NU, 1) * NZ)
    for k, u in enumerate(pmp.controls):
        e = _smooth(pmp.control_law[u]).xreplace(mapping)
        for j, zj in enumerate(z_c):
            f.out(f"Uz[{k * NZ + j}]", sp.diff(e, zj))
    functions.append(f)

    # d2g/dt2 along the free flow and its z-gradient, per limit (the anchors' peak): the
    # free flow applied twice, symbolically. Generated where the flow is small; a large
    # problem (whose law has the inverse of a mass matrix in it) gets the error code 3.
    F_free = [e.xreplace(mapping) for e in F]
    small_flow = all(sp.count_ops(e) <= 400 for e in F_free)

    def along(e):
        return sp.diff(e, t_sym) + sum(sp.diff(e, zj) * Fj for zj, Fj in zip(z_c, F_free))

    accel_cases = []
    for c_i, g_e in enumerate(G):
        name = f"{P}g{c_i}_accel"
        f = _Function(f"int {name}({tzp}, double* a, double* az)", ["t", "z", "p", "a", "az"])
        f.zero_fill("az", NZ)
        if small_flow:
            gdd = along(along(g_e.xreplace(mapping)))
            f.out("a[0]", gdd)
            for j, zj in enumerate(z_c):
                f.out(f"az[{j}]", sp.diff(gdd, zj))
            functions.append(f)
            accel_cases.append(f"    case {c_i}: return {name}(t, z, p, a, az);\n")
    sig = f"int {P}constraint_accel(int c, {tzp}, double* a, double* az)"
    arc_kernels.append((sig, f"{sig} {{\n    (void)t; (void)z; (void)p; (void)a; (void)az;\n"
                             f"    switch (c) {{\n{''.join(accel_cases)}    default: return 3;\n    }}\n}}\n"))

    bounds = {cs.control: (cs.lower, cs.upper) for cs in pmp.problem.control_sets
              if hasattr(cs, "lower")}
    f = _Function(f"int {P}control_bounds({tzp}, double* lo, double* hi)",
                  ["t", "z", "p", "lo", "hi"])
    for k, u in enumerate(pmp.controls):
        lo, hi = bounds.get(u, (-sp.oo, sp.oo))
        f.out(f"lo[{k}]", sp.sympify(lo))
        f.out(f"hi[{k}]", sp.sympify(hi))
    functions.append(f)

    f = _Function(f"int {P}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
    f.out("H[0]", _smooth(pmp.hamiltonian))
    functions.append(f)

    f = _Function(f"int {P}cost_rate({tzp}, double* L)", ["t", "z", "p"])
    f.out("L[0]", _smooth(pmp.running_cost))
    functions.append(f)

    per_arc("cost_rate_arc", "L", lambda f, off: f.out("L[0]", L_arc.xreplace(off)))

    bc_sig = "const double* z0, const double* zf, const double* nu, double tf, const double* p"
    bc_args = ["z0", "zf", "nu", "tf", "p"]
    R = [_smooth(r) for r in bc.residuals]
    f = _Function(f"int {P}residual({bc_sig}, double* R)", bc_args)
    for i, r in enumerate(R):
        f.out(f"R[{i}]", r)
    functions.append(f)

    R_c = [r.xreplace(bc_map) for r in R]
    z0_c = [bc_map[s] for s in bc.x0 + bc.lam0]
    zf_c = [bc_map[s] for s in bc.xf + bc.lamf]
    nu_c = [bc_map[s] for s in bc.nu]
    f = _Function(f"int {P}residual_jac({bc_sig}, double* Rz0, double* Rzf, double* Rnu, "
                  "double* Rtf, double* Rp)", bc_args + ["Rz0", "Rzf", "Rnu", "Rtf", "Rp"])
    f.zero_fill("Rz0", NR * NZ)
    f.zero_fill("Rzf", NR * NZ)
    f.zero_fill("Rnu", NR * NNU)
    f.zero_fill("Rtf", NR)
    f.zero_fill("Rp", NR * NP)
    for i, r in enumerate(R_c):
        for j, s in enumerate(z0_c):
            f.out(f"Rz0[{i * NZ + j}]", sp.diff(r, s))
        for j, s in enumerate(zf_c):
            f.out(f"Rzf[{i * NZ + j}]", sp.diff(r, s))
        for j, s in enumerate(nu_c):
            f.out(f"Rnu[{i * NNU + j}]", sp.diff(r, s))
        if free_tf:
            f.out(f"Rtf[{i}]", sp.diff(r, sp.Symbol("tf")))
        for j, s in enumerate(p_c):
            f.out(f"Rp[{i * NP + j}]", sp.diff(r, s))
    functions.append(f)

    # Exact boundary arcs: per supported constraint c, the dynamics riding
    # g = 0 and the tangency conditions N = (g, ..., g^(q-1)) with their first
    # and second derivatives (for the costate jump and its Jacobian).
    x_c = z_c[:n]
    H_c = _smooth(pmp.hamiltonian).xreplace(mapping)
    f = _Function(f"int {P}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                  ["t", "z", "p", "Ht", "Hz"])
    f.zero_fill("Hz", NZ)
    f.out("Ht[0]", sp.diff(H_c, t_sym))
    for j, zj in enumerate(z_c):
        f.out(f"Hz[{j}]", sp.diff(H_c, zj))
    functions.append(f)
    f = _Function(f"int {P}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
    f.zero_fill("Hp", max(NP, 1))
    for j, pj in enumerate(p_c):
        f.out(f"Hp[{j}]", sp.diff(H_c, pj))
    functions.append(f)

    MSET = max([1] + [len(idx) for idx, _ in pmp.boundary_sets])
    exact = []
    # Arc kernels: one per constraint with an exact arc (id c), then one per
    # set of limits ridden at once (id NC + k). Tangency is per constraint.
    riding = [(c, sc.boundary, sc) for c, sc in enumerate(pmp.path_constraints)
              if sc.boundary is not None]
    riding += [(NC + k, arc, None) for k, (_, arc) in enumerate(pmp.boundary_sets)]
    arc_ids = [c for c, _, _ in riding]
    numeric = pmp.riding is not None
    riding_tape, riding_text = "", ""
    if numeric:
        small, riding_tape, riding_text = riding_kernels(pmp, P, _Function, mapping)
        functions += small
    first_of_root, shared_derivatives = {}, []
    for c, arc, sc in riding:
        tag = f"{P}b{c}_"
        if not numeric:
            Fb = [_arc_smooth(e) for e in arc.dynamics]
            Fb_c = [e.xreplace(mapping) for e in Fb]
            f = _Function(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
            for i, e in enumerate(Fb):
                f.out(f"dz[{i}]", e)
            functions.append(f)
            f = _Function(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
            f.zero_fill("A", NZ * NZ)
            for i, e in enumerate(Fb_c):
                for j, zj in enumerate(z_c):
                    f.out(f"A[{i * NZ + j}]", sp.diff(e, zj))
            functions.append(f)
            Hb_c = _arc_smooth(arc.hamiltonian).xreplace(mapping)
            f = _Function(f"int {tag}hamiltonian({tzp}, double* H)", ["t", "z", "p"])
            f.out("H[0]", _arc_smooth(arc.hamiltonian))
            functions.append(f)
            f = _Function(f"int {tag}hamiltonian_grad({tzp}, double* Ht, double* Hz)",
                          ["t", "z", "p", "Ht", "Hz"])
            f.zero_fill("Hz", NZ)
            f.out("Ht[0]", sp.diff(Hb_c, t_sym))
            for j, zj in enumerate(z_c):
                f.out(f"Hz[{j}]", sp.diff(Hb_c, zj))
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
            f.zero_fill("Ft", NZ)
            for i, e in enumerate(Fb_c):
                f.out(f"Ft[{i}]", sp.diff(e, t_sym))
            functions.append(f)
            # dF_b/dp: the parameter sensitivities on the arc (Psi' = A Psi + B).
            f = _Function(f"int {tag}dfdp({tzp}, double* B)", ["t", "z", "p", "B"])
            f.zero_fill("B", NZ * max(NP, 1))
            for i, e in enumerate(Fb_c):
                for j, pj in enumerate(p_c):
                    f.out(f"B[{i * max(NP, 1) + j}]", sp.diff(e, pj))
            functions.append(f)
            mults = arc.multipliers or (arc.multiplier,)
            f = _Function(f"int {tag}multiplier({tzp}, double* mu)", ["t", "z", "p"])
            for i, m in enumerate(mults):
                f.out(f"mu[{i}]", _arc_smooth(m))
            functions.append(f)
            f = _Function(f"int {tag}multiplier_grad({tzp}, double* Mt, double* Mz)",
                          ["t", "z", "p", "Mt", "Mz"])
            f.zero_fill("Mt", MSET)
            f.zero_fill("Mz", MSET * NZ)
            for i, m in enumerate(mults):
                m_c = _arc_smooth(m).xreplace(mapping)
                f.out(f"Mt[{i}]", sp.diff(m_c, t_sym))
                for j, zj in enumerate(z_c):
                    f.out(f"Mz[{i * NZ + j}]", sp.diff(m_c, zj))
            functions.append(f)
            # The parameters' parts of H_b and the multipliers (the multi-arc dR/dp).
            f = _Function(f"int {tag}hamiltonian_pgrad({tzp}, double* Hp)", ["t", "z", "p", "Hp"])
            f.zero_fill("Hp", max(NP, 1))
            for j, pj in enumerate(p_c):
                f.out(f"Hp[{j}]", sp.diff(Hb_c, pj))
            functions.append(f)
            f = _Function(f"int {tag}multiplier_pgrad({tzp}, double* Mp)", ["t", "z", "p", "Mp"])
            f.zero_fill("Mp", MSET * max(NP, 1))
            for i, m in enumerate(mults):
                m_c = _arc_smooth(m).xreplace(mapping)
                for j, pj in enumerate(p_c):
                    f.out(f"Mp[{i * max(NP, 1) + j}]", sp.diff(m_c, pj))
            functions.append(f)
        if sc is None:
            continue
        exact.append(c)
        N_c = [_smooth(e).xreplace(mapping) for e in sc.tangency]
        f = _Function(f"int {tag}tangency({tzp}, double* N)", ["t", "z", "p", "N"])
        f.zero_fill("N", QMAX)
        for i, e in enumerate(N_c):
            f.out(f"N[{i}]", e)
        functions.append(f)
        # dN/dp (QMAX x NP) and d2N/dx dp (QMAX x n x NP): the multi-arc dR/dp's rows
        # and jumps.
        NP1_ = max(NP, 1)
        f = _Function(f"int {tag}tangency_pgrad({tzp}, double* Np, double* Nxp)",
                      ["t", "z", "p", "Np", "Nxp"])
        f.zero_fill("Np", QMAX * NP1_)
        f.zero_fill("Nxp", QMAX * n * NP1_)
        for i, e in enumerate(N_c):
            for jp, pj in enumerate(p_c):
                f.out(f"Np[{i * NP1_ + jp}]", sp.diff(e, pj))
                for j, xj in enumerate(x_c):
                    f.out(f"Nxp[{(i * n + j) * NP1_ + jp}]", sp.diff(e, xj, pj))
        functions.append(f)
        # The two limits on one tape step differ by a sign and terms free of the state: the
        # later one scales the derivatives of the first, the largest kernels of the system.
        if numeric:
            root = pmp.riding.root_of[c]
            first = first_of_root.setdefault(root, (c, N_c))
            scale = float(pmp.riding.sign_of[c] * pmp.riding.sign_of[first[0]])
            if first[0] != c and len(first[1]) == len(N_c) and not any(
                    (e - scale * o).free_symbols & {t_sym, *x_c} for e, o in zip(N_c, first[1])):
                base = f"{P}b{first[0]}_"
                for name, sizes in (("tangency_grad", (("Nt", QMAX), ("Nx", QMAX * n))),
                                    ("tangency_hess", (("Nxx", QMAX * n * n), ("Nxt", QMAX * n)))):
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
        f.zero_fill("Nt", QMAX)
        f.zero_fill("Nx", QMAX * n)
        for i, e in enumerate(N_c):
            f.out(f"Nt[{i}]", sp.diff(e, t_sym))
            for j, xj in enumerate(x_c):
                f.out(f"Nx[{i * n + j}]", sp.diff(e, xj))
        functions.append(f)
        f = _Function(f"int {tag}tangency_hess({tzp}, double* Nxx, double* Nxt)",
                      ["t", "z", "p", "Nxx", "Nxt"])
        f.zero_fill("Nxx", QMAX * n * n)
        f.zero_fill("Nxt", QMAX * n)
        for i, e in enumerate(N_c):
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
        Fs = [_smooth(e) for e in arc.dynamics]
        Fs_c = [e.xreplace(mapping) for e in Fs]
        tag = f"{P}s{k_sw}_"
        f = _Function(f"int {tag}rhs({tzp}, double* dz)", ["t", "z", "p"])
        for i, e in enumerate(Fs):
            f.out(f"dz[{i}]", e)
        functions.append(f)
        f = _Function(f"int {tag}jac({tzp}, double* A)", ["t", "z", "p", "A"])
        f.zero_fill("A", NZ * NZ)
        for i, e in enumerate(Fs_c):
            for j, zj in enumerate(z_c):
                f.out(f"A[{i * NZ + j}]", sp.diff(e, zj))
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
        J_c = [_smooth(e).xreplace(mapping) for e in arc.junction]
        f = _Function(f"int {tag}junction({tzp}, double* N)", ["t", "z", "p", "N"])
        for i, e in enumerate(J_c):
            f.out(f"N[{i}]", e)
        functions.append(f)
        f = _Function(f"int {tag}junction_grad({tzp}, double* Nt, double* Nz)",
                      ["t", "z", "p", "Nt", "Nz"])
        f.zero_fill("Nt", 2)
        f.zero_fill("Nz", 2 * NZ)
        for i, e in enumerate(J_c):
            f.out(f"Nt[{i}]", sp.diff(e, t_sym))
            for j, zj in enumerate(z_c):
                f.out(f"Nz[{i * NZ + j}]", sp.diff(e, zj))
        functions.append(f)

    def dispatchers(group, letter, ids, specs):
        out, sigs = [], []
        for name, outs, out_args in specs:
            sig = f"int {P}{group}_{name}(int c, {tzp}, {outs})"
            sigs.append(sig)
            if numeric and group == "boundary" and not name.startswith("tangency"):
                out.append(f"{sig} {{\n    return {P}riding_{name}(c, t, z, p, {out_args});\n}}\n")
                continue
            cases = "".join(f"    case {c}: return {P}{letter}{c}_{name}(t, z, p, {out_args});\n"
                            for c in ids)
            voids = "".join(f" (void){a.strip()};" for a in out_args.split(","))
            out.append(f"{sig} {{\n    (void)t; (void)z; (void)p;{voids}\n"
                       f"    switch (c) {{\n{cases}    default: return 3;\n    }}\n}}\n")
        stm_sig = (f"int {P}{group}_stm_rhs(int c, double t, const double* y, const double* p, "
                   "double* dy)")
        sigs.append(stm_sig)
        if numeric and group == "boundary":
            # One riding solve for both (the riding problem is the costly part).
            fused = (f"    int rc = {P}riding_rhs_jac(c, t, y, p, dy, A);\n"
                     "    if (rc) return rc;")
        else:
            fused = (f"    int rc = {P}{group}_rhs(c, t, y, p, dy);\n    if (rc) return rc;\n"
                     f"    rc = {P}{group}_jac(c, t, y, p, A);\n    if (rc) return rc;")
        out.append(f"""{stm_sig} {{
    double A[{NZ * NZ}];
    const double* Phi = y + {NZ};
    double* dPhi = dy + {NZ};
{fused}
    for (int i = 0; i < {NZ}; ++i) {{  /* A is mostly zeros on the free arcs of a large problem */
        double* row = dPhi + i * {NZ};
        for (int j = 0; j < {NZ}; ++j) row[j] = 0.0;
        for (int k = 0; k < {NZ}; ++k) {{
            const double a = A[i * {NZ} + k];
            if (a == 0.0) continue;
            const double* from = Phi + k * {NZ};
            for (int j = 0; j < {NZ}; ++j) row[j] += a * from[j];
        }}
    }}
    return 0;
}}
""")
        if group == "boundary":
            # With the parameter sensitivities: y = [z, Phi, Psi], Psi' = A Psi + dF_b/dp.
            p_sig = (f"int {P}{group}_stm_p_rhs(int c, double t, const double* y, const double* p, "
                     "double* dy)")
            sigs.append(p_sig)
            out.append(f"""{p_sig} {{
    double A[{NZ * NZ}];
    double B[{NZ * max(NP, 1)}];
    const double* Psi = y + {NZ + NZ * NZ};
    double* dPsi = dy + {NZ + NZ * NZ};
    int rc = {P}{group}_stm_rhs(c, t, y, p, dy);
    if (rc) return rc;
    rc = {P}{group}_jac(c, t, y, p, A);
    if (rc) return rc;
    rc = {P}{group}_dfdp(c, t, y, p, B);
    if (rc) return rc;
    for (int i = 0; i < {NZ}; ++i)
        for (int j = 0; j < {NP}; ++j) {{
            double s = B[i * {max(NP, 1)} + j];
            for (int k = 0; k < {NZ}; ++k) s += A[i * {NZ} + k] * Psi[k * {max(NP, 1)} + j];
            dPsi[i * {max(NP, 1)} + j] = s;
        }}
    return 0;
}}
""")
        return out, sigs

    common_specs = [
        ("rhs", "double* dz", "dz"), ("jac", "double* A", "A"), ("hamiltonian", "double* H", "H"),
        ("cost_rate", "double* L", "L"), ("control", "double* u", "u"),
    ]
    dispatch, dispatch_sigs = dispatchers("boundary", "b", arc_ids, common_specs + [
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
    more, more_sigs = dispatchers("singular", "s", singular, common_specs + [
        ("legendre", "double* LC", "LC"), ("junction", "double* N", "N"),
        ("junction_grad", "double* Nt, double* Nz", "Nt, Nz"),
    ])
    dispatch += more
    dispatch_sigs += more_sigs

    body = "\n\n".join(fn.render(mapping if not fn.signature.startswith(f"int {P}residual")
                                 else bc_map) for fn in functions)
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
        f"int {P}boundary_held_start(int c, double t, const double* z, const double* p, int* held)",
        f"int {P}boundary_held_fix(int c, const int* held)",
        f"int {P}boundary_held_guards(int c, double t, const double* z, const double* p, double* g)",
        f"int {P}boundary_held_flip(int c, double t, const double* z, const double* p, int k, int* held)",
    ]
    if not numeric:
        body += "\n\n" + "\n".join(
            f"{sig} {{\n    (void)c;{''.join(f' (void){a};' for a in args)}\n    return 3;\n}}\n"
            for sig, args in zip(held_sigs, (("t", "z", "p", "held"), ("held",),
                                             ("t", "z", "p", "g"), ("t", "z", "p", "k", "held"))))

    NSET = len(pmp.boundary_sets)
    if arc_graph is not None:
        c_symbol = {s.name: z_c[i] for i, s in enumerate(pmp.z)}
        c_symbol.update({flag.name: flag for flag in flags})
        used = [{c_symbol[name] for name in arc_graph.graph.input_names(k) if name in c_symbol}
                for k in arc_graph.outputs(no_penalty)]
    else:
        used = [e.xreplace(no_penalty).free_symbols for e in F_arc_c]
    NPHI, SPARSE_STM, sparse_sigs, sparse_stm = _sparse_stm(
        P, NZ, *_stm_pattern(used, S_c, flags, z_c))
    PENALTY_FLAGS = int(penalty_flags)
    macros = dict(NZ=NZ, NP=NP, NSW=NSW, NC=NC, NM=NM, NK=NK, NU=NU, NNU=NNU, NR=NR, QMAX=QMAX,
                  NSET=NSET, MSET=MSET, FREE_TF=int(free_tf), NPHI=NPHI, SPARSE_STM=SPARSE_STM,
                  PENALTY_FLAGS=PENALTY_FLAGS, NH=NU if numeric else 0)
    guard = f"AOC_{ident.upper()}_H"
    header_lines = [
        f"/* Generated by auto-optimal-control for problem {pmp.problem.name!r}. Do not edit. */",
        f"#ifndef {guard}", f"#define {guard}", "",
    ]
    header_lines += [f"#define {P.upper()}{k} {v}" for k, v in macros.items()]
    header_lines.append("")
    for fn in functions:
        header_lines.append(fn.signature + ";")
    stm_sigs = [
        f"int {P}stm_rhs(double t, const double* y, const double* p, const int* arc, int with_p, double* dy)",
        f"int {P}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p)",
    ]
    header_lines += [s + ";" for s in (*stm_sigs, *sparse_sigs)]
    header_lines += [s + ";" for s in dispatch_sigs]
    header_lines += [s + ";" for s in held_sigs]
    header_lines += [sig + ";" for sig, _ in (*arc_kernels, *shared_derivatives)]
    header_lines += ["", f"#endif /* {guard} */", ""]
    header = "\n".join(header_lines)

    NP1, NSW1, NM1 = max(NP, 1), max(NSW, 1), max(NM, 1)
    stm = f"""
int {P}stm_rhs(double t, const double* y, const double* p, const int* arc, int with_p, double* dy) {{
    double A[{NZ * NZ}];
    double B[{NZ * NP1}];
    const double* Phi = y + {NZ};
    double* dPhi = dy + {NZ};
    int rc = {P}rhs_arc(t, y, p, arc, dy);
    if (rc) return rc;
    rc = {P}jac_arc(t, y, p, arc, A);
    if (rc) return rc;
    for (int i = 0; i < {NZ}; ++i) {{  /* A is mostly zeros on the free arcs of a large problem */
        double* row = dPhi + i * {NZ};
        for (int j = 0; j < {NZ}; ++j) row[j] = 0.0;
        for (int k = 0; k < {NZ}; ++k) {{
            const double a = A[i * {NZ} + k];
            if (a == 0.0) continue;
            const double* from = Phi + k * {NZ};
            for (int j = 0; j < {NZ}; ++j) row[j] += a * from[j];
        }}
    }}
    if (with_p && {NP} > 0) {{
        const double* Psi = Phi + {NZ * NZ};
        double* dPsi = dPhi + {NZ * NZ};
        rc = {P}dfdp_arc(t, y, p, arc, B);
        if (rc) return rc;
        for (int i = 0; i < {NZ}; ++i) {{
            for (int j = 0; j < {NP}; ++j) {{
                double s = B[i * {NP1} + j];
                for (int k = 0; k < {NZ}; ++k) s += A[i * {NZ} + k] * Psi[k * {NP1} + j];
                dPsi[i * {NP1} + j] = s;
            }}
        }}
    }}
    return 0;
}}

int {P}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p) {{
    int arc_after[{NM1}];
    double Fm[{NZ}], Fp[{NZ}], dF[{NZ}];
    double St[{NSW1}], Sz[{NSW1 * NZ}], Sp[{NSW1 * NP1}];
    double* Phi = y + {NZ};
    double Sdot;
    int rc;
    if (k >= {NSW} && k < {NM}) return 0;  /* path constraint: F is continuous */
    if (k < 0 || k >= {NSW}) return 1;
    for (int i = 0; i < {NM}; ++i) arc_after[i] = arc[i];
    arc_after[k] = !arc[k];
    rc = {P}rhs_arc(t, y, p, arc, Fm);
    if (rc) return rc;
    rc = {P}rhs_arc(t, y, p, arc_after, Fp);
    if (rc) return rc;
    rc = {P}switching_grad(t, y, p, St, Sz, Sp);
    if (rc) return rc;
    const double* g = Sz + k * {NZ};
    Sdot = St[k];
    for (int i = 0; i < {NZ}; ++i) {{
        Sdot += g[i] * Fm[i];
        dF[i] = Fp[i] - Fm[i];
    }}
    if (Sdot == 0.0) return 2;            /* tangential switch: no jump defined */
    for (int j = 0; j < {NZ}; ++j) {{
        double c = 0.0;
        for (int i = 0; i < {NZ}; ++i) c += g[i] * Phi[i * {NZ} + j];
        c /= Sdot;
        for (int i = 0; i < {NZ}; ++i) Phi[i * {NZ} + j] += dF[i] * c;
    }}
    if (with_p && {NP} > 0) {{
        double* Psi = Phi + {NZ * NZ};
        for (int j = 0; j < {NP}; ++j) {{
            double c = Sp[k * {NP1} + j];
            for (int i = 0; i < {NZ}; ++i) c += g[i] * Psi[i * {NP1} + j];
            c /= Sdot;
            for (int i = 0; i < {NZ}; ++i) Psi[i * {NP1} + j] += dF[i] * c;
        }}
    }}
    return 0;
}}
"""
    if NSW == 0:
        # No switches: keep the symbol so callers link, but nothing can jump.
        stm = stm.split(f"int {P}stm_jump")[0] + (
            f"int {P}stm_jump(int k, double t, double* y, const double* p, const int* arc, int with_p) {{\n"
            "    (void)t; (void)y; (void)p; (void)arc; (void)with_p;\n"
            f"    return (k >= 0 && k < {NM}) ? 0 : 1;\n}}\n")
    source = "\n".join([
        f"/* Generated by auto-optimal-control for problem {pmp.problem.name!r}. Do not edit. */",
        "#include <math.h>",
        f'#include "{{header}}"',
        "",
        body,
        stm,
        sparse_stm,
        "\n".join(dispatch),
        "\n".join(text for _, text in (*arc_kernels, *shared_derivatives)),
    ])
    return P, header, source, macros
