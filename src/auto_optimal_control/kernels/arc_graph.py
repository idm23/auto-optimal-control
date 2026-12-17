"""The dynamics of a free arc, their control laws and penalties, on a graph."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

import sympy as sp
from hybrid_variational_compiler import Graph, Unsupported
from hybrid_variational_compiler.symbolic import Outlined

from auto_optimal_control.kernels.printing import smooth
from auto_optimal_control.kernels.steps import TZP
from auto_optimal_control.symbolic.control_laws import substitute_law
from auto_optimal_control.symbolic.expressions import as_expr
from auto_optimal_control.symbolic.system import StateConstraint

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.system import PontryaginSystem


def arc_penalties(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> "list[tuple[sp.Symbol, StateConstraint]]":
    """``(flag, constraint)`` for each path constraint with a penalty.

    Parameters
    ----------
    pmp : PontryaginSystem
        The derived system.
    flags : Sequence[sp.Symbol]
        The symbol of each mode's flag.

    Returns
    -------
    list[tuple[sp.Symbol, StateConstraint]]
        The pairs.
    """
    nsw = len(pmp.switching_functions)
    return [(flag, c) for c, flag in zip(pmp.path_constraints, flags[nsw:], strict=True)
            if c.penalty is not None]


def arc_dynamics(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> tuple[list[sp.Expr], sp.Expr]:
    """State rates and running cost with each mode fixed by a 0/1 flag.

    On an arc, bang-bang control k equals ``flag_k * upper + (1 - flag_k) *
    lower``, a smooth expression, so derivatives with respect to parameters in
    the bounds come out right. Path constraint c's penalty is
    ``flag_{NSW + c} * w / 2 * g**2``. The costate rates are
    :func:`arc_costate_rates`, or :class:`ArcGraph`'s.

    Parameters
    ----------
    pmp : PontryaginSystem
        The derived system.
    flags : Sequence[sp.Symbol]
        The symbol of each mode's flag.

    Returns
    -------
    tuple[list[sp.Expr], sp.Expr]
        The state rates and the running cost.
    """
    law = {u: smooth(e) for u, e in zip(pmp.control_law, arc_laws(pmp, flags), strict=True)}
    xdot = [substitute_law(f, law) for f in pmp.problem.dynamics]
    cost = substitute_law(pmp.problem.running_cost, law) + pmp.barrier
    for flag, c in arc_penalties(pmp, flags):
        cost += flag * c.penalty / 2 * c.expr ** 2
    return [smooth(e) for e in xdot], smooth(cost)


def arc_costate_rates(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> list[sp.Expr]:
    """``-dH/dx`` at the arc's laws, in SymPy (where :class:`ArcGraph` cannot record ``H``).

    Parameters
    ----------
    pmp : PontryaginSystem
        The derived system.
    flags : Sequence[sp.Symbol]
        The symbol of each mode's flag.

    Returns
    -------
    list[sp.Expr]
        The costate rates.
    """
    law = {u: smooth(e) for u, e in zip(pmp.control_law, arc_laws(pmp, flags), strict=True)}
    ham = pmp.hamiltonian_full - pmp.penalty      # the penalty is added per arc below
    lamdot = [-substitute_law(sp.diff(ham, x), law) for x in pmp.states]
    for flag, c in arc_penalties(pmp, flags):
        lamdot = [e - flag * c.penalty * c.expr * sp.diff(c.expr, x)
                  for e, x in zip(lamdot, pmp.states, strict=True)]
    return [smooth(e) for e in lamdot]


def corner_guards(laws: Sequence[sp.Expr]) -> list[sp.Expr]:
    """Where a clipped law switches branch: ``a - b`` for each ``Min(a, b)`` or ``Max(a, b)``.

    Parameters
    ----------
    laws : Sequence[sp.Expr]
        The control laws.

    Returns
    -------
    list[sp.Expr]
        The guards, each zero where its law switches.
    """
    out, seen = [], set()
    for law in laws:
        for node in sorted(sp.sympify(law).atoms(sp.Min, sp.Max), key=sp.default_sort_key):
            args = node.args
            for i in range(len(args)):
                for j in range(i + 1, len(args)):
                    guard = smooth(as_expr(args[i]) - as_expr(args[j]))
                    # One guard for a corner, up to sign. Two that only simplify to the same
                    # thing would cost an extra guard; simplifying every pair costs far more.
                    key = sp.expand(guard)
                    if guard.free_symbols and key not in seen:
                        seen |= {key, -key}
                        out.append(guard)
    return out


def arc_laws(pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> list[sp.Expr]:
    """The control laws on an arc, bang-bang controls fixed by their flags (Min/Max kept).

    Other laws may contain a bang-bang law; it is replaced there too.

    Parameters
    ----------
    pmp : PontryaginSystem
        The derived system.
    flags : Sequence[sp.Symbol]
        The symbol of each mode's flag.

    Returns
    -------
    list[sp.Expr]
        One law per control.
    """
    nsw = len(pmp.switching_functions)
    bang = {sw.control: flag * sw.upper + (1 - flag) * sw.lower
            for sw, flag in zip(pmp.switching_functions, flags[:nsw], strict=True)}
    on_arc = {pmp.control_law[u]: value for u, value in bang.items()}
    return [bang[u] if u in bang else as_expr(e.xreplace(on_arc)) for u, e in pmp.control_law.items()]


class ArcGraph:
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

    c_params: ClassVar[list[tuple[str, str]]] = [*TZP, ("const int*", "arc")]

    def __init__(self, pmp: "PontryaginSystem", flags: Sequence[sp.Symbol]) -> None:
        laws = arc_laws(pmp, flags)
        penalties = arc_penalties(pmp, flags)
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
        """Whether ``F[k]`` depends on input ``name``.

        Parameters
        ----------
        k : int
            Index of the output.
        name : str
            The input's name.

        Returns
        -------
        bool
            Whether it does.
        """
        return self.graph.depends_on(self.F[k], name)

    def outputs(self, off: Mapping[sp.Symbol, sp.Expr]) -> list[int]:
        """``F``'s steps with the flags in ``off`` (symbols) set to zero.

        Parameters
        ----------
        off : Mapping[sp.Symbol, sp.Expr]
            The flags that are off.

        Returns
        -------
        list[int]
            One step per output.
        """
        key = frozenset(s.name for s in off)
        if key not in self._free:
            zero = dict.fromkeys(key, self.graph.zero)
            self._free[key] = self.graph.substitute(self.F, zero) if zero else self.F
        return self._free[key]

    def jacobian(self, off: Mapping[sp.Symbol, sp.Expr], wrt: str) -> list[list[int]]:
        """``dF/dz``, ``dF/dp`` or ``dF/dt`` (``wrt``: ``"z"``, ``"p"``, ``"t"``) as rows of steps.

        Parameters
        ----------
        off : Mapping[sp.Symbol, sp.Expr]
            The flags that are off.
        wrt : str
            ``"z"``, ``"p"`` or ``"t"``.

        Returns
        -------
        list[list[int]]
            The steps, a row per output.
        """
        key = (frozenset(s.name for s in off), wrt)
        if key not in self._cache:
            rhs = self.outputs(off)
            if wrt == "t":
                self._cache[key] = [[self.graph.diff(e, self.time)] for e in rhs]
            else:
                names = self.z if wrt == "z" else self.params
                self._cache[key] = self.graph.jacobian(rhs, names)
        return self._cache[key]
