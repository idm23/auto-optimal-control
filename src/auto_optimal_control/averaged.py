"""Low-thrust transfers in mean elements: the control inside the orbit's average.

:func:`averaged_transfer` is the transfer of :func:`auto_optimal_control.orbits.low_thrust_transfer`
in mean elements: its states are ``p, f, g, h, k``, the mean longitude ``lam`` and the
mass ``m``, and its rates are the average over one revolution of the osculating rates,
each force taken where and when the orbit passes (a first-order average in time, as in
the semianalytic satellite theory, Danielson et al. 1995). The control is averaged
with them, not frozen over the revolution: the problem has one thrust direction (and
throttle) per quadrature node, ``u_j``, so its Hamiltonian is

    H = sum_j w_j (l(u_j) + lambda . F(x, L_j, u_j)),

and minimizing it over the ``u_j`` one node at a time gives the average of the
pointwise minimized Hamiltonian, the averaged Hamiltonian of Geffroy & Epenoy (1997):
the optimal control varies around the orbit as it does in the osculating problem, at
the nodes. The Pontryagin machinery applies unchanged.

The nodes are evenly spaced in the eccentric longitude, at fixed ``K = s_j = -pi + 2 pi
(j + 1/2) / N``, with equal weights: the trapezoid rule over a period, exact for a
periodic integrand's harmonics below the ``N``-th. Fixed, they do not move with the mean
longitude ``lam``, so a force that does not depend on the time gives rates free of
``lam`` altogether (nodes moving with ``lam`` leave a ripple at ``N`` times the orbit's
frequency that the integrator, and above all the state transition matrix, must follow:
ten times the steps at eight nodes; Gauss-Legendre points make it worse). Each node's
time is within half a period of now, ``t + wrap(lam(K_j) - lam) / n``: with a force that
depends on the time, that wrap is a kink of the problem, once a revolution per node.
The time element is
``dt = (1 - f cos K - g sin K) dK / n`` (Kepler's equation differentiated), so the time
average needs no solution of Kepler's equation; the true longitude at a node is closed
form in ``K``.

:func:`warm_start` turns a mean-element extremal into the costate and final-time draws of
the osculating problem: the averaged answer is the osculating problem's first guess
(Caillau, Dargent & Nicolau 2017 continue it; here it seeds the exact solve directly), and
:func:`through_average` solves the averaged problem and then the osculating one from it.
The note ``docs/notes/averaged_transfer.md`` proves what this module relies on.
"""

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Unpack

import hybrid_variational_compiler as hvc
import numpy as np
import sympy as sp
from analytical_astro_prop import equinoctial
from analytical_astro_prop.forces import Gravity
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import Sampler
    from auto_optimal_control.homotopy import Costates, FinalTime, Homotopy, HomotopyResult, SolveOptions
    from auto_optimal_control.orbit_forces import ForcePerturbation

MEAN_ELEMENTS = ("p", "f", "g", "h", "k", "lam")
_S = "_average_s"                       # the quadrature's input: the offset in eccentric longitude
_TIME = "_transfer_time"                # the transfer's time on the graph (as in orbit_forces)
_TIME_SYMBOL = sp.Symbol(_TIME, real=True)
_TRUE = "_true_longitude"               # a point's true longitude, for its mean elements


def true_longitude(k: sp.Symbol, f: sp.Symbol, g: sp.Symbol) -> sp.Expr:
    """The true longitude ``L`` at the eccentric longitude ``K`` (SymPy).

    Parameters
    ----------
    k : sp.Symbol
        Eccentric longitude ``K``.
    f : sp.Symbol
        The element ``f``.
    g : sp.Symbol
        The element ``g``.

    Returns
    -------
    sp.Expr
        The true longitude.
    """
    es, ec = f * sp.sin(k) - g * sp.cos(k), f * sp.cos(k) + g * sp.sin(k)
    return k + 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) - ec))


def mean_from_true(f: float, g: float, ell: float) -> np.float64:
    """The mean longitude at the true longitude ``L`` (NumPy).

    Parameters
    ----------
    f : float
        The element ``f``.
    g : float
        The element ``g``.
    ell : float
        True longitude ``L``.

    Returns
    -------
    np.float64
        The mean longitude.
    """
    es, ec = f * np.sin(ell) - g * np.cos(ell), f * np.cos(ell) + g * np.sin(ell)
    k = ell - 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) + ec))
    return k - f * np.sin(k) + g * np.cos(k)


def mean_longitude_partials(k: sp.Symbol, f: sp.Symbol, g: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Partial derivatives of the mean longitude at fixed true longitude, in SymPy.

    ``(dlam/dL, dlam/df, dlam/dg)`` in terms of the eccentric longitude ``K``:
    ``lam = K - f sin K + g cos K`` with ``K(f, g, L)``, and
    ``dL/dK = sqrt(1 - f^2 - g^2) / D``, ``D = 1 - f cos K - g sin K`` (the note's
    Lemma A2).

    Parameters
    ----------
    k : sp.Symbol
        Eccentric longitude ``K``.
    f : sp.Symbol
        The element ``f``.
    g : sp.Symbol
        The element ``g``.

    Returns
    -------
    tuple[sp.Expr, sp.Expr, sp.Expr]
        The derivatives by ``L``, ``f`` and ``g``.
    """
    d = 1 - f * sp.cos(k) - g * sp.sin(k)
    ell = true_longitude(k, f, g)
    d_l_d_k = sp.sqrt(1 - f ** 2 - g ** 2) / d
    d_k_df, d_k_dg = -sp.diff(ell, f) / d_l_d_k, -sp.diff(ell, g) / d_l_d_k
    return d / d_l_d_k, -sp.sin(k) + d * d_k_df, sp.cos(k) + d * d_k_dg


def _gauss(
    gravity: Gravity,
    mee: tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol],
    d_mat: tuple[sp.Symbol, sp.Symbol, sp.Symbol],
) -> tuple[list[sp.Expr], list[list[sp.Expr]]]:
    """The six rates of the averaged state per node, in SymPy, from the true and eccentric
    longitudes ``L`` and ``K`` (symbols) and the perturbing acceleration ``D`` (RTN
    symbols): Gauss's equations for ``p .. k``, and the mean longitude's rate beyond
    ``n`` (lemma AV, A3). Linear in ``D``: returns the drift (``D = 0``) and the rows of
    the control matrix."""
    p, f, g, h, k, ell, k_mat = mee
    osc = equinoctial(gravity, (p, f, g, h, k, ell), list(d_mat))
    q = 1 + f * sp.cos(ell) + g * sp.sin(ell)
    dl_d_l, dl_df, dl_dg = mean_longitude_partials(k_mat, f, g)
    rates = [*osc[:5], dl_d_l * (osc[5] - sp.sqrt(p) * (q / p) ** 2) + dl_df * osc[1] + dl_dg * osc[2]]
    zero = [(d, 0) for d in d_mat]
    return [r.subs(zero) for r in rates], [[sp.diff(r, d) for d in d_mat] for r in rates]


class _NodeRates:
    """The rates of the elements at a point of the orbit given by its eccentric longitude,
    on a graph (the perturbation's, if any): Gauss's equations for ``p .. k`` and the mean
    longitude's rate beyond ``n``, without thrust (the drift) and per unit acceleration
    (the control matrix), each force at the point's time: ``t`` plus the mean longitude's
    offset from ``lam``, wrapped to within half a period."""

    def __init__(
        self,
        zonal_degree: int,
        perturbation: "ForcePerturbation | None",
        graph: "Graph | None" = None,
    ) -> None:
        self.t = t = sp.Symbol("t", real=True)
        p = sp.Symbol("p", positive=True)
        f, g, h, k, lam = sp.symbols("f g h k lam", real=True)
        self.elements = (p, f, g, h, k, lam)
        self.m = m = sp.Symbol("m", positive=True)
        self.w = sp.Symbol("w", real=True)
        self.J = zonals = {n: sp.Symbol(f"J_{n}", real=True) for n in range(2, zonal_degree + 1)}
        self.perturbation = perturbation
        self.graph = graph_ = (perturbation.graph if perturbation is not None
                               else graph if graph is not None else hvc.Graph())
        gravity = Gravity(1, 1 if zonals else None, zonals)
        self._Ls, self._Ks = ls, ks = sp.Symbol("_L", real=True), sp.Symbol("_K", real=True)
        drift, self.matrix = _gauss(gravity, (p, f, g, h, k, ls, ks), sp.symbols("_D_r _D_t _D_n", real=True))
        self.n = n = sp.sqrt((1 - f ** 2 - g ** 2) ** 3 / p ** 3)
        # recorded once, in the longitudes' own inputs; each node substitutes its own
        self._recorded = ([graph_.from_sympy(r) for r in drift]
                          + [graph_.from_sympy(e) for row in self.matrix for e in row]
                          + [graph_.from_sympy(1 - f * sp.cos(ks) - g * sp.sin(ks))])
        self._true_L = graph_.from_sympy(true_longitude(ks, f, g))
        if perturbation is not None:
            # within half a period of now: the mean longitude's offset, wrapped
            ahead = ks - f * sp.sin(ks) + g * sp.cos(ks) - lam
            self._when = graph_.from_sympy(_TIME_SYMBOL + sp.atan2(sp.sin(ahead), sp.cos(ahead)) / n)
        self.symbols = {"p": p, "f": f, "g": g, "h": h, "k": k, "lam": lam, "m": m, "w": self.w, _TIME: t,
                        **{str(s): s for s in zonals.values()}}

    def at_node(self, k: int) -> tuple[int, list[int], list[list[int]]]:
        """The graph steps at eccentric longitude ``K`` (a step): the weight ``D(K)``,
        the six drift rates and the 6 x 3 control matrix."""
        graph = self.graph
        (ell,) = graph.substitute([self._true_L], {self._Ks.name: k})
        out = graph.substitute(self._recorded, {self._Ls.name: ell, self._Ks.name: k})
        rates, weight = out[:6], out[-1]
        matrix = [out[6 + 3 * i: 9 + 3 * i] for i in range(6)]
        if self.perturbation is not None:
            (when,) = graph.substitute([self._when], {self._Ks.name: k})
            steps = graph.substitute(list(self.perturbation.steps), {"L": ell, _TIME: when})
            acc = steps[:3]
            if len(steps) > 3:
                inv_m = graph.from_sympy(1 / self.m)
                acc = [graph.add(a, graph.mul(inv_m, b)) for a, b in zip(acc, steps[3:], strict=True)]
            wv = graph.input("w")
            for i in range(6):
                for j in range(3):
                    rates[i] = graph.add(rates[i], graph.mul(matrix[i][j], graph.mul(wv, acc[j])))
        return weight, rates, matrix


def averaged_transfer(
    *,
    objective: str = "time",
    zonal_degree: int = 2,
    free_node: bool = False,
    perturbation: "ForcePerturbation | None" = None,
    nodes: int = 16,
    start: str = "osculating",
    name: str | None = None,
) -> OptimalControlProblem:
    """The transfer of :func:`~auto_optimal_control.orbits.low_thrust_transfer`, with the
    same arguments and parameters, in mean elements averaged over ``nodes`` evenly
    spaced points per revolution.

    The initial elements (parameters ``p_0 .. L_0``, ``L_0`` the true longitude) are
    taken as mean elements, ``lam_0`` the mean longitude at ``L_0``; the target's
    ``p_f .. k_f`` are mean elements. The controls are ``u_r_j, u_t_j, u_n_j`` (and
    ``delta_j`` for ``"fuel"``) per node ``j``. A perturbation's kinks are averaged over.

    The rates are built on a :class:`hybrid_variational_compiler.Graph` (the
    perturbation's, if any; the problem's ``graph``): the drift, the average of the
    rates without thrust, is one quadrature per rate, compiled as a loop; the control
    matrix at each node, times its weight, stands in the dynamics as
    :class:`~hybrid_variational_compiler.symbolic.Outlined` atoms, so the Hamiltonian
    is linear in each node's thrust.

    Parameters
    ----------
    objective : str, default 'time'
        ``"time"`` or ``"fuel"``.
    zonal_degree : int, default 2
        Highest zonal harmonic, as a parameter each (1: a point mass).
    free_node : bool, default False
        Leave the target's node free: only its inclination is fixed.
    perturbation : ForcePerturbation | None, default None
        Other forces (:func:`~auto_optimal_control.orbit_forces.perturbation`).
    nodes : int, default 16
        Points per revolution in the average.
    start : str, default 'osculating'
        ``"osculating"``: the initial elements stand for the mean ones; ``"mean"``: they are osculating, and their mean
        is taken.
    name : str | None, default None
        Name of the problem (default: from the options).

    Returns
    -------
    OptimalControlProblem
        The averaged problem.

    Raises
    ------
    ValueError
        For an unknown ``objective`` or ``start``.
    """
    if objective not in ("time", "fuel"):
        raise ValueError(f"objective is 'time' or 'fuel', not {objective!r}")
    res = _NodeRates(zonal_degree, perturbation)
    graph, at_node, b, n, jac = res.graph, res.at_node, res.matrix, res.n, res.J
    t, (p, f, g, h, k, lam), m, w = res.t, res.elements, res.m, res.w
    thrust, c = sp.symbols("T_max c", positive=True)
    x0 = sp.symbols("p_0 f_0 g_0 h_0 k_0 L_0", real=True)
    xf = sp.symbols("p_f f_f g_f h_f k_f", real=True)
    params = [thrust, c, *jac.values(), *x0, *xf]
    fuel = objective == "fuel"
    tf: sp.Symbol | None = None
    if fuel:
        tf = sp.Symbol("t_f", positive=True)
        params.append(tf)
    if perturbation is not None:
        params.append(w)

    n_vec = int(nodes)
    s_nodes, s_weights = [-math.pi + 2 * math.pi * (j + 0.5) / n_vec for j in range(n_vec)], [1.0 / n_vec] * n_vec
    weight, rates, _ = at_node(graph.input(_S))
    averages = [graph.quadrature(graph.mul(weight, r), _S, s_nodes, s_weights) for r in rates]
    symbols = res.symbols
    dynamics = [graph.outlined(a, symbols) for a in averages]
    dynamics[5] = dynamics[5] + n
    controls, sets = [], []
    mass_rate, cost = (sp.Integer(0), sp.Integer(0)) if fuel else (-thrust / c, sp.Integer(1))
    for j, (s, wt) in enumerate(zip(s_nodes, s_weights, strict=True)):
        u = sp.symbols(f"u_r_{j} u_t_{j} u_n_{j}", real=True)
        controls += u
        sets.append(UnitVector(u))
        weight, _, matrix = at_node(graph.const(s))
        share = graph.mul(graph.const(wt), weight)
        if fuel:
            delta = sp.Symbol(f"delta_{j}", real=True)
            controls.append(delta)
            sets.append(Box(delta, 0, 1))
            share_s = graph.outlined(share, symbols)
            mass_rate -= share_s * thrust * delta / c
            cost += share_s * thrust * delta / c
        else:
            delta = 1
        acc = thrust * delta / m
        for i in range(6):
            for d in range(3):
                if b[i][d] != 0:
                    dynamics[i] = dynamics[i] + graph.outlined(graph.mul(share, matrix[i][d]), symbols) * acc * u[d]
    label = name or f"averaged_{objective}" + (f"_j{zonal_degree}" if jac else "_two_body") + f"_n{nodes}"
    if perturbation is not None:
        label += "_" + perturbation.name
    if free_node:
        label += "_free_node"
        final_state = dict(zip((p, f, g), xf[:3], strict=True))
        terminal = [h ** 2 + k ** 2 - (xf[3] ** 2 + xf[4] ** 2)]
    else:
        final_state, terminal = dict(zip((p, f, g, h, k), xf, strict=True)), []
    f0, g0, ell0 = x0[1], x0[2], x0[5]
    es, ec = f0 * sp.sin(ell0) - g0 * sp.cos(ell0), f0 * sp.cos(ell0) + g0 * sp.sin(ell0)
    k0 = ell0 - 2 * sp.atan(es / (1 + sp.sqrt(1 - f0 ** 2 - g0 ** 2) + ec))
    lam0 = k0 - f0 * sp.sin(k0) + g0 * sp.cos(k0)
    # the start's own elements, or their mean (A5): both ends of the transfer in mean elements
    if start not in ("osculating", "mean"):
        raise ValueError(f"start is 'osculating' or 'mean', not {start!r}")
    first = list(x0[:5])
    if start == "mean":
        first = _mean_elements(res, x0, 0, 1, w, nodes=max(n_vec, 24))
        label += "_mean_start"
    # with a perturbation, each node's time wraps once a revolution: a kink
    kinks = []
    if perturbation is not None:
        kinks = [sp.cos((sp.Float(s) - f * sp.sin(s) + g * sp.cos(s) - lam) / 2) for s in s_nodes]
    problem = OptimalControlProblem(
        name=label, time=t, states=[p, f, g, h, k, lam, m], controls=controls, params=params,
        dynamics=[*dynamics, mass_rate], running_cost=cost,
        initial_state=[*first, lam0, 1], final_state=final_state, terminal_constraints=terminal,
        final_time=tf, control_sets=sets, kinks=kinks)
    problem.graph = graph
    return problem


def mean_elements(
    elements: tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol],
    time: int | sp.Symbol,
    m: int | sp.Symbol = 1,
    *,
    zonal_degree: int = 2,
    perturbation: "ForcePerturbation | None" = None,
    w: int | sp.Symbol = 1,
    nodes: int = 24,
    zonal: Mapping[int, sp.Symbol] | None = None,
    graph: "Graph | None" = None,
) -> list[sp.Expr]:
    """The mean ``p, f, g, h, k`` of the osculating modified equinoctial elements
    ``elements`` (``p .. L``) at ``time``, to first order: ``x - eta(x)``, where ``eta`` is
    the short-periodic part, the zero-mean (over the revolution, in time) antiderivative of
    the forces' rates less their average, divided by ``n`` (lemma AV, A5). SymPy
    expressions of their arguments (``m``, the mass, for forces on the surface; ``w``, a
    perturbation's weight; the zonal ``J_n`` as symbols), standing for steps of a graph:
    ``nodes`` points per revolution for the averages and Gauss-Legendre points for the
    antiderivative. With the problem's own zonal terms and ``perturbation`` as in
    :func:`averaged_transfer`; ``zonal`` maps degrees ``n`` to expressions to use for the
    ``J_n`` in place of their symbols. Without a perturbation the steps go on ``graph`` if
    given (a problem's kernels take one graph).

    Parameters
    ----------
    elements : tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol]
        The osculating elements ``p, f, g, h, k, L``.
    time : int | sp.Symbol
        The time.
    m : int | sp.Symbol, default 1
        Mass, in units of the initial mass.
    zonal_degree : int, default 2
        Highest zonal harmonic.
    perturbation : ForcePerturbation | None, default None
        Other forces.
    w : int | sp.Symbol, default 1
        Weight of the perturbation.
    nodes : int, default 24
        Points of the quadrature over the revolution.
    zonal : Mapping[int, sp.Symbol] | None, default None
        Symbols to use for the harmonics, by degree (default: ``J_n``).
    graph : Graph | None, default None
        The graph to build on, when there is no perturbation to bring one.

    Returns
    -------
    list[sp.Expr]
        The mean ``p, f, g, h, k``.
    """
    return _mean_elements(_NodeRates(zonal_degree, perturbation, graph), elements, time, m, w, nodes, zonal)


def _mean_elements(
    res: _NodeRates,
    elements: tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol],
    time: int | sp.Symbol,
    m: int | sp.Symbol,
    w: int | sp.Symbol,
    nodes: int,
    zonal: Mapping[int, sp.Symbol] | None = None,
) -> list[sp.Expr]:
    graph = res.graph
    _p, f, g, _h, _k, _lam = res.elements
    n = graph.from_sympy(res.n)
    k0s = sp.Symbol("_K0", real=True)
    k0 = graph.input(k0s.name)
    n_vec = int(nodes)
    trap = [-math.pi + 2 * math.pi * (j + 0.5) / n_vec for j in range(n_vec)], [1.0 / n_vec] * n_vec
    d, f_vec, _ = res.at_node(graph.input(_S))
    means = [graph.quadrature(graph.mul(d, r), _S, *trap) for r in f_vec[:5]]
    # h_i(K) = (F_i(K) - mean_i) D(K) / n: d eta_i / dK, zero mean in K
    def slope(i: int, d: int, f_vec: Sequence[int]) -> int:
        return graph.div(graph.mul(graph.sub(f_vec[i], means[i]), d), n)
    cos_k, sin_k = graph.unary("cos", graph.input(_S)), graph.unary("sin", graph.input(_S))
    xs, ws = np.polynomial.legendre.leggauss(n_vec)
    gl = (list(math.pi * (xs + 1)), list(ws / 2))             # s in [0, 2 pi], mean weights
    eta = "_eta_s"
    dw, fw, _ = res.at_node(graph.add(k0, graph.input(eta)))
    fv, gv = graph.input("f"), graph.input("g")
    out = []
    for i in range(5):
        # the zero-mean antiderivative in K: mean over s of (s - pi) h(K0 + s)
        ham = graph.quadrature(graph.mul(graph.sub(graph.input(eta), graph.const(math.pi)), slope(i, dw, fw)), eta, *gl)
        # zero mean in time (weight D): c = (f b1 - g a1) / 2, h's first harmonics
        here = slope(i, d, f_vec)
        a1 = graph.mul(graph.const(2.0), graph.quadrature(graph.mul(here, cos_k), _S, *trap))
        b1 = graph.mul(graph.const(2.0), graph.quadrature(graph.mul(here, sin_k), _S, *trap))
        c = graph.mul(graph.const(0.5), graph.sub(graph.mul(fv, b1), graph.mul(gv, a1)))
        out.append(graph.sub(ham, c))
    # the window's time: now, at the point's own mean longitude
    lam_here = graph.from_sympy(k0s - f * sp.sin(k0s) + g * sp.cos(k0s))
    out = graph.substitute(out, {"lam": lam_here})
    # the point's eccentric longitude from its true one, on the graph: the outlined steps'
    # arguments stay the elements themselves
    lq = sp.Symbol(_TRUE, real=True)
    es, ec = f * sp.sin(lq) - g * sp.cos(lq), f * sp.cos(lq) + g * sp.sin(lq)
    out = graph.substitute(out,
                           {k0s.name: graph.from_sympy(lq - 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) + ec)))})
    po, fo, go, ho, ko, lo = elements
    symbols = {**res.symbols, "p": po, "f": fo, "g": go, "h": ho, "k": ko, _TIME: time, "m": m, "w": w, _TRUE: lo,
               **{str(res.J[n]): v for n, v in (zonal or {}).items()}}
    return [x - graph.outlined(e, symbols) for x, e in zip(elements[:5], out, strict=True)]


def warm_start(
    result: "HomotopyResult", spread: float = 0.0,
) -> "tuple[Sampler, Sampler]":
    """The costate and final-time draws of the osculating transfer from a result of
    :func:`averaged_transfer` at the same parameters, exact or the last smoothed one (a
    bang-bang throttle per node need not reach its exact structure to seed the osculating
    problem's own smoothing): its initial costates (the mean longitude's for the true
    longitude's) and its final time. The first draw is the averaged answer itself; later ones scale
    each component by ``1 + spread * N(0, 1)``. Returns ``(costates, final_time)`` for
    :meth:`~auto_optimal_control.homotopy.Homotopy.solve`.

    Parameters
    ----------
    result : HomotopyResult
        The averaged transfer's result.
    spread : float, default 0.0
        Relative spread of the draws after the first.

    Returns
    -------
    tuple[Sampler, Sampler]
        The samplers of the costates and of the final time, for :meth:`~auto_optimal_control.homotopy.Homotopy.solve`.

    Raises
    ------
    ValueError
        If the averaged result reached no solution.
    """
    from auto_optimal_control.homotopy import reached
    solution = reached(result)
    if solution is None:
        raise ValueError("the averaged result has no solution to start from")
    lam0 = np.array(solution.lam0, dtype=float)
    tf = float(solution.tf)
    calls = {"costates": 0, "final_time": 0}

    def draw(key: str, value: float | NDArray[np.float64]) -> "Sampler":
        def sample(rng: "Generator") -> NDArray[np.float64]:
            first = calls[key] == 0
            calls[key] += 1
            if first or spread == 0:
                return np.array(value, dtype=float)
            return np.asarray(value) * (1 + spread * rng.standard_normal(np.shape(value)))
        return sample
    return draw("costates", lam0), draw("final_time", tf)


def through_average(
    exact: "Homotopy",
    averaged: "Homotopy",
    params: ArrayLike,
    costates: "Costates",
    final_time: "FinalTime | None" = None,
    spread: float = 0.02,
    **options: "Unpack[SolveOptions]",
) -> "tuple[HomotopyResult, HomotopyResult]":
    """Solve the osculating transfer through its average: ``averaged`` (a
    :class:`~auto_optimal_control.homotopy.Homotopy` of :func:`averaged_transfer`) from the
    costate and final-time distributions, then ``exact`` (one of
    :func:`~auto_optimal_control.orbits.low_thrust_transfer` with the same arguments) from
    the averaged answer (:func:`warm_start`). ``params`` serve both. When the averaged
    solve gives nothing, the exact one draws from the distributions as usual. Returns
    ``(exact result, averaged result)``.

    Parameters
    ----------
    exact : Homotopy
        The solver of the osculating transfer.
    averaged : Homotopy
        The solver of the averaged transfer.
    params : ArrayLike
        Parameter values, for both.
    costates : Costates
        Distribution of the averaged solve's initial costates.
    final_time : FinalTime | None, default None
        Distribution of its final time, when that is free.
    spread : float, default 0.02
        Relative spread of the exact solve's draws about the averaged answer.
    **options : Unpack[SolveOptions]
        Options of both solves (:class:`~auto_optimal_control.route.results.SolveOptions`).

    Returns
    -------
    tuple[HomotopyResult, HomotopyResult]
        The exact result and the averaged one.
    """
    first = averaged.solve(params, costates, final_time, **options)
    from auto_optimal_control.homotopy import reached
    if reached(first) is not None:
        costates, drawn_time = warm_start(first, spread)
        if final_time is not None:
            final_time = drawn_time
    return exact.solve(params, costates, final_time, **options), first
