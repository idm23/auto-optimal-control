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

import hybrid_variational_compiler as hvc
import numpy as np
import sympy as sp
from analytical_astro_prop import equinoctial
from analytical_astro_prop.forces import Gravity

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector

MEAN_ELEMENTS = ("p", "f", "g", "h", "k", "lam")
_S = "_average_s"                       # the quadrature's input: the offset in eccentric longitude
_TIME = "_transfer_time"                # the transfer's time on the graph (as in orbit_forces)
_TIME_SYMBOL = sp.Symbol(_TIME, real=True)
_TRUE = "_true_longitude"               # a point's true longitude, for its mean elements


def true_longitude(K, f, g):
    """The true longitude ``L`` at the eccentric longitude ``K`` (SymPy)."""
    es, ec = f * sp.sin(K) - g * sp.cos(K), f * sp.cos(K) + g * sp.sin(K)
    return K + 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) - ec))


def mean_from_true(f, g, L):
    """The mean longitude at the true longitude ``L`` (NumPy)."""
    es, ec = f * np.sin(L) - g * np.cos(L), f * np.cos(L) + g * np.sin(L)
    K = L - 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) + ec))
    return K - f * np.sin(K) + g * np.cos(K)


def mean_longitude_partials(K, f, g):
    """``(dlam/dL, dlam/df, dlam/dg)`` at fixed true longitude, in terms of the eccentric
    longitude ``K`` (SymPy): ``lam = K - f sin K + g cos K`` with ``K(f, g, L)``, and
    ``dL/dK = sqrt(1 - f^2 - g^2) / D``, ``D = 1 - f cos K - g sin K`` (the note's
    Lemma A2)."""
    D = 1 - f * sp.cos(K) - g * sp.sin(K)
    L = true_longitude(K, f, g)
    dL_dK = sp.sqrt(1 - f ** 2 - g ** 2) / D
    dK_df, dK_dg = -sp.diff(L, f) / dL_dK, -sp.diff(L, g) / dL_dK
    return D / dL_dK, -sp.sin(K) + D * dK_df, sp.cos(K) + D * dK_dg


def _gauss(gravity, mee, D):
    """The six rates of the averaged state per node, in SymPy, from the true and eccentric
    longitudes ``L`` and ``K`` (symbols) and the perturbing acceleration ``D`` (RTN
    symbols): Gauss's equations for ``p .. k``, and the mean longitude's rate beyond
    ``n`` (lemma AV, A3). Linear in ``D``: returns the drift (``D = 0``) and the rows of
    the control matrix."""
    p, f, g, h, k, L, K = mee
    osc = equinoctial(gravity, (p, f, g, h, k, L), list(D))
    q = 1 + f * sp.cos(L) + g * sp.sin(L)
    dl_dL, dl_df, dl_dg = mean_longitude_partials(K, f, g)
    rates = [*osc[:5], dl_dL * (osc[5] - sp.sqrt(p) * (q / p) ** 2) + dl_df * osc[1] + dl_dg * osc[2]]
    zero = dict.fromkeys(D, 0)
    return [r.subs(zero) for r in rates], [[sp.diff(r, d) for d in D] for r in rates]


class _NodeRates:
    """The rates of the elements at a point of the orbit given by its eccentric longitude,
    on a graph (the perturbation's, if any): Gauss's equations for ``p .. k`` and the mean
    longitude's rate beyond ``n``, without thrust (the drift) and per unit acceleration
    (the control matrix), each force at the point's time: ``t`` plus the mean longitude's
    offset from ``lam``, wrapped to within half a period."""

    def __init__(self, zonal_degree, perturbation, graph=None):
        self.t = t = sp.Symbol("t", real=True)
        p = sp.Symbol("p", positive=True)
        f, g, h, k, lam = sp.symbols("f g h k lam", real=True)
        self.elements = (p, f, g, h, k, lam)
        self.m = m = sp.Symbol("m", positive=True)
        self.w = sp.Symbol("w", real=True)
        self.J = J = {n: sp.Symbol(f"J_{n}", real=True) for n in range(2, zonal_degree + 1)}
        self.perturbation = perturbation
        self.graph = G = (perturbation.graph if perturbation is not None
                          else graph if graph is not None else hvc.Graph())
        gravity = Gravity(1, 1 if J else None, J)
        self._Ls, self._Ks = Ls, Ks = sp.Symbol("_L", real=True), sp.Symbol("_K", real=True)
        drift, self.matrix = _gauss(gravity, (p, f, g, h, k, Ls, Ks), sp.symbols("_D_r _D_t _D_n", real=True))
        self.n = n = sp.sqrt((1 - f ** 2 - g ** 2) ** 3 / p ** 3)
        # recorded once, in the longitudes' own inputs; each node substitutes its own
        self._recorded = ([G.from_sympy(r) for r in drift] + [G.from_sympy(e) for row in self.matrix for e in row]
                          + [G.from_sympy(1 - f * sp.cos(Ks) - g * sp.sin(Ks))])
        self._true_L = G.from_sympy(true_longitude(Ks, f, g))
        if perturbation is not None:
            # within half a period of now: the mean longitude's offset, wrapped
            ahead = Ks - f * sp.sin(Ks) + g * sp.cos(Ks) - lam
            self._when = G.from_sympy(_TIME_SYMBOL + sp.atan2(sp.sin(ahead), sp.cos(ahead)) / n)
        self.symbols = {"p": p, "f": f, "g": g, "h": h, "k": k, "lam": lam, "m": m, "w": self.w, _TIME: t,
                        **{str(s): s for s in J.values()}}

    def at_node(self, K):
        """The graph steps at eccentric longitude ``K`` (a step): the weight ``D(K)``,
        the six drift rates and the 6 x 3 control matrix."""
        G = self.graph
        (L,) = G.substitute([self._true_L], {self._Ks.name: K})
        out = G.substitute(self._recorded, {self._Ls.name: L, self._Ks.name: K})
        rates, weight = out[:6], out[-1]
        matrix = [out[6 + 3 * i: 9 + 3 * i] for i in range(6)]
        if self.perturbation is not None:
            (when,) = G.substitute([self._when], {self._Ks.name: K})
            steps = G.substitute(list(self.perturbation.steps), {"L": L, _TIME: when})
            acc = steps[:3]
            if len(steps) > 3:
                inv_m = G.from_sympy(1 / self.m)
                acc = [G.add(a, G.mul(inv_m, b)) for a, b in zip(acc, steps[3:])]
            wv = G.input("w")
            for i in range(6):
                for j in range(3):
                    rates[i] = G.add(rates[i], G.mul(matrix[i][j], G.mul(wv, acc[j])))
        return weight, rates, matrix


def averaged_transfer(*, objective="time", zonal_degree=2, free_node=False, perturbation=None, nodes=16,
                      start="osculating", name=None):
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
    """
    if objective not in ("time", "fuel"):
        raise ValueError(f"objective is 'time' or 'fuel', not {objective!r}")
    R = _NodeRates(zonal_degree, perturbation)
    G, at_node, B, n, J = R.graph, R.at_node, R.matrix, R.n, R.J
    t, (p, f, g, h, k, lam), m, w = R.t, R.elements, R.m, R.w
    T, c = sp.symbols("T_max c", positive=True)
    x0 = sp.symbols("p_0 f_0 g_0 h_0 k_0 L_0", real=True)
    xf = sp.symbols("p_f f_f g_f h_f k_f", real=True)
    params = [T, c, *J.values(), *x0, *xf]
    fuel = objective == "fuel"
    if fuel:
        tf = sp.Symbol("t_f", positive=True)
        params.append(tf)
    if perturbation is not None:
        params.append(w)

    N = int(nodes)
    s_nodes, s_weights = [-math.pi + 2 * math.pi * (j + 0.5) / N for j in range(N)], [1.0 / N] * N
    weight, rates, _ = at_node(G.input(_S))
    averages = [G.quadrature(G.mul(weight, r), _S, s_nodes, s_weights) for r in rates]
    symbols = R.symbols
    dynamics = [G.outlined(a, symbols) for a in averages]
    dynamics[5] = dynamics[5] + n
    controls, sets = [], []
    mass_rate, cost = (sp.Integer(0), sp.Integer(0)) if fuel else (-T / c, sp.Integer(1))
    for j, (s, wt) in enumerate(zip(s_nodes, s_weights)):
        u = sp.symbols(f"u_r_{j} u_t_{j} u_n_{j}", real=True)
        controls += u
        sets.append(UnitVector(u))
        weight, _, matrix = at_node(G.const(s))
        share = G.mul(G.const(wt), weight)
        if fuel:
            delta = sp.Symbol(f"delta_{j}", real=True)
            controls.append(delta)
            sets.append(Box(delta, 0, 1))
            share_s = G.outlined(share, symbols)
            mass_rate -= share_s * T * delta / c
            cost += share_s * T * delta / c
        else:
            delta = 1
        acc = T * delta / m
        for i in range(6):
            for d in range(3):
                if B[i][d] != 0:
                    dynamics[i] = dynamics[i] + G.outlined(G.mul(share, matrix[i][d]), symbols) * acc * u[d]
    name = name or f"averaged_{objective}" + (f"_j{zonal_degree}" if J else "_two_body") + f"_n{nodes}"
    if perturbation is not None:
        name += "_" + getattr(perturbation, "name", "perturbed")
    if free_node:
        name += "_free_node"
        final_state = dict(zip((p, f, g), xf[:3]))
        terminal = [h ** 2 + k ** 2 - (xf[3] ** 2 + xf[4] ** 2)]
    else:
        final_state, terminal = dict(zip((p, f, g, h, k), xf)), []
    f0, g0, L0 = x0[1], x0[2], x0[5]
    es, ec = f0 * sp.sin(L0) - g0 * sp.cos(L0), f0 * sp.cos(L0) + g0 * sp.sin(L0)
    K0 = L0 - 2 * sp.atan(es / (1 + sp.sqrt(1 - f0 ** 2 - g0 ** 2) + ec))
    lam0 = K0 - f0 * sp.sin(K0) + g0 * sp.cos(K0)
    # the start's own elements, or their mean (A5): both ends of the transfer in mean elements
    if start not in ("osculating", "mean"):
        raise ValueError(f"start is 'osculating' or 'mean', not {start!r}")
    first = list(x0[:5])
    if start == "mean":
        first = _mean_elements(R, x0, 0, 1, w, nodes=max(N, 24))
        name += "_mean_start"
    # with a perturbation, each node's time wraps once a revolution: a kink
    kinks = []
    if perturbation is not None:
        kinks = [sp.cos((sp.Float(s) - f * sp.sin(s) + g * sp.cos(s) - lam) / 2) for s in s_nodes]
    problem = OptimalControlProblem(
        name=name, time=t, states=[p, f, g, h, k, lam, m], controls=controls, params=params,
        dynamics=[*dynamics, mass_rate], running_cost=cost,
        initial_state=[*first, lam0, 1], final_state=final_state, terminal_constraints=terminal,
        final_time=tf if fuel else None, control_sets=sets, kinks=kinks)
    problem.graph = G
    return problem


def mean_elements(elements, time, m=1, *, zonal_degree=2, perturbation=None, w=1, nodes=24, zonal=None,
                  graph=None):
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
    given (a problem's kernels take one graph)."""
    return _mean_elements(_NodeRates(zonal_degree, perturbation, graph), elements, time, m, w, nodes, zonal)


def _mean_elements(R, elements, time, m, w, nodes, zonal=None):
    G = R.graph
    p, f, g, h, k, lam = R.elements
    n = G.from_sympy(R.n)
    K0s = sp.Symbol("_K0", real=True)
    K0 = G.input(K0s.name)
    N = int(nodes)
    trap = [-math.pi + 2 * math.pi * (j + 0.5) / N for j in range(N)], [1.0 / N] * N
    D, F, _ = R.at_node(G.input(_S))
    means = [G.quadrature(G.mul(D, r), _S, *trap) for r in F[:5]]
    # h_i(K) = (F_i(K) - mean_i) D(K) / n: d eta_i / dK, zero mean in K
    def slope(i, D, F):
        return G.div(G.mul(G.sub(F[i], means[i]), D), n)
    cosK, sinK = G.unary("cos", G.input(_S)), G.unary("sin", G.input(_S))
    xs, ws = np.polynomial.legendre.leggauss(N)
    gl = (list(math.pi * (xs + 1)), list(ws / 2))             # s in [0, 2 pi], mean weights
    ETA = "_eta_s"
    Dw, Fw, _ = R.at_node(G.add(K0, G.input(ETA)))
    fv, gv = G.input("f"), G.input("g")
    out = []
    for i in range(5):
        # the zero-mean antiderivative in K: mean over s of (s - pi) h(K0 + s)
        H = G.quadrature(G.mul(G.sub(G.input(ETA), G.const(math.pi)), slope(i, Dw, Fw)), ETA, *gl)
        # zero mean in time (weight D): c = (f b1 - g a1) / 2, h's first harmonics
        here = slope(i, D, F)
        a1 = G.mul(G.const(2.0), G.quadrature(G.mul(here, cosK), _S, *trap))
        b1 = G.mul(G.const(2.0), G.quadrature(G.mul(here, sinK), _S, *trap))
        c = G.mul(G.const(0.5), G.sub(G.mul(fv, b1), G.mul(gv, a1)))
        out.append(G.sub(H, c))
    # the window's time: now, at the point's own mean longitude
    lam_here = G.from_sympy(K0s - f * sp.sin(K0s) + g * sp.cos(K0s))
    out = G.substitute(out, {"lam": lam_here})
    # the point's eccentric longitude from its true one, on the graph: the outlined steps'
    # arguments stay the elements themselves
    Lq = sp.Symbol(_TRUE, real=True)
    es, ec = f * sp.sin(Lq) - g * sp.cos(Lq), f * sp.cos(Lq) + g * sp.sin(Lq)
    out = G.substitute(out, {K0s.name: G.from_sympy(Lq - 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) + ec)))})
    po, fo, go, ho, ko, Lo = elements
    symbols = {**R.symbols, "p": po, "f": fo, "g": go, "h": ho, "k": ko, _TIME: time, "m": m, "w": w, _TRUE: Lo,
               **{str(R.J[n]): v for n, v in (zonal or {}).items()}}
    return [x - G.outlined(e, symbols) for x, e in zip(elements[:5], out)]


def warm_start(result, spread=0.0):
    """The costate and final-time draws of the osculating transfer from a result of
    :func:`averaged_transfer` at the same parameters, exact or the last smoothed one (a
    bang-bang throttle per node need not reach its exact structure to seed the osculating
    problem's own smoothing): its initial costates (the mean longitude's for the true
    longitude's) and its final time. The first draw is the averaged answer itself; later ones scale
    each component by ``1 + spread * N(0, 1)``. Returns ``(costates, final_time)`` for
    :meth:`~auto_optimal_control.homotopy.Homotopy.solve`."""
    lam0 = np.array(result.solution.lam0, dtype=float)
    tf = float(result.solution.tf)
    calls = {"costates": 0, "final_time": 0}

    def draw(key, value):
        def sample(rng):
            first = calls[key] == 0
            calls[key] += 1
            if first or spread == 0:
                return np.array(value, dtype=float)
            return np.asarray(value) * (1 + spread * rng.standard_normal(np.shape(value)))
        return sample
    return draw("costates", lam0), draw("final_time", tf)


def through_average(exact, averaged, params, costates, final_time=None, spread=0.02, **options):
    """Solve the osculating transfer through its average: ``averaged`` (a
    :class:`~auto_optimal_control.homotopy.Homotopy` of :func:`averaged_transfer`) from the
    costate and final-time distributions, then ``exact`` (one of
    :func:`~auto_optimal_control.orbits.low_thrust_transfer` with the same arguments) from
    the averaged answer (:func:`warm_start`). ``params`` serve both. When the averaged
    solve gives nothing, the exact one draws from the distributions as usual. Returns
    ``(exact result, averaged result)``."""
    first = averaged.solve(params, costates, final_time, **options)
    if first.solution is not None:
        costates, drawn_time = warm_start(first, spread)
        if final_time is not None:
            final_time = drawn_time
    return exact.solve(params, costates, final_time, **options), first

