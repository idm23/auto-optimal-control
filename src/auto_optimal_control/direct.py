"""Direct transcription of an :class:`~auto_optimal_control.problem.OptimalControlProblem`,
**for comparison only**.

The indirect method is what this package is for. Nothing in the solver uses this
module: no seed, costate or structure comes from it. It exists to look at an answer
from the other side. Examples are the structure of a case the indirect route cannot
yet reach, and a reference value for a benchmark.

The transcription is multiple shooting:

- the controls are piecewise constant on ``intervals`` equal steps, and each step
  is integrated with ``substeps`` steps of RK4;
- path limits are imposed at every node, controls boxes are variable bounds, and
  the ends are equality constraints;
- the final time is a variable when it is free.

The problem's SymPy expressions are turned into CasADi expressions, so the
solver, IPOPT, gets exact sparse first and second derivatives. CasADi is an
optional dependency: ``pip install "auto-optimal-control[direct]"``.

The multipliers of the path limits at the nodes are returned too. Divided by the
step, they approximate the density of the limit's measure, ``eta`` in
``docs/notes/structure_certificates.md``.
"""

import time as _time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.problem import Box, UnitVector
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from casadi import MX

    from auto_optimal_control.problem import OptimalControlProblem


def _casadi() -> ModuleType:
    try:
        import casadi
    except ImportError as exc:      # pragma: no cover - depends on the environment
        raise ImportError("direct transcription needs CasADi: "
                          'pip install "auto-optimal-control[direct]"') from exc
    return casadi


def _to_casadi(args: Sequence[sp.Symbol], exprs: Sequence[sp.Expr]) -> Callable[..., list["MX"]]:
    """A Python function mapping CasADi symbols ``args`` to ``exprs`` (SymPy) as CasADi."""
    ca = _casadi()
    names = {"sin": ca.sin, "cos": ca.cos, "tan": ca.tan, "exp": ca.exp, "log": ca.log,
             "sqrt": ca.sqrt, "Abs": ca.fabs, "Max": ca.fmax, "Min": ca.fmin,
             "atan2": ca.atan2, "asin": ca.asin, "acos": ca.acos, "atan": ca.atan,
             "sinh": ca.sinh, "cosh": ca.cosh, "tanh": ca.tanh, "sign": ca.sign,
             "pi": np.pi, "E": np.e}
    # Piecewise and the like have no CasADi counterpart worth guessing at.
    for e in exprs:
        if sp.sympify(e).has(sp.Piecewise):
            raise ValueError("direct transcription does not support Piecewise expressions")
    return sp.lambdify(args, list(exprs), modules=[names], cse=True)


@dataclass
class DirectSolution:
    """A direct transcription's answer: nodes ``t``, states ``x`` at the nodes, controls
    ``u`` on each interval, the final time and cost, and IPOPT's report.

    ``path_multipliers[k, c]`` is the multiplier of path limit ``c`` at node ``k``.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    tf: float
    cost: float
    success: bool
    status: str
    iterations: int
    seconds: float
    path_values: NDArray[np.float64]
    path_multipliers: NDArray[np.float64]
    names: list[str] = field(default_factory=list)
    control_bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    def arcs(self, tol: float = 1e-6) -> dict[str, list[tuple[float, float]]]:
        """The runs of nodes on which each limit is active.

        A limit is active where ``g >= -tol``, relative to its largest ``|g|``.

        Parameters
        ----------
        tol : float, default 1e-06
            Relative tolerance.

        Returns
        -------
        dict[str, list[tuple[float, float]]]
            The runs ``(t_start, t_end)`` by the limit's name.
        """
        out = {}
        for c, name in enumerate(self.names):
            g = self.path_values[:, c]
            on = g >= -tol * max(1.0, float(np.abs(g).max()))
            out[name] = _runs(self.t, on)
        return out

    def held(self, tol: float = 1e-6) -> dict[int, list[tuple[float, float, int]]]:
        """The runs of intervals on which each control sits at a bound.

        Parameters
        ----------
        tol : float, default 1e-06
            Tolerance on the distance from the bound.

        Returns
        -------
        dict[int, list[tuple[float, float, int]]]
            The runs ``(t_start, t_end, sign)`` by the control's index.

        Raises
        ------
        ValueError
            If the solution does not carry its control bounds.
        """
        if self.control_bounds is None:
            raise ValueError("a solution without its control bounds has no held runs")
        lo, hi = self.control_bounds
        out = {}
        tm = self.t
        for i in range(self.u.shape[1]):
            u = self.u[:, i]
            span = max(1.0, float(np.nanmax(np.abs(np.r_[lo[i], hi[i]])[np.isfinite(np.r_[lo[i], hi[i]])],
                                            initial=1.0)))
            up = u >= hi[i] - tol * span
            down = u <= lo[i] + tol * span
            runs = [(a, b, 1) for a, b in _runs(tm, np.r_[up, False], intervals=True)]
            runs += [(a, b, -1) for a, b in _runs(tm, np.r_[down, False], intervals=True)]
            if runs:
                out[i] = sorted(runs)
        return out


def _runs(t: NDArray[np.float64], mask: NDArray[np.bool_], intervals: bool = False) -> list[tuple[float, float]]:
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    out = []
    for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        end = t[min(r[-1] + 1, len(t) - 1)] if intervals else t[r[-1]]
        out.append((float(t[r[0]]), float(end)))
    return out


def solve(
    problem: "OptimalControlProblem",
    params: ArrayLike,
    *,
    intervals: int = 100,
    substeps: int = 2,
    tf_guess: float = 1.0,
    tf_bounds: tuple[float, float] = (1e-3, 1e3),
    guess: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None,
    regularize: float = 0.0,
    scale_limits: ArrayLike | None = None,
    options: Mapping[str, float | int | str] | None = None,
    verbose: bool = False,
) -> DirectSolution:
    """Solve ``problem`` at ``params`` by direct multiple shooting with IPOPT.

    ``guess``: optional ``(t, x, u)`` arrays to start from (any time grid; they are
    interpolated). Otherwise the states go linearly from the initial to the final
    values, and the controls start at zero. ``regularize`` adds
    ``regularize * sum((u_i / r_i)^2) / 2`` to the running cost, with ``r_i`` the
    half-width of each control's box (the census's secondary cost has this form).
    ``scale_limits`` divides each path limit by a number (a scale of its own), to
    help IPOPT when limits differ by orders of magnitude.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem to transcribe.
    params : ArrayLike
        Its parameter values.
    intervals : int, default 100
        Number of shooting intervals.
    substeps : int, default 2
        Runge-Kutta steps per interval.
    tf_guess : float, default 1.0
        First guess of a free final time.
    tf_bounds : tuple[float, float], default (0.001, 1000.0)
        Bounds on a free final time.
    guess : tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None, default None
        Arrays ``(t, x, u)`` to start from.
    regularize : float, default 0.0
        Weight of the quadratic control cost added.
    scale_limits : ArrayLike | None, default None
        A scale per path limit, which it is divided by.
    options : Mapping[str, float | int | str] | None, default None
        IPOPT options.
    verbose : bool, default False
        Let IPOPT print.

    Returns
    -------
    DirectSolution
        The discretized solution.

    Raises
    ------
    NotImplementedError
        For a problem with :class:`~auto_optimal_control.problem.UnitVector` controls.
    """
    ca = _casadi()
    p = problem
    p_num = [float(v) for v in np.asarray(params, dtype=float).reshape(-1)]
    subs = dict(zip(p.params, p_num, strict=True))
    n, m = len(p.states), len(p.controls)
    if any(isinstance(cs, UnitVector) for cs in p.control_sets):
        raise NotImplementedError("UnitVector control sets are not supported here yet")

    lo, hi = np.full(m, -np.inf), np.full(m, np.inf)
    for cs in p.control_sets:
        if isinstance(cs, Box):
            i = p.controls.index(cs.control)
            lo[i] = float(substitute(cs.lower, subs)) if cs.lower.is_finite is not False else -np.inf
            hi[i] = float(substitute(cs.upper, subs)) if cs.upper.is_finite is not False else np.inf
    half = np.where(np.isfinite(hi - lo), (hi - lo) / 2, 1.0)

    t_sym = p.time
    x = ca.SX.sym("x", n)
    u = ca.SX.sym("u", m)
    ts = ca.SX.sym("t")
    sym = [t_sym, *p.states, *p.controls]
    run = substitute(sp.sympify(p.running_cost), subs)
    exprs = [substitute(sp.sympify(e), subs) for e in p.dynamics] + [run]
    f_py = _to_casadi(sym, exprs)
    out = f_py(ts, *[x[i] for i in range(n)], *[u[i] for i in range(m)])
    ell = out[n] + (0.5 * regularize * ca.sumsqr(u / ca.DM(half)) if regularize else 0)
    f = ca.Function("f", [ts, x, u], [ca.vertcat(*out[:n]), ell])

    gx = [sp.sympify(c.expr).subs(subs) for c in p.path_constraints]
    names = [c.name for c in p.path_constraints]
    scales = np.ones(len(gx)) if scale_limits is None else np.asarray(scale_limits, float)
    g = None
    if gx:
        g_py = _to_casadi([t_sym, *p.states], gx)
        g = ca.Function("g", [ts, x], [ca.vertcat(*g_py(ts, *[x[i] for i in range(n)])) / ca.DM(scales)])

    t0 = float(substitute(sp.sympify(p.initial_time), subs))
    x0 = [p.initial_state.get(s) for s in p.states]     # None: free
    psi = [substitute(sp.sympify(c), subs) for c in p.terminal_constraints]
    phi = substitute(sp.sympify(p.terminal_cost), subs)
    tfs = ca.SX.sym("tf")
    end_py = _to_casadi([t_sym, *p.states], [*psi, phi])
    xf_s = ca.SX.sym("xf", n)
    end = end_py(tfs, *[xf_s[i] for i in range(n)])
    e_mat = ca.Function("end", [tfs, xf_s], [ca.vertcat(*end[:len(psi)]) if psi else ca.SX(0, 1), end[len(psi)]])

    # One shooting interval: RK4 substeps, with the running cost as a quadrature.
    h = ca.SX.sym("h")
    xa, ua, ta = ca.SX.sym("xa", n), ca.SX.sym("ua", m), ca.SX.sym("ta")
    xk, q, tk = xa, 0, ta
    dt = h / substeps
    for _ in range(substeps):
        k1, l1 = f(tk, xk, ua)
        k2, l2 = f(tk + dt / 2, xk + dt / 2 * k1, ua)
        k3, l3 = f(tk + dt / 2, xk + dt / 2 * k2, ua)
        k4, l4 = f(tk + dt, xk + dt * k3, ua)
        xk = xk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q = q + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        tk = tk + dt
    step = ca.Function("step", [ta, xa, ua, h], [xk, q])

    n_vec = intervals
    free_tf = p.final_time is None
    tf_var, tf_fixed = None, 0.0
    if p.final_time is None:
        tf_var = ca.MX.sym("tf")
    else:
        tf_fixed = float(substitute(sp.sympify(p.final_time), subs))
    tf_e = tf_var if tf_var is not None else tf_fixed
    x_mat = [ca.MX.sym(f"X{k}", n) for k in range(n_vec + 1)]
    u_mat = [ca.MX.sym(f"U{k}", m) for k in range(n_vec)]
    hh = (tf_e - t0) / n_vec
    cons, clo, chi = [], [], []
    cost = 0
    for k in range(n_vec):
        xn, qk = step(t0 + k * hh, x_mat[k], u_mat[k], hh)
        cons.append(x_mat[k + 1] - xn)
        clo += [0.0] * n
        chi += [0.0] * n
        cost = cost + qk
    if g is not None:
        for k in range(n_vec + 1):
            cons.append(g(t0 + k * hh, x_mat[k]))
            clo += [-np.inf] * len(gx)
            chi += [0.0] * len(gx)
    psi_e, phi_e = e_mat(tf_e, x_mat[n_vec])
    if psi:
        cons.append(psi_e)
        clo += [0.0] * len(psi)
        chi += [0.0] * len(psi)
    cost = cost + phi_e

    w = (([tf_var] if tf_var is not None else []) + [v for pair in zip(x_mat[:-1], u_mat, strict=True) for v in pair]
         + [x_mat[n_vec]])
    wlo, whi, w0 = [], [], []
    if guess is not None:
        tg, xg, ug = (np.asarray(a, float) for a in guess)
        span = tg[-1] - tg[0]
        tf_guess = float(span + t0) if free_tf else tf_guess
        sg = (tg - tg[0]) / (tg[-1] - tg[0])
        sn = np.arange(n_vec + 1) / n_vec
        xs = np.array([np.interp(sn, sg, xg[:, i]) for i in range(n)]).T
        sm = (np.arange(n_vec) + 0.5) / n_vec
        us = np.array([np.interp(sm, sg[:len(ug)] if len(ug) == len(sg) else np.linspace(0, 1, len(ug)), ug[:, i])
                       for i in range(m)]).T
    else:
        xa0 = np.array([0.0 if v is None else float(substitute(sp.sympify(v), subs)) for v in x0])
        xb0 = xa0.copy()
        for c in psi:       # x_i - value = 0 gives the final value
            syms = [s for s in p.states if c.has(s)]
            if len(syms) == 1 and sp.diff(c, syms[0]) == 1:
                xb0[p.states.index(syms[0])] = float(syms[0] - c)
        s = np.linspace(0, 1, n_vec + 1)[:, None]
        xs = xa0 + s * (xb0 - xa0)
        us = np.zeros((n_vec, m))
    tf0 = tf_guess if free_tf else tf_fixed
    if free_tf:
        wlo.append(tf_bounds[0])
        whi.append(tf_bounds[1])
        w0.append(tf0)
    for k in range(n_vec + 1):
        if k == 0:
            xl = [(-np.inf if v is None else float(substitute(sp.sympify(v), subs))) for v in x0]
            xh = [(np.inf if v is None else float(substitute(sp.sympify(v), subs))) for v in x0]
        else:
            xl, xh = [-np.inf] * n, [np.inf] * n
        wlo += xl
        whi += xh
        w0 += list(xs[k])
        if k < n_vec:
            wlo += list(lo)
            whi += list(hi)
            w0 += list(np.clip(us[k], lo, hi))
    nlp = {"x": ca.vertcat(*w), "f": cost, "g": ca.vertcat(*cons)}
    opts = {"ipopt.print_level": 5 if verbose else 0, "print_time": False,
            "ipopt.max_iter": 3000, "ipopt.tol": 1e-9, "ipopt.acceptable_tol": 1e-7,
            "ipopt.mu_strategy": "adaptive"}
    opts.update(options or {})
    solver = ca.nlpsol("direct", "ipopt", nlp, opts)
    start = _time.perf_counter()
    res = solver(x0=w0, lbx=wlo, ubx=whi, lbg=clo, ubg=chi)
    seconds = _time.perf_counter() - start
    stats = solver.stats()
    wv = np.asarray(res["x"]).reshape(-1)
    off = 1 if free_tf else 0
    tf = float(wv[0]) if free_tf else tf_fixed
    block = wv[off:off + n_vec * (n + m)].reshape(n_vec, n + m)
    xs = np.vstack([block[:, :n], wv[off + n_vec * (n + m):][None, :n]])
    us = block[:, n:]
    lam = np.asarray(res["lam_g"]).reshape(-1)
    k0 = n_vec * n
    ng = len(gx)
    tnodes = t0 + (tf - t0) * np.arange(n_vec + 1) / n_vec
    path_values = (np.array([np.asarray(g(tnodes[k], xs[k])).reshape(-1) * scales for k in range(n_vec + 1)])
                   if g is not None else np.zeros((n_vec + 1, 0)))
    path_mult = (lam[k0:k0 + (n_vec + 1) * ng].reshape(n_vec + 1, ng) / scales if gx else np.zeros((n_vec + 1, 0)))
    return DirectSolution(t=tnodes, x=xs, u=us, tf=tf, cost=float(res["f"]),
                          success=bool(stats.get("success")), status=str(stats.get("return_status")),
                          iterations=int(stats.get("iter_count", -1)), seconds=seconds,
                          path_values=path_values, path_multipliers=path_mult, names=names,
                          control_bounds=(lo, hi))
