"""The objects the structure lemmas are stated in, and oracles that check their conclusions.

The lemmas of ``docs/notes/structure_certificates.md`` are about a few quantities
of an order-1 limit ``g(x) <= 0`` of a problem whose dynamics are affine in the
controls with a constant control matrix ``G`` (certificate C1) and whose running
cost has a constant Hessian ``R`` in the controls (C2). Then

    dg/dt = a(x)^T u + d(x),   a = G^T grad g,   d = grad g . f(x, 0),

and with a box of controls (centre ``m``, half-widths ``r``):

- the holdability margin ``m(x) = sum_k |a_k| r_k - |a^T m + d|`` (Lemma I: an
  arc lies where it is ``>= 0``);
- ``alpha = 1 / (a^T R^-1 a)``, with ``mu_ride = alpha * dg/dt`` under the free
  law when the controls are interior (Lemma E, step 3);
- the rate under the free law, which vanishes at every junction (Lemma J).

:class:`LimitObjects` computes them from the kernels (``grad g``, the control law
and its bounds) and from ``G`` and ``R``, taken from the problem's SymPy
expressions, so a lemma's statement and its code use the same objects.
:func:`check` runs the oracles on a path or exact solution: it returns, per lemma,
how many of its conclusions fail there.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.symbolic.system import PontryaginSystem

#: ``(G(p), R(p), f0(t, x, p), n_states, n_controls)``: the symbolic parts, lambdified.
Parts = tuple[Callable[..., ArrayLike], Callable[..., ArrayLike], Callable[..., ArrayLike], int, int]

# The symbolic parts of LimitObjects, per Pontryagin system: lambdified once, since the
# route builds a LimitObjects for every check (a route step can make several).
_SYMBOLIC: dict[int, "tuple[PontryaginSystem, Parts | ValueError]"] = {}


def _symbolic_parts(sysm: "PontryaginSystem") -> Parts:
    """``(G(p), R(p), f0(t, x, p), n_states, n_controls)`` of ``sysm``'s problem: the
    control matrix, the cost's Hessian in the controls and the drift. Raises ValueError
    when ``G`` or ``R`` is not constant (certificates C1, C2)."""
    key = id(sysm)
    hit = _SYMBOLIC.get(key)
    if hit is not None and hit[0] is sysm:
        if isinstance(hit[1], ValueError):
            raise hit[1]
        return hit[1]
    prob = sysm.problem
    x, u = list(prob.states), list(prob.controls)
    f = sp.Matrix(prob.dynamics)
    g_mat = f.jacobian(u)
    hess = sp.hessian(sp.sympify(prob.running_cost), u)
    if any(e.free_symbols & set(x) for e in g_mat):
        out = ValueError("the control matrix is not constant (certificate C1)")
    elif any(e.free_symbols & set(x) | e.free_symbols & set(u) for e in hess):
        out = ValueError("the cost's Hessian in the controls is not constant (C2)")
    else:
        args = list(sysm.params)
        out = (sp.lambdify(args, g_mat, "numpy"), sp.lambdify(args, hess, "numpy"),
               sp.lambdify([prob.time, x, args], f.subs(dict.fromkeys(u, 0)), "numpy"),
               len(x), len(u))
    _SYMBOLIC[key] = (sysm, out)
    if isinstance(out, ValueError):
        raise out
    return out


class LimitObjects:
    """``a``, ``d``, the margin, ``alpha`` and the free rate of each limit, at ``(t, z)``.

    ``kernels`` are the ones the shooting uses, ``params`` their parameter vector."""

    def __init__(self, kernels: "Kernels", params: ArrayLike) -> None:
        self.k, self.p = kernels, np.asarray(params, dtype=float)
        g_fn, r_fn, self._f0, nx, nu = _symbolic_parts(kernels.system)
        self.G = np.array(g_fn(*self.p), dtype=float).reshape(nx, nu)
        self.R = np.array(r_fn(*self.p), dtype=float).reshape(nu, nu)
        self.n = nx

    def grad(self, c: int, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """The limit's gradient ``dg_c/dx``.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.

        Returns
        -------
        NDArray[np.float64]
            The gradient.
        """
        _, n_x, _, _ = self.k.tangency_gradient(c, t, z, self.p)
        return np.asarray(n_x[0], dtype=float)[:self.n]

    def rate_parts(self, c: int, t: float, z: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """``(a, d)`` with ``dg_c/dt = a^T u + d``.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.

        Returns
        -------
        tuple[NDArray[np.float64], float]
            ``a`` and ``d``.
        """
        gx = self.grad(c, t, z)
        f0 = np.asarray(self._f0(t, list(z[:self.n]), list(self.p)), dtype=float).reshape(-1)
        return self.G.T @ gx, float(gx @ f0)

    def curvature(self, c: int, t: float, z: NDArray[np.float64], u: ArrayLike) -> float:
        """``d2g_c/dt2`` for a limit of order 2.

        ``g'`` is free of the controls there, so ``g'' = grad(g') . (f0 + G u)``.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.
        u : ArrayLike
            The control.

        Returns
        -------
        float
            The second derivative.
        """
        _, n_x, _, _ = self.k.tangency_gradient(c, t, z, self.p)
        grad1 = np.asarray(n_x[1], dtype=float)[:self.n]
        f0 = np.asarray(self._f0(t, list(z[:self.n]), list(self.p)), dtype=float).reshape(-1)
        return float(grad1 @ (f0 + self.G @ np.asarray(u, dtype=float)))

    def margin(self, c: int, t: float, z: NDArray[np.float64]) -> float:
        """By how much the controls' bounds can make ``dg_c/dt`` zero, negative when they cannot.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.

        Returns
        -------
        float
            The margin.
        """
        a, d = self.rate_parts(c, t, z)
        lo, hi = (np.asarray(b, dtype=float) for b in self.k.control_bounds(t, z, self.p))
        mid, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
        return float(np.abs(a) @ rad - abs(a @ mid + d))

    def alpha(self, c: int, t: float, z: NDArray[np.float64]) -> float:
        """``1 / (a^T R^-1 a)``, with ``a = d(dg_c/dt)/du`` and ``R`` the running cost's Hessian in the controls.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.

        Returns
        -------
        float
            Its value.
        """
        a, _ = self.rate_parts(c, t, z)
        return float(1.0 / (a @ np.linalg.solve(self.R, a)))

    def free_rate(self, c: int, t: float, z: NDArray[np.float64]) -> tuple[float, bool]:
        """``dg_c/dt`` under the free control law.

        Parameters
        ----------
        c : int
            Index of the limit.
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.

        Returns
        -------
        tuple[float, bool]
            The rate, and whether that control is strictly inside its bounds.
        """
        a, d = self.rate_parts(c, t, z)
        u = np.asarray(self.k.control(t, z, self.p), dtype=float).reshape(-1)
        lo, hi = (np.asarray(b, dtype=float) for b in self.k.control_bounds(t, z, self.p))
        interior = bool(np.all((u - lo > 1e-9 * (1 + abs(lo))) & (hi - u > 1e-9 * (1 + abs(hi)))))
        return float(a @ u + d), interior


@dataclass
class LemmaFailures:
    """Per lemma, how many of its conclusions fail on a solution (see :func:`check`)."""

    #: Lemma H: mu >= 0 and does not rise on an arc.
    h: int = 0
    #: Lemma I: the margin is >= 0 on an arc.
    i: int = 0
    #: Lemma J: the free law's rate vanishes at each entry (before) and exit (after).
    j: int = 0
    #: Lemma E: mu = alpha * free rate on an arc where the free law is interior.
    e: int = 0

    def failed(self) -> tuple[str, ...]:
        """The lemmas with a failing conclusion, by letter."""
        return tuple(name for name, n in (("H", self.h), ("I", self.i), ("J", self.j), ("E", self.e)) if n)


def check(
    shoot: "MultiArcShooting | SingleShooting", v: NDArray[np.float64], n_points: int = 401,
) -> LemmaFailures:
    """Count how many of each lemma's conclusions fail on a solution.

    Only arcs of a single order-1 limit are checked, and nothing on a
    ``SingleShooting``.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        Its solved unknowns.
    n_points : int, default 401
        Samples per arc.

    Returns
    -------
    LemmaFailures
        The failures, by lemma.
    """
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting

    out = LemmaFailures()
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return out
    try:
        obj = LimitObjects(shoot.kernels, shoot.params)
    except ValueError:
        return out
    k, p = shoot.kernels, shoot.params
    d = shoot.diagnostics(v)
    order1 = [q == 1 for kind, _, q in shoot.arcs if kind == "boundary"]
    for o, (lo, hi), rise in zip(order1, d.boundary_mu, d.boundary_mu_rise, strict=True):
        if o and (lo < -1e-7 * max(1.0, abs(hi)) or rise > 1e-6 * max(1.0, abs(hi))):
            out.h += 1
    _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False)
    span = max(segs[-1][3] - shoot.t0, 1e-12)
    for j, (kind, aid, ta, tb, za, _flags, r) in enumerate(segs):
        if kind != "boundary" or aid is None or aid >= k.N_CONSTRAINTS or k.CONSTRAINT_ORDERS[aid] != 1:
            continue
        c = aid
        scale = max(1.0, np.abs(obj.rate_parts(c, ta, za)[0]).sum())
        # J: tangential at the junctions with free arcs.
        if j > 0 and segs[j - 1][0] is None:
            zb = segs[j - 1][6].z
            if abs(obj.free_rate(c, ta, zb)[0]) > 1e-5 * scale:
                out.j += 1
        if j + 1 < len(segs) and segs[j + 1][0] is None:
            ze = r.z
            if abs(obj.free_rate(c, tb, ze)[0]) > 1e-5 * scale:
                out.j += 1
        # I and E along the arc.
        m = max(int(n_points * (tb - ta) / span), 5)
        z = np.asarray(za, dtype=float)[:2 * obj.n]
        times = np.linspace(ta, tb, m)
        t_prev, bad_i, bad_e = ta, False, False
        for t in times[1:-1]:
            try:
                o = shoot.options
                z = np.asarray(k.propagate_boundary(c, t_prev, z, t, p, method=o.method, rtol=o.rtol,
                                                    atol=o.atol).z, dtype=float)[:2 * obj.n]
            except RuntimeError:
                break
            t_prev = t
            if obj.margin(c, t, z) < -1e-7 * scale:
                bad_i = True
            rate, interior = obj.free_rate(c, t, z)
            if interior:
                mu = float(np.atleast_1d(k.boundary_multiplier(c, t, z, p))[0])
                expect = obj.alpha(c, t, z) * rate
                if abs(mu - expect) > 1e-6 * max(1.0, abs(mu), abs(expect)):
                    bad_e = True
        out.i += bad_i
        out.e += bad_e
    return out
