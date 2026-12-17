"""The necessary conditions as records: the system, its arcs and its boundary conditions."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy as sp
from hybrid_variational_compiler import Graph

from auto_optimal_control.problem import OptimalControlProblem

if TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class SwitchingFunction:
    """A bang-bang control: ``u = upper`` where ``expr < 0``, ``lower`` where ``expr > 0``."""

    control: sp.Symbol
    expr: sp.Expr
    lower: sp.Expr
    upper: sp.Expr


@dataclass(frozen=True)
class SingularArc:
    """The extremal while switching function ``S`` of a bang-bang control vanishes.

    ``derivatives`` holds ``S, S', S''``, taken along the state-costate
    dynamics with the control left symbolic. ``S'`` does not involve the
    control; ``S'' = a + b u`` does (an order-1 arc, ``b != 0``), and
    ``S'' = 0`` gives the singular control ``u_s = -a / b`` (``control``,
    with the other controls at their laws). Along ``dynamics``, ``z' = F(u_s)``,
    ``S`` and ``S'`` stay constant, so an arc that enters with ``S = S' = 0``
    keeps them at zero; ``H`` is continuous at both junctions because
    ``S = 0`` there. ``legendre_clebsch`` is ``-dS''/du = -b``, which is
    ``>= 0`` along a minimizing singular arc (the generalized
    Legendre-Clebsch condition of Kelley, Kopp & Moyer, 1967). The control
    must also stay within its bounds; shooting reports both.
    """

    control: sp.Symbol
    derivatives: tuple[sp.Expr, ...]
    law: dict[sp.Symbol, sp.Expr]
    dynamics: tuple[sp.Expr, ...]
    hamiltonian: sp.Expr
    running_cost: sp.Expr
    legendre_clebsch: sp.Expr
    lower: sp.Expr
    upper: sp.Expr

    @property
    def junction(self) -> tuple[sp.Expr, sp.Expr]:
        """``(S, S')``: zero at the entry of the arc."""
        return self.derivatives[0], self.derivatives[1]


@dataclass(frozen=True)
class StateConstraint:
    """A path constraint ``g(t, x, p) <= 0`` after derivation.

    ``order`` is the number of time derivatives of ``g``, taken along the
    dynamics with the controls left symbolic, before a control appears.
    ``derivatives`` holds ``g, g', ..., g^(order)``; only the last depends on
    the controls. ``penalty`` is the weight of ``penalty / 2 * max(0, g)**2``
    in the running cost, or ``None``; ``barrier`` that of
    ``barrier * (-g)**(-BARRIER_POWER)``, or ``None``.
    """

    name: str
    expr: sp.Expr
    order: int
    derivatives: tuple[sp.Expr, ...]
    penalty: sp.Expr | None
    #: BoundaryArc, or None if exact arcs are not supported.
    boundary: "BoundaryArc | RiddenAtRunTime | None" = None
    unsupported: str = ""          # why not, when boundary is None
    barrier: sp.Expr | None = None

    @property
    def tangency(self) -> tuple[sp.Expr, ...]:
        """``N = (g, ..., g^(order-1))``: zero at the entry of a boundary arc."""
        return self.derivatives[:self.order]


@dataclass(frozen=True)
class BoundaryArc:
    """The extremal while a path constraint ``g = 0`` is active (riding the limit).

    ``g^(q) = 0`` along the arc fixes the control: ``control`` minimizes ``H``
    subject to it, and ``multiplier`` is the multiplier ``mu`` of
    ``H + mu g^(q)`` (indirect adjoining). ``dynamics`` is ``z' = F_b(t, z, p)``:
    ``x' = f(u_b)`` and ``lambda' = -d(H + mu g^(q))/dx`` at ``(u_b, mu)``.
    ``hamiltonian`` is ``H`` at ``u_b`` and ``running_cost`` is ``L`` there.
    At the entry, the costates jump by ``-dN/dx^T pi``; at the exit they are
    continuous, and ``H`` is continuous at both.

    The same equations hold for bounded controls, smooth (``H`` quadratic) or
    bang-bang (``H`` linear, so ``dH/du`` is the switching function): ``u_b``
    is then the control that rides the limit, which must lie within its
    bounds along the arc. ``bounds`` maps each bounded control to its
    ``(lower, upper)``; shooting reports how far ``u_b`` leaves them. When
    riding leaves a line of controls (one more control than limits) and
    ``H`` is quadratic, the bounds are kept instead: ``u_b`` is the best
    point of the line within them (:func:`clipped_on_line`), so a jerk can
    sit at its bound while the other rides the torque limit.

    An arc that rides several limits at once (:attr:`PontryaginSystem.boundary_sets`)
    adjoins each with its own multiplier: the controls and ``mu_i`` solve
    ``dH/du + sum mu_i dg_i^(q)/du = 0`` and every ``g_i^(q) = 0``;
    ``constraints`` lists the limits and ``multipliers`` their ``mu_i``.
    """

    control: dict[sp.Symbol, sp.Expr]
    multiplier: sp.Expr
    dynamics: tuple[sp.Expr, ...]
    hamiltonian: sp.Expr
    running_cost: sp.Expr
    bounds: dict[sp.Symbol, tuple[sp.Expr, sp.Expr]] | None = None
    constraints: tuple[int, ...] = ()        # for an arc riding several limits: their indices
    multipliers: tuple[sp.Expr, ...] = ()        # and one mu per limit (``multiplier`` is the first)


@dataclass(frozen=True)
class BoundaryConditions:
    """The shooting function of the TPBVP.

    ``residuals`` vanish at a solution. They are expressions in the boundary
    values ``z0 = (x0, lam0)`` at ``t0`` and ``zf = (xf, lamf)`` at ``tf`` (symbols
    named ``x(t_0)``, ``lam_x(t_f)``, ...), the
    terminal multipliers ``nu``, ``tf`` (a symbol when the final time is free,
    otherwise its fixed value) and the parameters.

    ``unknowns`` are ``x0 + lam0 + nu`` plus ``tf`` if it is free. ``zf``
    follows from them by integration, and ``len(residuals) == len(unknowns)``.
    Fixed initial states are among the unknowns, pinned by their ``initial``
    residuals; a shooting method may eliminate them.
    """

    t0: sp.Expr
    tf: sp.Expr
    x0: tuple[sp.Symbol, ...]
    lam0: tuple[sp.Symbol, ...]
    xf: tuple[sp.Symbol, ...]
    lamf: tuple[sp.Symbol, ...]
    nu: tuple[sp.Symbol, ...]
    unknowns: tuple[sp.Symbol, ...]
    residuals: tuple[sp.Expr, ...]
    initial: tuple[sp.Expr, ...]
    terminal: tuple[sp.Expr, ...]
    transversality: tuple[sp.Expr, ...]
    hamiltonian: tuple[sp.Expr, ...]


@dataclass(frozen=True)
class RidingSystem:
    """Boundary arcs of large limits, solved at run time (:mod:`~auto_optimal_control.kernels.riding`).

    Each limit is ``sign_of[c] * root + (terms free of the states)``, with
    ``roots[root_of[c]]`` a step of ``tape``: both limits on one torque share
    its root. A root of order ``q`` (``orders``) is ridden through its
    ``q``-th derivative, the first that involves the controls. The set of
    limits ridden is chosen when the kernels are called, so there is one
    kernel for all of them.
    """

    tape: Graph
    roots: tuple[int, ...]
    root_of: tuple[int, ...]
    sign_of: tuple[int, ...]
    orders: tuple[int, ...] = ()   # per root: the order of its limits (1 when empty)


class RiddenAtRunTime:
    """Stands in :attr:`StateConstraint.boundary` for a :class:`RidingSystem` arc."""


@dataclass(frozen=True)
class PontryaginSystem:
    """The necessary conditions of an optimal control problem.

    ``z = states + costates`` is the order of the augmented state vector,
    and ``params`` the order of the parameter vector.
    """

    problem: OptimalControlProblem
    time: sp.Symbol
    states: tuple[sp.Symbol, ...]
    costates: tuple[sp.Symbol, ...]
    controls: tuple[sp.Symbol, ...]
    params: tuple[sp.Symbol, ...]
    hamiltonian_full: sp.Expr      # H(t, x, lambda, u, p), controls left symbolic
    control_law: dict[sp.Symbol, sp.Expr]                   # control -> u*(t, x, lambda, p)
    switching_functions: "tuple[SwitchingFunction, ...]"    # per bang-bang control
    hamiltonian: sp.Expr           # H at u*
    running_cost: sp.Expr          # L at u*
    state_dynamics: tuple[sp.Expr, ...]        # x' at u*
    costate_dynamics: tuple[sp.Expr, ...]      # lambda' at u*
    boundary: BoundaryConditions
    path_constraints: "tuple[StateConstraint, ...]" = ()   # per path constraint
    penalty: sp.Expr = sp.S.Zero   # sum of the exterior penalties, part of L and H above
    barrier: sp.Expr = sp.S.Zero   # sum of the interior penalties, part of L and H above
    singular_arcs: tuple["SingularArc | None", ...] = ()      # per switching function: SingularArc, or None
    singular_unsupported: tuple[str, ...] = ()   # per switching function: why not, when None
    #: ``((constraint indices, BoundaryArc), ...)``: limits ridden at once.
    boundary_sets: tuple[tuple[tuple[int, ...], "BoundaryArc | None"], ...] = ()
    riding: "RidingSystem | None" = None          # RidingSystem: boundary arcs solved at run time, or None

    @property
    def z(self) -> tuple[sp.Symbol, ...]:
        """The states, then the costates."""
        return self.states + self.costates

    @property
    def dynamics(self) -> tuple[sp.Expr, ...]:
        """``z' = F(t, z, p)``."""
        return self.state_dynamics + self.costate_dynamics

    @property
    def is_autonomous(self) -> bool:
        """True if ``H`` does not depend on time, so it is constant along extremals."""
        return self.time not in self.hamiltonian.free_symbols

    def __repr__(self) -> str:
        return (f"<PontryaginSystem for {self.problem!r}: "
                f"{len(self.switching_functions)} switching functions, "
                f"{len(self.path_constraints)} path constraints, "
                f"{len(self.boundary.unknowns)} shooting unknowns>")
