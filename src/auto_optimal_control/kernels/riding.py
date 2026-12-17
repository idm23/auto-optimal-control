"""One kernel for every set of limits ridden at once, solved at run time.

Generating an arc's kernels symbolically needs its controls and multipliers in
closed form, once per set of limits. A six-joint arm has 728 sets, each with
the inverse of a matrix of mass-matrix entries in it. But the equations are
linear in the controls and multipliers, so C can solve them where they are
needed. For limits of order ``q_i``, ``g_i^(q_i) = A_i(x) u + b_i(x)`` (a torque
limit with jerk control has order 1, a rate limit 2, a position limit 3), and a Hamiltonian
quadratic in ``u`` with ``d2H/du2 = R``::

    [ R  A^T ] [ u  ]     [ -dH/du at u = 0 ]
    [ A  0   ] [ mu ]  =  [ -b              ]

and the arc's Jacobian differentiates that system: with ``y = (u, mu)`` and
``r(z, y) = 0`` the equations above, ``dy/dz = -K^-1 dr/dz``.

Bounds on the controls make this a small quadratic program: strictly convex, so
its solution is unique and a function of ``z``. It is found by holding controls at
their bounds and solving the same system with those rows added, until the controls are
in bounds and the bounds' multipliers have the right signs. A held control does not
move with ``z``, so the rule for ``dy/dz`` is unchanged.

Everything about the limits comes from steps of a
:class:`hybrid_variational_compiler.Graph`, the tape of of their state parts, the
*roots* (``tau`` for both ``tau - tau_max`` and ``-tau - tau_max``): the rate along the dynamics in one forward pass,
its gradient in one reverse pass, and the second derivatives of
``sum_k mu_k h_k^(q_k)``, one scalar however many limits are active.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import sympy as sp

from auto_optimal_control.kernels.functions import CFunction
from auto_optimal_control.kernels.riding_flow import flow, values
from auto_optimal_control.kernels.riding_gradients import parameter_gradients, state_gradients
from auto_optimal_control.kernels.riding_linear import dense_solver, diagonal_solver
from auto_optimal_control.kernels.riding_parts import small_functions, tape_parts
from auto_optimal_control.kernels.riding_search import active_set_search, held_set_events
from auto_optimal_control.kernels.riding_sets import riding_shape, set_tables

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

    from auto_optimal_control.symbolic.system import PontryaginSystem


def riding_kernels(
    pmp: "PontryaginSystem", p: str, mapping: Mapping[sp.Symbol, sp.Symbol], rewriter: "Rewriter | None" = None,
) -> tuple[list[CFunction], str, str]:
    """The C of ``P_riding_*`` and the small symbolic functions it calls.

    Parameters
    ----------
    pmp : PontryaginSystem
        A system whose arcs are ridden at run time.
    p : str
        The functions' prefix.
    mapping : mapping
        The problem's symbols as the functions' arguments.
    rewriter : hybrid_variational_compiler.rewrite.Rewriter, optional
        Finds cheaper programs for the tape's steps.

    Returns
    -------
    tuple
        ``(functions, tape, text)``: the functions to render with the others, the tape's parts
        to place before them, and the riding's own text to place after.
    """
    shape = riding_shape(pmp, p)
    functions = small_functions(pmp, p, mapping)
    parts, costs = tape_parts(pmp, p, mapping, rewriter)
    text = "".join([
        set_tables(pmp, shape, costs),
        diagonal_solver(shape),
        dense_solver(shape),
        active_set_search(shape),
        held_set_events(shape),
        flow(shape),
        parameter_gradients(shape),
        values(shape),
        state_gradients(shape),
    ])
    return functions, "\n\n".join(parts), text
