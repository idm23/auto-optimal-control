"""Low-thrust transfers between orbits around a body, on the dynamics of
``analytical_astro_prop`` (the analytical-astro-prop package).

The states are the modified equinoctial elements ``p, f, g, h, k, L``
(:mod:`analytical_astro_prop.elements`) and the mass ``m``; the thrust direction ``u`` is a unit
vector in the radial / transverse / normal frame. Units are canonical
(:class:`analytical_astro_prop.CanonicalUnits`): ``mu = 1``, lengths in body radii, and the mass in
units of the initial mass, so ``T_max`` is the initial thrust acceleration in units of
surface gravity ``mu / R^2`` (9.80 m/s^2 for the Earth) and ``c`` the exhaust speed in
units of the circular speed at the surface (7.905 km/s).

The transfer starts from a given state (six elements, ``m = 1``) and ends on a target
orbit: its ``p, f, g, h, k`` given, the longitude ``L`` free (any phase). With
``free_node`` the target's node is free too: its ``p, f, g`` and inclination are given,
``h^2 + k^2 = h_f^2 + k_f^2`` (``tan^2(i/2)``), so an inclined raise under J2, whose
node regresses by degrees a day, need not hold it.

A ``perturbation`` adds an acceleration of the time and the elements (and of the
mass, for forces on the spacecraft's surface), such as the force models of
``analytical_astro_prop`` (:func:`auto_optimal_control.orbit_forces.perturbation`),
weighted by a parameter ``w``: from the zonal problem (``w = 0``) a solution continues
to the perturbed one (``J_n = 0``, ``w = 1``).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import sympy as sp
from analytical_astro_prop import equinoctial
from analytical_astro_prop.forces import Gravity

from auto_optimal_control.problem import Box, OptimalControlProblem, UnitVector

if TYPE_CHECKING:
    from hybrid_variational_compiler.symbolic import Outlined

ELEMENTS = ("p", "f", "g", "h", "k", "L")


def low_thrust_transfer(
    *,
    objective: str = "time",
    zonal_degree: int = 2,
    free_node: bool = False,
    perturbation: "Callable[..., list[sp.Expr | Outlined]] | None" = None,
    target: str = "osculating",
    name: str | None = None,
) -> OptimalControlProblem:
    """A low-thrust orbit transfer.

    ``objective`` is ``"time"`` (thrust always on at ``T_max``, minimize ``t_f``) or
    ``"fuel"`` (a throttle ``delta in [0, 1]``, minimize the propellant
    ``int T_max delta / c`` over a fixed ``t_f``). ``zonal_degree`` adds the body's zonal
    harmonics ``J_2 .. J_degree`` as parameters (1: a point mass); setting them to zero
    gives the two-body problem from the same compiled kernels.

    params: ``T_max, c``, the zonal ``J_n``, the initial elements ``p_0 .. L_0``, the
    target's ``p_f, f_f, g_f, h_f, k_f``, then ``t_f`` for ``"fuel"``, then ``w`` with a
    ``perturbation``: ``accel(t, (p, f, g, h, k, L))`` giving the radial, transverse and
    normal components of an acceleration (canonical units) as SymPy expressions; with a
    true ``mass_dependent`` attribute it is called ``accel(t, elements, m)``, the mass
    ``m`` in units of the initial mass. Its ``name`` attribute, if any, names the
    problem's kernels with it, and its ``kinks`` method, if any (the time and the
    elements), gives the problem's kinks.

    ``target`` is ``"osculating"`` (the final elements are the target's) or ``"mean"``:
    the final elements' mean, to first order in the forces
    (:func:`auto_optimal_control.averaged.mean_elements`, of the zonal terms and the
    perturbation, which then must come from
    :func:`auto_optimal_control.orbit_forces.perturbation`), are the target's: the orbit
    the spacecraft is left on, not the point it arrives at. ``"zonal_mean"`` takes the mean
    of the zonal terms alone (the conventional mean elements), with their own parameters
    ``Jbar_2 .. Jbar_degree``, last: the target then stays put, and smooth, while a
    continuation moves ``J_n`` and ``w`` (a perturbation's field may hold the zonal terms),
    and the forces' kinks (eclipses, the atmosphere's tables) stay out of it.

    Parameters
    ----------
    objective : str, default 'time'
        ``"time"`` or ``"fuel"``.
    zonal_degree : int, default 2
        Highest zonal harmonic (1: a point mass).
    free_node : bool, default False
        Leave the target's node free: only its inclination is fixed.
    perturbation : Callable[..., list[sp.Expr | Outlined]] | None, default None
        Other accelerations, weighted by the parameter ``w``.
    target : str, default 'osculating'
        ``"osculating"``, ``"mean"`` or ``"zonal_mean"``: what the final elements are compared with.
    name : str | None, default None
        Name of the problem (default: from the options).

    Returns
    -------
    OptimalControlProblem
        The problem.

    Raises
    ------
    ValueError
        For an unknown ``objective`` or ``target``.
    TypeError
        If a mean target is asked for with a perturbation that has no graph.
    """
    if objective not in ("time", "fuel"):
        raise ValueError(f"objective is 'time' or 'fuel', not {objective!r}")
    t = sp.Symbol("t", real=True)
    p = sp.Symbol("p", positive=True)
    f, g, h, k, ell = sp.symbols("f g h k L", real=True)
    m = sp.Symbol("m", positive=True)
    u = sp.symbols("u_r u_t u_n", real=True)
    thrust_, c = sp.symbols("T_max c", positive=True)
    zonals = {n: sp.Symbol(f"J_{n}", real=True) for n in range(2, zonal_degree + 1)}
    x0 = sp.symbols(" ".join(e + "_0" for e in ELEMENTS), real=True)
    xf = sp.symbols(" ".join(e + "_f" for e in ELEMENTS[:5]), real=True)
    params = [thrust_, c, *zonals.values(), *x0, *xf]
    controls, sets = list(u), [UnitVector(u)]
    if objective == "fuel":
        delta = sp.Symbol("delta", real=True)
        tf = sp.Symbol("t_f", positive=True)
        controls, sets = [*u, delta], [UnitVector(u), Box(delta, 0, 1)]
        params.append(tf)
        throttle, cost, final_time = delta, thrust_ * delta / c, tf
    else:
        throttle, cost, final_time = 1, 1, None
    gravity = Gravity(1, 1 if zonals else None, zonals)
    accel = thrust_ * throttle / m
    thrust = [accel * ui for ui in u]
    kinks = []
    if perturbation is not None:
        w = sp.Symbol("w", real=True)
        params.append(w)
        from auto_optimal_control.orbit_forces import ForcePerturbation
        forces = perturbation if isinstance(perturbation, ForcePerturbation) else None
        mass = (m,) if forces is not None and forces.mass_dependent else ()
        thrust = [a + w * d for a, d in zip(thrust, perturbation(t, (p, f, g, h, k, ell), *mass), strict=True)]
        if forces is not None:
            kinks = forces.kinks(t, (p, f, g, h, k, ell))
    rates = equinoctial(gravity, (p, f, g, h, k, ell), thrust)
    name = name or f"low_thrust_{objective}" + (f"_j{zonal_degree}" if zonals else "_two_body")
    if perturbation is not None and name is not None:
        from auto_optimal_control.orbit_forces import ForcePerturbation
        name += "_" + (perturbation.name if isinstance(perturbation, ForcePerturbation) else "perturbed")
    if target not in ("osculating", "mean", "zonal_mean"):
        raise ValueError(f"target is 'osculating', 'mean' or 'zonal_mean', not {target!r}")
    final = (p, f, g, h, k)
    if target == "mean":
        from auto_optimal_control.averaged import mean_elements
        from auto_optimal_control.orbit_forces import ForcePerturbation
        if perturbation is not None and not isinstance(perturbation, ForcePerturbation):
            raise TypeError("a mean target averages a ForcePerturbation, not a plain callable")
        final = mean_elements((p, f, g, h, k, ell), t, m, zonal_degree=zonal_degree, perturbation=perturbation,
                              w=sp.Symbol("w", real=True))
        name += "_mean_target"
    elif target == "zonal_mean":
        from auto_optimal_control.averaged import mean_elements
        from auto_optimal_control.orbit_forces import ForcePerturbation
        jbar = {n: sp.Symbol(f"Jbar_{n}", real=True) for n in zonals}
        params.extend(jbar.values())
        final = mean_elements((p, f, g, h, k, ell), t, m, zonal_degree=zonal_degree, zonal=jbar,
                              graph=perturbation.graph if isinstance(perturbation, ForcePerturbation) else None)
        name += "_zonal_mean_target"
    if free_node:
        name += "_free_node"
        terminal = [final[3] ** 2 + final[4] ** 2 - (xf[3] ** 2 + xf[4] ** 2)]
        pairs = zip(final[:3], xf[:3], strict=True)
    else:
        terminal, pairs = [], zip(final, xf, strict=True)
    if target != "osculating":
        final_state = {}
        terminal = [e - v for e, v in pairs] + terminal
    else:
        # The osculating elements are the states themselves.
        final_state = {s: v for s, v in pairs if isinstance(s, sp.Symbol)}
    return OptimalControlProblem(
        name=name, time=t, states=[p, f, g, h, k, ell, m], controls=controls, params=params,
        dynamics=[*rates, -thrust_ * throttle / c], running_cost=cost,
        initial_state=[*x0, 1], final_state=final_state, terminal_constraints=terminal,
        final_time=final_time, control_sets=sets, kinks=kinks)
