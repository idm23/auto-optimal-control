"""analytical-astro-prop's force models as the perturbation of a low-thrust transfer.

:func:`perturbation` turns force models of ``analytical_astro_prop`` (a gravity field
turning with the Earth, the Sun and Moon, drag, radiation pressure, ...) into the
perturbing acceleration of :func:`auto_optimal_control.orbits.low_thrust_transfer`:
three SymPy expressions, its radial, transverse and normal components in canonical
units, as functions of the time and the modified equinoctial elements.

They are steps of the forces' own graph (a :class:`hybrid_variational_compiler.Graph`),
standing in the expressions as :class:`~hybrid_variational_compiler.symbolic.Outlined`
atoms: never written out, differentiated exactly on the graph, and recorded back on it
by code generation. The forces' data that change with the date (the Earth's
orientation, the ephemerides, the space weather) come as numbers per segment of time
(:meth:`analytical_astro_prop.propagation.Model.segment_data`); over the transfer's
``horizon`` they become functions of the time, a choice among the segments the horizon
crosses, so that the dynamics are an ordinary function of ``(t, x, p)``. The series
fitted on neighbouring segments agree where they meet, to rounding, but some data jump
there (the space weather), and some forces have kinks of their own (a density table's
edges, a shadow's boundary): the perturbation gives their guards, the problem's
``kinks``, so that the integration restarts its step at each.

The forces on the spacecraft's surface (drag, radiation pressure: those whose model has
a ``spacecraft`` of a given ``mass``) divide by its mass; their model holds the initial
mass, and the perturbation scales them by the transfer's mass state, ``1 / m``.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from analytical_astro_prop.elements import equinoctial_frame, symbolic_equinoctial_to_cartesian
from analytical_astro_prop.propagation import STATES, Propagator
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from analytical_astro_prop.constants import CanonicalUnits
    from analytical_astro_prop.propagation import Force, Model
    from analytical_astro_prop.timescales import Epoch
    from hybrid_variational_compiler.graph import Graph
    from hybrid_variational_compiler.symbolic import Outlined

# The input that stands for the transfer's time while the forces' own time input,
# also named "t" (seconds since the epoch), is replaced.
_TIME = "_transfer_time"


class _Recorded:
    """A force model whose acceleration's steps are kept as the propagator records
    them; it is the model otherwise."""

    def __init__(self, force: "Force") -> None:
        self.force = force
        #: The acceleration's steps, once recorded.
        self.steps: list[int] = []

    def on_graph(self, model: "Model") -> list[int]:
        self.steps = list(self.force.on_graph(model))
        return self.steps

    def __getattr__(self, name: str) -> object:
        return getattr(self.force, name)


def per_mass(force: "Force") -> bool:
    """Whether the force model's acceleration is a force divided by the spacecraft's
    mass (it has a ``spacecraft`` with a ``mass``).

    Parameters
    ----------
    force : Force
        The force model.

    Returns
    -------
    bool
        Whether it acts on the spacecraft's surface.
    """
    return getattr(getattr(force, "spacecraft", None), "mass", None) is not None


def segments(propagator: Propagator, t0: float, t1: float) -> list[tuple[float, float]]:
    """The propagator's segments ``(t_a, t_b)`` (seconds since its epoch) covering
    ``[t0, t1]``, in order.

    Parameters
    ----------
    propagator : Propagator
        The propagator.
    t0 : float
        Start of the interval, in seconds since its epoch.
    t1 : float
        End of the interval.

    Returns
    -------
    list[tuple[float, float]]
        The segments' ends.
    """
    out: list[tuple[float, float]] = []
    t = float(t0)
    while True:
        a, b = propagator.segment(t)
        out.append((a, b))
        if b >= t1:
            return out
        t = b


def perturbation(
    forces: "Sequence[Force]",
    epoch: "Epoch | None",
    horizon: float,
    units: "CanonicalUnits",
    rotation: ArrayLike | None = None,
    name: str = "forces",
) -> "ForcePerturbation":
    """The forces' acceleration as a perturbation of a low-thrust transfer.

    ``forces`` are force models of ``analytical_astro_prop`` (in km and s, in the GCRF),
    without the central body's point mass, which the transfer has; ``epoch`` (an
    :class:`~analytical_astro_prop.timescales.Epoch`) is the transfer's ``t = 0``;
    ``horizon`` (seconds) bounds the times the transfer may reach (past it the last
    segment's series are extrapolated); ``units`` are the transfer's
    :class:`~analytical_astro_prop.CanonicalUnits`; ``rotation`` (3 x 3, ``x_frame = Q @
    x_gcrf``) is the transfer's frame, the GCRF by default. The forces on the
    spacecraft's surface (:func:`per_mass`) give their acceleration at the transfer's
    initial mass.

    Returns ``accel(t, elements, m=1)``: given the transfer's time, modified equinoctial
    elements and mass (in units of the initial mass; SymPy symbols), the radial,
    transverse and normal components of the acceleration in canonical units, as SymPy
    expressions of them. It is ``mass_dependent`` when some force is on the surface.

    Parameters
    ----------
    forces : Sequence[Force]
        The force models.
    epoch : Epoch | None
        The transfer's ``t = 0``.
    horizon : float
        Latest time the transfer may reach, in seconds.
    units : CanonicalUnits
        The transfer's canonical units.
    rotation : ArrayLike | None, default None
        Rotation from the GCRF to the transfer's frame (default: none).
    name : str, default 'forces'
        Name of the perturbation.

    Returns
    -------
    ForcePerturbation
        The perturbation, called as ``accel(t, elements, m=1)``.

    Raises
    ------
    TypeError
        If a force's event has no guard on the graph.
    """
    forces = [_Recorded(f) if per_mass(f) else f for f in forces]
    prop = Propagator(forces, epoch=epoch, name=name)
    model, g = prop.model, prop.graph
    accel = list(prop.system.rates[3:])
    # the surface forces' sum, apart: the rest is the total less it
    surface = [f.steps for f in forces if isinstance(f, _Recorded)]
    if surface:
        total = [g.zero] * 3
        for steps in surface:
            total = [g.add(a, b) for a, b in zip(total, steps, strict=True)]
        accel = [*(g.sub(a, b) for a, b in zip(accel, total, strict=True)), *total]
    guards: list[int] = []
    for e in model.events:
        if not isinstance(e.guard, int):
            raise TypeError(f"the guard of {e.name!r} is not a step id")
        guards.append(e.guard)
    n = len(accel)
    # the data per segment, as functions of the time over the horizon
    mapping, segs = {}, []
    if model.params:
        segs = segments(prop, 0.0, horizon)
        values = np.array([model.values(a, b) for a, b in segs])
        for j, pname in enumerate(model.params):
            step = g.const(values[-1, j])
            for (_, b), row in zip(reversed(segs[:-1]), reversed(values[:-1]), strict=True):
                # the earlier segment's value where t < b
                step = g.select(g.sub(model.t, g.const(b)), step, g.const(row[j]))
            mapping[pname] = step
        accel = g.substitute(accel + guards, mapping)
        accel, guards = accel[:n], accel[n:]
    # the state from the elements, in km and km/s in the GCRF, and the time in seconds
    el = sp.symbols("p f g h k L", real=True)
    p_, f_, g_, h_, k_, l_ = el
    t = sp.Symbol(_TIME, real=True)
    pos, vel = symbolic_equinoctial_to_cartesian(p_, f_, g_, h_, k_, l_, 1)
    q = sp.Matrix(np.eye(3) if rotation is None else np.asarray(rotation, float))
    pos, vel = q.T * pos * units.length, q.T * vel * units.speed
    steps = {"t": g.from_sympy(t * units.time)}
    steps.update({s: g.from_sympy(e) for s, e in zip(STATES, [*pos, *vel], strict=True)})
    accel = g.substitute(accel + guards, steps)
    accel, guards = accel[:n], accel[n:]
    # its radial, transverse and normal components, canonical
    fh, gh, wh = equinoctial_frame(el[3], el[4])
    ell = el[5]
    basis = [sp.cos(ell) * fh + sp.sin(ell) * gh, -sp.sin(ell) * fh + sp.cos(ell) * gh, wh]
    def components(vector: Sequence[int]) -> list[int]:
        out = []
        for e in basis:
            e = q.T * e / units.acceleration
            acc = g.zero
            for c, a in zip(e, vector, strict=True):
                acc = g.add(acc, g.mul(g.from_sympy(c), a))
            out.append(acc)
        return out
    rtn = components(accel[:3])
    rtn_surface = components(accel[3:]) if surface else []

    ends = [float(b / units.time) for _, b in segs[:-1]]
    return ForcePerturbation(g, el, rtn, rtn_surface, guards, ends, prop, name)


class ForcePerturbation:
    """The forces' acceleration as a perturbation of a low-thrust transfer (made by
    :func:`perturbation`): called as ``accel(t, elements, m=1)``, it gives the radial,
    transverse and normal components as steps of ``graph`` (``steps``, outlined).
    ``mass_dependent`` when some force is on the spacecraft's surface."""

    def __init__(
        self,
        graph: "Graph",
        elements: tuple[sp.Symbol, ...],
        rtn: Sequence[int],
        rtn_surface: Sequence[int],
        guards: Sequence[int],
        ends: Sequence[float],
        propagator: Propagator,
        name: str,
    ) -> None:
        self.graph, self.propagator, self.name = graph, propagator, name
        self._elements, self._rtn, self._rtn_surface = elements, list(rtn), list(rtn_surface)
        self._guards, self._ends = list(guards), list(ends)
        self.steps = self._rtn + self._rtn_surface
        self.mass_dependent = bool(self._rtn_surface)

    def _symbols(self, time: sp.Symbol, elements: Sequence[sp.Symbol]) -> dict[str, sp.Symbol]:
        return {_TIME: time, **{s.name: x for s, x in zip(self._elements, elements, strict=True)}}

    def __call__(
        self, time: sp.Symbol, elements: Sequence[sp.Symbol], m: int | sp.Symbol = 1,
    ) -> "list[sp.Expr | Outlined]":
        """The acceleration's radial, transverse and normal components."""
        symbols = self._symbols(time, elements)
        out: list[sp.Expr | Outlined] = [self.graph.outlined(i, symbols) for i in self._rtn]
        if self._rtn_surface:
            out = [a + self.graph.outlined(i, symbols) / m for a, i in zip(out, self._rtn_surface, strict=True)]
        return out

    def kinks(self, time: sp.Symbol, elements: Sequence[sp.Symbol]) -> "list[sp.Expr | Outlined]":
        """The guards of the perturbation's kinks and jumps: the segments' ends inside
        the horizon (in the transfer's time), then the forces' own events.

        Parameters
        ----------
        time : sp.Symbol
            The transfer's time.
        elements : Sequence[sp.Symbol]
            The modified equinoctial elements.

        Returns
        -------
        list[sp.Expr | Outlined]
            The guards, each zero at its kink.
        """
        symbols = self._symbols(time, elements)
        ends: list[sp.Expr | Outlined] = [time - sp.Float(b) for b in self._ends]
        return ends + [self.graph.outlined(i, symbols) for i in self._guards]
