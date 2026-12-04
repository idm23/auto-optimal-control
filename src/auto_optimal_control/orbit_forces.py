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
"""

import numpy as np
import sympy as sp
from analytical_astro_prop.elements import equinoctial_frame, symbolic_equinoctial_to_cartesian
from analytical_astro_prop.propagation import STATES, Propagator

# The input that stands for the transfer's time while the forces' own time input,
# also named "t" (seconds since the epoch), is replaced.
_TIME = "_transfer_time"


def segments(propagator, t0, t1):
    """The propagator's segments ``(t_a, t_b)`` (seconds since its epoch) covering
    ``[t0, t1]``, in order."""
    out, t = [], float(t0)
    while True:
        a, b = propagator.segment(t)
        out.append((a, b))
        if b >= t1:
            return out
        t = b


def perturbation(forces, epoch, horizon, units, rotation=None, name="forces"):
    """The forces' acceleration as a perturbation of a low-thrust transfer.

    ``forces`` are force models of ``analytical_astro_prop`` (in km and s, in the GCRF),
    without the central body's point mass, which the transfer has; ``epoch`` (an
    :class:`~analytical_astro_prop.timescales.Epoch`) is the transfer's ``t = 0``;
    ``horizon`` (seconds) bounds the times the transfer may reach (past it the last
    segment's series are extrapolated); ``units`` are the transfer's
    :class:`~analytical_astro_prop.CanonicalUnits`; ``rotation`` (3 x 3, ``x_frame = Q @
    x_gcrf``) is the transfer's frame, the GCRF by default.

    Returns ``accel(t, elements)``: given the transfer's time and modified equinoctial
    elements (SymPy symbols), the radial, transverse and normal components of the
    acceleration in canonical units, as SymPy expressions of them.
    """
    prop = Propagator(forces, epoch=epoch, name=name)
    model, g = prop.model, prop.graph
    accel = list(prop.system.rates[3:])
    guards = [int(e.guard) for e in model.events]
    n = len(accel)
    # the data per segment, as functions of the time over the horizon
    mapping, segs = {}, []
    if model.params:
        segs = segments(prop, 0.0, horizon)
        values = np.array([model.values(a, b) for a, b in segs])
        for j, pname in enumerate(model.params):
            step = g.const(values[-1, j])
            for (_, b), row in zip(reversed(segs[:-1]), reversed(values[:-1])):
                # the earlier segment's value where t < b
                step = g.select(g.sub(model.t, g.const(b)), step, g.const(row[j]))
            mapping[pname] = step
        accel = g.substitute(accel + guards, mapping)
        accel, guards = accel[:n], accel[n:]
    # the state from the elements, in km and km/s in the GCRF, and the time in seconds
    el = sp.symbols("p f g h k L", real=True)
    t = sp.Symbol(_TIME, real=True)
    pos, vel = symbolic_equinoctial_to_cartesian(*el, 1)
    Q = sp.Matrix(np.eye(3) if rotation is None else np.asarray(rotation, float))
    pos, vel = Q.T * pos * units.length, Q.T * vel * units.speed
    steps = {"t": g.from_sympy(t * units.time)}
    steps.update({s: g.from_sympy(e) for s, e in zip(STATES, [*pos, *vel])})
    accel = g.substitute(accel + guards, steps)
    accel, guards = accel[:n], accel[n:]
    # its radial, transverse and normal components, canonical
    fh, gh, wh = equinoctial_frame(el[3], el[4])
    L = el[5]
    basis = [sp.cos(L) * fh + sp.sin(L) * gh, -sp.sin(L) * fh + sp.cos(L) * gh, wh]
    rtn = []
    for e in basis:
        e = Q.T * e / units.acceleration
        acc = g.zero
        for c, a in zip(e, accel):
            acc = g.add(acc, g.mul(g.from_sympy(c), a))
        rtn.append(acc)

    def at(time, elements):
        symbols = {_TIME: time, **{s.name: x for s, x in zip(el, elements)}}
        return [g.outlined(i, symbols) for i in rtn]

    def kinks(time, elements):
        """The guards of the perturbation's kinks and jumps: the segments' ends inside
        the horizon (in the transfer's time), then the forces' own events."""
        symbols = {_TIME: time, **{s.name: x for s, x in zip(el, elements)}}
        ends = [time - sp.Float(b / units.time) for _, b in segs[:-1]]
        return ends + [g.outlined(i, symbols) for i in guards]
    at.kinks = kinks
    at.graph, at.steps, at.propagator, at.name = g, rtn, prop, name
    return at
