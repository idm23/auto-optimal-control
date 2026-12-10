"""A rideshare raise, optimal under J2, flown through the full force models.

    python benchmarks/full_force_raise.py OUT_DIR [--objective time fuel] [--cache DIR]
        [--export docs/_static/full_force_raise/data]

The transfer: from a circular orbit 400 km up at 53 degrees to one 550 km up, the node
free (:func:`auto_optimal_control.orbits.low_thrust_transfer` with ``free_node``), with
an electric thruster of 1 mN/kg (Isp 3000 s): in minimum time, and in minimum fuel with
``t_f`` 1.5 times the minimum time.

The frame: AOC's J2 acts about the problem frame's pole. ``--frame pole`` (the default)
poses the problem in the Earth's equator at the epoch: its pole the Earth's pole (ITRF's
z) then, its x axis GCRF's x made perpendicular to it, so the 53 degrees are to the
real equator and AOC's J2 is about the real pole (it moves 0.04 mdeg a day). ``--frame
gcrf`` poses it in the GCRF, whose pole is 0.15 degrees from the Earth's in 2026: J2
about the wrong axis, which turns the orbit's plane by 13 to 19 mdeg over the raise.

Step 1 (this script): AOC solves it under J2 (an indirect extremal, exact). Its thrust,
as a function of time (direction in the radial / transverse / normal frame, and
magnitude ``T delta / m``), is then flown open loop by ``analytical_astro_prop``'s
compiled propagator from the same initial state:

- under the same J2, in the problem frame (the check: it must land where AOC's
  extremal does);
- under the full models: EIGEN-6S 30 x 30 with the Earth's rotation, the Sun and Moon
  (DE440), NRLMSISE-00 drag with CSSI space weather, solar radiation pressure with
  the Earth's and the Moon's shadows, and the relativistic terms;
- under J2 plus each of those alone, to see which one moves the answer.

The miss is the final orbit's semi-major axis, eccentricity and inclination (in the
problem frame) against the J2 replay's, averaged over one more revolution coasting. ``--export`` writes the
page's data (``docs/full_force_raise.md``): the plan's path and each force set's
offset from it over the transfer.

Step 2 (``--resolve``): AOC solves the transfer again with every force above in its
dynamics (:func:`auto_optimal_control.orbit_forces.perturbation`, the forces' graph in
AOC's kernels), continued from the J2 extremal: ``J_2`` to zero while the forces'
weight ``w`` goes to one. Both plans are then flown through the forces AOC solved with
(AOC's point mass and the rest): the re-solved one must arrive on the target.
Drag and radiation pressure divide by the spacecraft's mass as the propellant burns,
in AOC (its mass state) as in the flights (the plan's mass).
"""

import argparse
import json
import logging
import math
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
from analytical_astro_prop import EARTH, CanonicalUnits, keplerian_to_equinoctial
from analytical_astro_prop.elements import cartesian_to_equinoctial, equinoctial_to_cartesian, equinoctial_to_keplerian
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control import rules
from auto_optimal_control.averaged import averaged_transfer, through_average
from auto_optimal_control.build import Trajectory
from auto_optimal_control.diagnostics import Json
from auto_optimal_control.homotopy import Homotopy, HomotopyResult, HomotopySuccess, reached
from auto_optimal_control.orbit_forces import ForcePerturbation, per_mass
from auto_optimal_control.orbits import low_thrust_transfer
from auto_optimal_control.shooting import ArcTrajectory, Tolerances

if TYPE_CHECKING:
    from analytical_astro_prop.propagation import Force, Model

logger = logging.getLogger(__name__)

UNITS = CanonicalUnits.of(EARTH)
R = EARTH.radius
G0 = 9.80665e-3                                   # km/s^2
C = 3000 * G0 / UNITS.speed                       # Isp 3000 s
T = 1e-6 / UNITS.acceleration                     # 1 mN/kg = 1e-6 km/s^2
FROM, TO, INCLINATION = 400.0, 550.0, 53.0       # km, km, degrees
EPOCH = (2026, 6, 1)                             # 0h UTC
FUEL_FACTOR = 1.5
TIGHT = Tolerances(rtol=1e-13, atol=1e-14)            # the trajectories' tolerances
# The spacecraft for drag and radiation pressure: 150 kg at the start, 1.5 m^2 (0.01 m^2/kg).
MASS, AREA, CD, CR = 150.0, 1.5, 2.2, 1.5


@dataclass(frozen=True, eq=False)
class TransferCase:
    """The raise for one objective: its parameters, end states and distributions."""

    objective: str
    params: list[float]
    x0: NDArray[np.float64]
    xf: NDArray[np.float64]
    tf_estimate: float
    costates: tuple[list[float], list[float]]
    final_time: tuple[float, float]


class Ends(TypedDict):
    """The final orbit against the target: its misses, its height and node."""

    a_km: float
    e: float
    i_deg: float
    a: float
    raan_deg: float


class Replay(Ends):
    """The plan flown under one force set: the final orbit (:class:`Ends`), its elements
    averaged over the next revolution, against the J2 replay's, and the seconds."""

    mean: dict[str, float]
    sec: float
    mean_vs_J2: dict[str, float]


class RaiseRow(TypedDict):
    """One objective's results (``results.json``)."""

    frame: str
    target: str
    solve_sec: float
    averaged: dict[str, Json] | None
    tf_days: float
    revolutions: float
    mass_final: float
    switches: int
    aoc_end: Ends
    replays: dict[str, Replay]
    resolve: NotRequired[dict[str, Json] | None]


def edelbaum(a0: float, af: float) -> float:
    return abs(a0 ** -0.5 - af ** -0.5)


def case(objective: str, tf: float | None = None) -> TransferCase:
    a0, af = (R + FROM) / R, (R + TO) / R
    i = math.radians(INCLINATION)
    x0 = keplerian_to_equinoctial(a0, 0.0, i, 0.0, 0.0, 0.0)
    xf = keplerian_to_equinoctial(af, 0.0, i, 0.0, 0.0, 0.0)[:5]
    est = edelbaum(a0, af) / T
    params = [T, C, EARTH.J[2], *x0, *xf]
    if objective == "fuel":
        if tf is None:
            raise ValueError("minimum fuel needs its final time")
        params.append(tf)
    return TransferCase(objective=objective, params=params, x0=np.asarray(x0, dtype=float),
                        xf=np.asarray(xf, dtype=float), tf_estimate=est,
                        costates=([-1 / T] * 7, [1 / T] * 7), final_time=(0.5 * est, 3 * est))


def homotopy(
    objective: str, cache: str | None, perturbation: ForcePerturbation | None = None,
    averaged: int | None = None, target: str = "osculating",
) -> Homotopy:
    """The solver of the transfer to an ``"osculating"``, ``"mean"`` or ``"zonal_mean"`` target; with
    ``averaged`` (a node count), of its averaged problem in mean elements
    (:func:`auto_optimal_control.averaged.averaged_transfer`)."""
    if averaged:
        # to a mean target, from the start's mean too: the averaged problem in mean elements
        # at both ends
        problem = averaged_transfer(objective=objective, zonal_degree=2, free_node=True,
                                    perturbation=perturbation, nodes=averaged,
                                    start="mean" if target == "mean" else "osculating")
    else:
        problem = low_thrust_transfer(objective=objective, zonal_degree=2, free_node=True,
                                      perturbation=perturbation, target=target)
    h = Homotopy(problem, cache_dir=None if cache is None else Path(cache))
    for r in rules.CENSUS_RULES:
        rules.set_rule(h, r, True)
    h.solve_seconds = h.active_set_seconds = 3600
    if h.bang_bang:
        _ = h.exact_kernels                # build the exact kernels now
    return h


# ------------------------------------------------------------------ the thrust, open loop


class Schedule:
    """AOC's thrust as a function of time (s from the start): the acceleration vector
    in RTN (km/s^2), interpolated piecewise (cubic) between the extremal's samples,
    with the throttle's switches as breaks; and the inverse of its mass, in units of
    the initial mass (:meth:`inverse_mass`)."""

    def __init__(self, tr: Trajectory | ArcTrajectory) -> None:
        from scipy.interpolate import CubicSpline
        t = np.asarray(tr.t) * UNITS.time
        z, u = np.asarray(tr.z), np.asarray(tr.u)
        throttle = u[:, 3] if u.shape[1] > 3 else np.ones(len(t))
        a = (T * UNITS.acceleration) * throttle / z[:, 6]
        acc = np.column_stack([u[:, :3] * a[:, None], 1 / z[:, 6]])
        # pieces between the throttle's switches, at their exact times (``switch_times``)
        # when the extremal gives them; each piece's spline extrapolates to its ends
        exact = np.sort(np.asarray(tr.switch_times if isinstance(tr, Trajectory) else [], float)) * UNITS.time
        if len(exact) == 0:
            on = throttle > 0.5
            exact = np.array([t[k] for k in range(1, len(t)) if on[k] != on[k - 1]])
        bounds = [float(t[0]), *exact, float(t[-1])]
        self.pieces: list[tuple[float, float, CubicSpline | None, NDArray[np.float64]]] = []
        for a_, b_ in pairwise(bounds):
            inside = (t > a_) & (t < b_)
            tt, aa = t[inside], acc[inside]
            keep = np.concatenate([[True], np.diff(tt) > 0])
            tt, aa = tt[keep], aa[keep]
            spline = CubicSpline(tt, aa, axis=0) if len(tt) > 3 else None
            self.pieces.append((a_, b_, spline, aa if len(aa) else np.zeros((1, 4))))
        self.switches = [float(s) for s in exact]
        self.tf = float(t[-1])

    def _at(self, ts: ArrayLike) -> NDArray[np.float64]:
        ts = np.atleast_1d(ts)
        out = np.zeros((4, len(ts)))
        for j, t in enumerate(ts):
            for a, b, spline, aa in self.pieces:
                if a <= t <= b:
                    out[:, j] = spline(t) if spline is not None else aa[0]
                    break
        return out

    def __call__(self, ts: ArrayLike) -> NDArray[np.float64]:
        return self._at(ts)[:3]

    def inverse_mass(self, ts: ArrayLike) -> NDArray[np.float64]:
        """Outside the transfer, the mass it starts or ends with: it coasts after."""
        return self._at(np.clip(np.atleast_1d(ts), self.pieces[0][0], self.tf))[3:]


class ScheduledThrust:
    """An AAP force model: the schedule's RTN acceleration, as Chebyshev series over
    cells of ``cell`` seconds (and the segments cut at its switches)."""

    def __init__(self, schedule: Schedule, cell: float = 300.0, degree: int = 14) -> None:
        self.schedule, self.cell, self.degree = schedule, cell, degree

    def on_graph(self, model: "Model") -> list[int]:
        import hybrid_variational_compiler as hvc
        from analytical_astro_prop.atmosphere import _nodes
        for s in self.schedule.switches:
            model.add_breakpoint(s)
        model.add_breakpoint(self.schedule.tf)
        cell = self.cell
        model.add_partition(lambda t: (math.floor(t / cell) * cell, (math.floor(t / cell) + 1) * cell))
        g = model.graph
        a = _nodes(g, model.series("_thrust", self.schedule, self.degree))
        r, v = _nodes(g, model.r), _nodes(g, model.v)
        rn = hvc.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        ir = [x / rn for x in r]
        hv = [r[1] * v[2] - r[2] * v[1], r[2] * v[0] - r[0] * v[2], r[0] * v[1] - r[1] * v[0]]
        hn = hvc.sqrt(hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2])
        i_n = [x / hn for x in hv]
        it = [i_n[1] * ir[2] - i_n[2] * ir[1], i_n[2] * ir[0] - i_n[0] * ir[2], i_n[0] * ir[1] - i_n[1] * ir[0]]
        return [(a[0] * ir[k] + a[1] * it[k] + a[2] * i_n[k]).id for k in range(3)]


class PerMass:
    """AAP forces on the spacecraft's surface (drag, radiation pressure), their models at
    the initial mass, divided by the schedule's mass as it burns: as in AOC
    (:func:`auto_optimal_control.orbit_forces.per_mass`). The schedule's segments
    (:class:`ScheduledThrust`, flown with them) carry the series."""

    def __init__(self, forces: "Sequence[Force]", schedule: Schedule, degree: int = 14) -> None:
        self.forces, self.schedule, self.degree = list(forces), schedule, degree

    def on_graph(self, model: "Model") -> list[int]:
        from analytical_astro_prop.atmosphere import _nodes
        g = model.graph
        total = [g.zero] * 3
        for force in self.forces:
            total = [g.add(a, b) for a, b in zip(total, force.on_graph(model), strict=True)]
        ratio = _nodes(g, model.series("_inverse_mass", self.schedule.inverse_mass, self.degree))[0]
        return [(ratio * x).id for x in _nodes(g, total)]


# The force sets flown, by key: (label, the forces besides the thrust).
LABELS = {"j2": "J2 (AOC's model)", "field": "J2 + field 30x30", "sunmoon": "J2 + Sun, Moon",
          "drag": "J2 + drag", "radiation": "J2 + radiation pressure", "relativity": "J2 + relativity",
          "all": "all", "j2_pole": "EIGEN-6S's C20 about the Earth's pole of date (diagnostic)",
          "j2_gcrf": "J2 about the GCRF's pole (diagnostic)"}


def force_sets(frame: str) -> "dict[str, list[Force]]":
    """``{key: [force models]}`` besides the thrust, in km and s (:data:`LABELS`), all
    flown in the GCRF but ``"j2"``. The J2 under each other force is AOC's: about the
    Earth's pole (EIGEN-6S's C20, which flies the plan to within millimetres) for
    ``frame`` ``"pole"``, about the GCRF's z axis for ``"gcrf"``."""
    from analytical_astro_prop import gravity
    from analytical_astro_prop.atmosphere import Drag, IsotropicDrag
    from analytical_astro_prop.ephemerides import ThirdBody
    from analytical_astro_prop.forces import Gravity
    from analytical_astro_prop.nrlmsise00 import NRLMSISE00
    from analytical_astro_prop.radiation import IsotropicRadiation, SolarRadiationPressure
    from analytical_astro_prop.relativity import DeSitter, LenseThirring, Schwarzschild
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]})
    field = gravity.GravityField(gravity.eigen6s(30))
    j2_pole = gravity.GravityField(gravity.eigen6s().truncated(2, 0))
    base = j2_pole if frame == "pole" else j2
    extra = {
        "sunmoon": [ThirdBody("sun"), ThirdBody("moon")],
        "drag": [Drag(NRLMSISE00(), IsotropicDrag(area=AREA, cd=CD, mass=MASS))],
        "radiation": [SolarRadiationPressure(IsotropicRadiation(area=AREA, cr=CR, mass=MASS), occulting=("moon",))],
        "relativity": [Schwarzschild(EARTH.mu), LenseThirring(EARTH.mu), DeSitter()],
    }
    sets: dict[str, list[Force]] = {"j2": [j2], "field": [field]}
    sets.update({k: [base, *fs] for k, fs in extra.items()})
    sets["all"] = [field, *[f for fs in extra.values() for f in fs]]
    # J2 alone, about the Earth's pole of date (EIGEN-6S's C20, the pole moving), and
    # about the GCRF's z axis; "j2" itself is flown in the problem frame
    sets["j2_pole"] = [j2_pole]
    sets["j2_gcrf"] = [j2]
    return sets


def resolve_forces() -> "list[Force]":
    """The forces of ``"all"`` for AOC's dynamics, without the point mass (the transfer
    has its own: EIGEN-6S's ``mu`` differs from it by 7.5e-10)."""
    from analytical_astro_prop import gravity
    from analytical_astro_prop.atmosphere import Drag, IsotropicDrag
    from analytical_astro_prop.ephemerides import ThirdBody
    from analytical_astro_prop.nrlmsise00 import NRLMSISE00
    from analytical_astro_prop.radiation import IsotropicRadiation, SolarRadiationPressure
    from analytical_astro_prop.relativity import DeSitter, LenseThirring, Schwarzschild
    return [gravity.GravityField(gravity.eigen6s(30), central=False), ThirdBody("sun"), ThirdBody("moon"),
            Drag(NRLMSISE00(), IsotropicDrag(area=AREA, cd=CD, mass=MASS)),
            SolarRadiationPressure(IsotropicRadiation(area=AREA, cr=CR, mass=MASS), occulting=("moon",)),
            Schwarzschild(EARTH.mu), LenseThirring(EARTH.mu), DeSitter()]


def resolve(
    objective: str, r: HomotopySuccess, c: TransferCase, q: NDArray[np.float64], frame: str, cache: str | None,
    target: str = "osculating",
) -> tuple[HomotopyResult | None, float]:
    """Step 2: the J2 extremal ``r`` (of ``case`` ``c``) continued to the full forces.
    Returns the exact result (or None) and the seconds it took, compilation apart."""
    from analytical_astro_prop.timescales import Epoch

    from auto_optimal_control import orbit_forces
    tf = c.final_time[1] if objective == "time" else c.params[-1]
    pert = orbit_forces.perturbation(resolve_forces(), Epoch.from_utc(*EPOCH), 1.05 * tf * UNITS.time, UNITS,
                                     rotation=q, name=f"ffr_all_{frame}")
    # a mean target stays J2's (the conventional mean): the field's other short-period
    # terms, its eclipses and its atmosphere's tables would make the target rough
    zonal = [c.params[2]] if target == "mean" else []
    h = homotopy(objective, cache, perturbation=pert, target="zonal_mean" if target == "mean" else target)
    start = replace(r, params=np.array([*c.params, 0.0, *zonal], dtype=float))
    full = [*c.params, 1.0, *zonal]
    full[2] = 0.0                                          # J_2: the field has it
    t0 = time.time()
    out = h.solve(full, c.costates, c.final_time, start=start, start_only=True)
    return (out if isinstance(out, HomotopySuccess) else None), time.time() - t0


def _directions(tr: Trajectory | ArcTrajectory, ts: NDArray[np.float64]) -> NDArray[np.float64]:
    """The thrust's unit vector (RTN) and throttle at times ``ts`` (s) of a trajectory."""
    t = np.asarray(tr.t) * UNITS.time
    u = np.asarray(tr.u)
    d = np.array([np.interp(ts, t, u[:, j]) for j in range(3)]).T
    d /= np.linalg.norm(d, axis=1)[:, None]
    return d


def problem_frame(frame: str) -> NDArray[np.float64]:
    """``Q`` with ``x_frame = Q @ x_gcrf``: the identity for ``"gcrf"``; for ``"pole"``
    the Earth's equator at the epoch (z the ITRF's z axis then, x the GCRF's x made
    perpendicular to it)."""
    if frame == "gcrf":
        return np.eye(3)
    from analytical_astro_prop.frames import gcrf_to_itrf
    from analytical_astro_prop.timescales import Epoch
    z = np.asarray(gcrf_to_itrf(Epoch.from_utc(*EPOCH)), float)[2]
    z = z / np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x = x / np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def replay(
    schedule: Schedule, x0: NDArray[np.float64], forces: "Sequence[Force]", name: str, times: NDArray[np.float64],
    q: NDArray[np.float64], in_frame: bool = False, samples: int = 96,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], float]:
    """The schedule flown under ``forces`` from ``x0`` (equinoctial, in the problem
    frame ``Q``), in the GCRF, or with ``in_frame`` in the problem frame itself (AOC's
    model: its J2 about the frame's pole): the states ``(r, v)`` (km, km/s) at
    ``times`` (s, increasing, from 0), the state at ``t_f`` (equinoctial), and the
    elements averaged over the next revolution, coasting under the same forces:
    ``(a, e, i)`` from the mean of ``a``, of the eccentricity vector ``(f, g)`` and of
    ``i`` (the short-period terms of each force mostly average out, and J2's are the
    same in every replay); all in the problem frame."""
    from analytical_astro_prop.propagation import Propagator
    from analytical_astro_prop.timescales import Epoch
    r0, v0 = equinoctial_to_cartesian(np.asarray(x0, float), 1.0)
    r, v = np.asarray(r0) * UNITS.length, np.asarray(v0) * UNITS.speed
    # the thrust is in the radial / transverse / normal frame: the same in every frame
    m_mat = np.eye(3) if in_frame else q          # x_frame = M @ x_propagated
    r, v = m_mat.T @ r, m_mat.T @ v
    surface = [f for f in forces if per_mass(f)]
    flown: list[Force] = [f for f in forces if not per_mass(f)]
    if surface:
        flown.append(PerMass(surface, schedule))
    prop = Propagator([*flown, ScheduledThrust(schedule)], epoch=Epoch.from_utc(*EPOCH), name=name)
    t0 = time.time()
    t = 0.0
    states: list[NDArray[np.float64]] = []
    for t_next in times:
        if t_next > t:
            r, v = prop.propagate(t, r, v, t_next, rtol=1e-12, atol=1e-12)
            t = t_next
        states.append(np.concatenate([m_mat @ r, m_mat @ v]))
    if t < schedule.tf:
        r, v = prop.propagate(t, r, v, schedule.tf, rtol=1e-12, atol=1e-12)
    mee = cartesian_to_equinoctial(m_mat @ r / UNITS.length, m_mat @ v / UNITS.speed, 1.0)
    a_end = equinoctial_to_keplerian(mee)[0] * UNITS.length
    period = 2 * math.pi * math.sqrt(a_end ** 3 / EARTH.mu)
    t = schedule.tf
    rows: list[tuple[float, float, float, float]] = []
    for k in range(samples):
        t_next = schedule.tf + (k + 0.5) * period / samples
        r, v = prop.propagate(t, r, v, t_next, rtol=1e-12, atol=1e-12)
        t = t_next
        rows.append(_aefgi(m_mat @ r, m_mat @ v))
    m = np.mean(rows, axis=0)
    mean = {"a": (m[0] - 1) * R, "e": float(math.hypot(m[1], m[2])), "i_deg": math.degrees(m[3])}
    return np.array(states), mee, mean, time.time() - t0


def _aefgi(r: NDArray[np.float64], v: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """``(a, f, g, i)`` (a in Earth radii, i in rad) of the state (km, km/s)."""
    x = cartesian_to_equinoctial(np.asarray(r) / UNITS.length, np.asarray(v) / UNITS.speed, 1.0)
    kep = equinoctial_to_keplerian(x)
    return float(kep[0]), float(x[1]), float(x[2]), float(kep[2])


def summary(mee: NDArray[np.float64], xf: NDArray[np.float64]) -> Ends:
    a, e, i, raan, _argp, _nu = equinoctial_to_keplerian(np.asarray(mee))
    af, ef, i_f, *_ = equinoctial_to_keplerian(np.concatenate([xf, [0.0]]))
    return Ends(a_km=float((a - af) * R), e=float(e - ef), i_deg=math.degrees(i - i_f),
                a=float(a * R - R), raan_deg=math.degrees(raan))


# ------------------------------------------------------------------ the page's data


def _smooth(
    t: NDArray[np.float64], y: NDArray[np.float64], period: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """``y`` averaged over a window of one ``period`` (a number, or one per sample)
    about each sample (shorter at the ends): the elements without their terms of once
    and twice a revolution."""
    c = np.concatenate([[0.0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))])
    lo = np.clip(t - period / 2, t[0], t[-1])
    hi = np.clip(t + period / 2, t[0], t[-1])
    return (np.interp(hi, t, c) - np.interp(lo, t, c)) / np.maximum(hi - lo, 1e-9)


def _rtn(ref: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The radial, transverse and normal unit vectors at each reference state."""
    r, v = ref[:, :3], ref[:, 3:]
    ir = r / np.linalg.norm(r, axis=1)[:, None]
    n = np.cross(r, v)
    i_n = n / np.linalg.norm(n, axis=1)[:, None]
    return ir, np.cross(i_n, ir), i_n


def _orbit(a: float, i: float, raan: float, n: int = 181) -> list[list[float]]:
    """A circular orbit's polyline (Earth radii)."""
    out: list[list[float]] = []
    for nu in np.linspace(0, 2 * np.pi, n):
        r, _ = equinoctial_to_cartesian(keplerian_to_equinoctial(a, 0.0, i, raan, 0.0, nu), 1.0)
        out.append([round(float(c), 5) for c in r])
    return out


def export(
    path: Path, objective: str, row: "RaiseRow", sched: Schedule, times: NDArray[np.float64],
    states: dict[str, NDArray[np.float64]], frame: str,
) -> None:
    """The page's data for ``objective``: the J2 plan's path and steering, each force
    set's offset from it (radial, along-track, cross-track) and its revolution-averaged
    elements against the plan's, over the transfer."""
    ref = states["j2"]
    ir, it, i_n = _rtn(ref)
    t = np.asarray(times)
    period = 2 * math.pi * math.sqrt(((R + FROM + TO) / 2) ** 3 / EARTH.mu)
    acc = sched(t).T                                     # RTN, km/s^2
    amax = T * UNITS.acceleration
    u_in = acc[:, :1] * ir + acc[:, 1:2] * it + acc[:, 2:3] * i_n
    mag = np.linalg.norm(u_in, axis=1)
    u_in = u_in / np.maximum(mag, 1e-30)[:, None]
    el = {k: np.array([_aefgi(s[:3], s[3:]) for s in st]) for k, st in states.items()}
    # the window: the local period, from the plan's semi-major axis averaged once (the
    # period grows 3% over the raise, and a window off by that lets J2's terms of
    # twice a revolution, kilometres in a, through)
    a_mean = _smooth(t, el["j2"][:, 0], period) * R
    local = 2 * np.pi * np.sqrt(_smooth(t, el["j2"][:, 0], 2 * np.pi * np.sqrt(a_mean ** 3 / EARTH.mu)) ** 3
                                * R ** 3 / EARTH.mu)
    sm = {k: np.array([_smooth(t, e[:, j], local) for j in range(4)]).T for k, e in el.items()}

    def r3(a: NDArray[np.float64], d: int = 3) -> list[float]:
        return [round(float(x), d) for x in a]
    series: dict[str, dict[str, Json]] = {}
    for k, st in states.items():
        d = st[:, :3] - ref[:, :3]
        e_k = np.hypot(sm[k][:, 1], sm[k][:, 2])
        e_0 = np.hypot(sm["j2"][:, 1], sm["j2"][:, 2])
        series[k] = {"radial_km": r3(np.sum(d * ir, axis=1), 4), "along_km": r3(np.sum(d * it, axis=1), 4),
                     "cross_km": r3(np.sum(d * i_n, axis=1), 4),
                     "da_m": r3((sm[k][:, 0] - sm["j2"][:, 0]) * R * 1e3, 2),
                     "di_mdeg": r3(np.degrees(sm[k][:, 3] - sm["j2"][:, 3]) * 1e3, 3),
                     "de_1e6": r3((e_k - e_0) * 1e6, 2)}
    i = math.radians(INCLINATION)
    raan_end = math.radians(row["aoc_end"]["raan_deg"])
    data: dict[str, Json] = {
        "objective": objective, "label": "minimum time" if objective == "time" else "minimum fuel",
        "epoch_utc": "{:04d}-{:02d}-{:02d} 00:00".format(*EPOCH), "frame": frame, "from_km": FROM, "to_km": TO,
        "inclination_deg": INCLINATION,
        "thrust_mN_per_kg": T * UNITS.acceleration * 1e6, "isp_s": 3000,
        "spacecraft": {"mass_kg": MASS, "area_m2": AREA, "cd": CD, "cr": CR},
        "tf_days": row["tf_days"], "revolutions": row["revolutions"], "solve_sec": row["solve_sec"],
        "averaged": row.get("averaged"),
        "propellant_pct": 100 * (1 - row["mass_final"]), "switches": row["switches"],
        "tf_factor": FUEL_FACTOR if objective == "fuel" else None,
        "labels": LABELS,
        "t_days": r3(t / 86400, 5),
        "r": [r3(p / R, 5) for p in ref[:, :3]],
        "u": [r3(q, 3) for q in u_in], "throttle": r3(mag / amax, 3),
        "start_orbit": _orbit((R + FROM) / R, i, 0.0), "target_orbit": _orbit((R + TO) / R, i, raan_end),
        "series": series,
        "final": {k: {"label": LABELS[k], **v["mean_vs_J2"],
                      "osc_a_m": v["a_km"] * 1e3, "osc_i_mdeg": v["i_deg"] * 1e3}
                  for k, v in row["replays"].items()},
        "resolve": row.get("resolve"),   # step 2: re-solved under the full forces (None: not run)
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{objective}.json").write_text(json.dumps(data, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--objective", nargs="+", default=["time", "fuel"])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--export", default=None, help="write the page's data here")
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--frame", choices=("pole", "gcrf"), default="pole",
                    help="pose the problem in the Earth's equator at the epoch, or in the GCRF")
    ap.add_argument("--resolve", action="store_true", help="step 2: re-solve under the full forces")
    ap.add_argument("--averaged", type=int, default=0, metavar="NODES",
                    help="minimum time's step 1 through the averaged problem in mean elements at NODES per "
                         "revolution (minimum fuel solves faster from the draws)")
    ap.add_argument("--target", choices=("osculating", "mean"), default="osculating",
                    help="the target's elements: at the final instant, or their mean (to first order)")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, RaiseRow] = {}
    tf_min: float | None = None
    q = problem_frame(args.frame)
    for objective in args.objective:
        h = homotopy(objective, args.cache, target=args.target)
        c = case(objective, None if objective == "time" or tf_min is None else FUEL_FACTOR * tf_min)
        averaged: dict[str, Json] | None = None
        if args.averaged and objective == "time":
            ha = homotopy(objective, args.cache, averaged=args.averaged, target=args.target)
            t0 = time.time()
            r, ra = through_average(h, ha, c.params, c.costates, c.final_time)
            sec = time.time() - t0
            sa = reached(ra)
            averaged = {"nodes": args.averaged, "exact": isinstance(ra, HomotopySuccess),
                        "tf_days": None if sa is None else float(sa.tf) * UNITS.time / 86400}
            logger.info(f"  averaged: {averaged}")
        else:
            t0 = time.time()
            r = h.solve(c.params, c.costates, c.final_time)
            sec = time.time() - t0
        logger.info(f"{objective}: exact {r.exact} in {sec:.1f} s: {r.message}")
        if not isinstance(r, HomotopySuccess):
            continue
        assert isinstance(r, HomotopySuccess), r.message
        tr = r.shooting.trajectory(r.solution.v, n_points=40000, rtol=TIGHT.rtol, atol=TIGHT.atol)
        z = np.asarray(tr.z)
        if objective == "time":
            assert isinstance(r, HomotopySuccess), r.message
            tf_min = float(r.solution.tf)
        sched = Schedule(tr)
        row = RaiseRow(frame=args.frame, target=args.target, solve_sec=sec, averaged=averaged,
                       tf_days=float(r.solution.tf) * UNITS.time / 86400,
                       revolutions=float((z[-1, 5] - z[0, 5]) / (2 * np.pi)), mass_final=float(z[-1, 6]),
                       switches=len(sched.switches), aoc_end=summary(z[-1, :6], c.xf), replays={})
        logger.info(json.dumps({k: v for k, v in row.items() if k != "replays"}))
        np.savez(out / f"{objective}_extremal.npz", t=np.asarray(tr.t), z=z, u=np.asarray(tr.u),
                 switch_times=np.asarray(tr.switch_times if isinstance(tr, Trajectory) else [], float))
        times = np.linspace(0.0, sched.tf, args.samples + 1)
        states: dict[str, NDArray[np.float64]] = {}
        for key, forces in force_sets(args.frame).items():
            st, mee, mean, s = replay(sched, c.x0, forces, f"ffr_{objective}_{key}", times, q,
                                      in_frame=key == "j2")
            states[key] = st
            # "j2" is flown first: the others are against it
            ref = row["replays"]["j2"]["mean"] if "j2" in row["replays"] else mean
            row["replays"][key] = Replay(**summary(mee, c.xf), mean=mean, sec=s, mean_vs_J2={
                "a_m": (mean["a"] - ref["a"]) * 1e3, "e": mean["e"] - ref["e"],
                "i_mdeg": (mean["i_deg"] - ref["i_deg"]) * 1e3})
            logger.info(f"  {LABELS[key]:40s} {json.dumps(row['replays'][key])}")
        if args.resolve:
            row["resolve"] = step_two(objective, r, tr, sched, c, q, args, out)
        results[objective] = row
        (out / "results.json").write_text(json.dumps(results, indent=1))
        np.savez(out / f"{objective}_states.npz", t=times, forces=np.array(list(states)),
                 states=np.stack(list(states.values())))
        if args.export:
            export(Path(args.export), objective, row, sched, times, states, args.frame)


def step_two(
    objective: str, r: HomotopySuccess, tr: Trajectory | ArcTrajectory, sched: Schedule, c: TransferCase,
    q: NDArray[np.float64], args: argparse.Namespace, out: Path,
) -> dict[str, Json] | None:
    """Re-solve under the full forces, fly both plans through them, and compare."""
    from analytical_astro_prop import Gravity
    rf, sec = resolve(objective, r, c, q, args.frame, args.cache, args.target)
    logger.info(f"  re-solved under the full forces: exact {rf is not None} in {sec:.1f} s")
    if not isinstance(rf, HomotopySuccess):
        return None
    # sampled at tighter tolerances than the shooting's: a bang-bang extremal's switch
    # times decide its arrival, a hundredth of a second a decimetre
    trf = rf.shooting.trajectory(rf.solution.v, n_points=40000, rtol=TIGHT.rtol, atol=TIGHT.atol)
    zf = np.asarray(trf.z)
    schedf = Schedule(trf)
    np.savez(out / f"{objective}_resolved.npz", t=np.asarray(trf.t), z=zf, u=np.asarray(trf.u),
             switch_times=np.asarray(trf.switch_times if isinstance(trf, Trajectory) else [], float))
    flown = [Gravity(EARTH.mu), *resolve_forces()]
    plans: dict[str, Json] = {}
    for key, sc in (("resolved", schedf), ("j2", sched)):
        _, mee, mean, _ = replay(sc, c.x0, flown, f"ffr_{objective}_flown_{key}", np.zeros(1), q)
        m = summary(mee, c.xf)
        plans[key] = {"a_m": m["a_km"] * 1e3, "e": m["e"], "i_mdeg": m["i_deg"] * 1e3, "mean": mean}
    ts = np.linspace(0.0, min(sched.tf, schedf.tf), 4001)
    on = np.ones(len(ts), bool)
    if objective == "fuel":
        u0, uf = np.asarray(tr.u), np.asarray(trf.u)
        t0_, tf_ = np.asarray(tr.t) * UNITS.time, np.asarray(trf.t) * UNITS.time
        on = (np.interp(ts, t0_, u0[:, 3]) > 0.5) & (np.interp(ts, tf_, uf[:, 3]) > 0.5)
    cos = np.sum(_directions(tr, ts) * _directions(trf, ts), axis=1)[on]
    res: dict[str, Json] = {
        "solve_sec": sec, "tf_days": float(rf.solution.tf) * UNITS.time / 86400,
        "residual": float(np.abs(rf.shooting.residual(rf.solution.v)).max()),
        "aoc_end_a_m": summary(zf[-1, :6], c.xf)["a_km"] * 1e3,
        "mass_final": float(zf[-1, 6]), "switches": len(schedf.switches),
        "switch_times_s": [float(x) for x in schedf.switches],
        "j2_switch_times_s": [float(x) for x in sched.switches],
        "revolutions": float((zf[-1, 5] - zf[0, 5]) / (2 * np.pi)),
        "steer_deg_max": float(np.degrees(np.arccos(np.clip(cos.min(), -1, 1)))),
        "steer_deg_rms": float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(cos, -1, 1)) ** 2)))),
        "flown": plans}
    logger.info(f"  {json.dumps(res)}")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
