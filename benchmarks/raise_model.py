"""The raise of ``full_force_raise.py``: its case, its schedule, the force sets and the replay."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
from analytical_astro_prop import EARTH, CanonicalUnits, keplerian_to_equinoctial
from analytical_astro_prop.elements import cartesian_to_equinoctial, equinoctial_to_cartesian, equinoctial_to_keplerian
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.averaged import averaged_transfer
from auto_optimal_control.build import Trajectory
from auto_optimal_control.homotopy import Homotopy, HomotopyResult, HomotopySuccess
from auto_optimal_control.orbit_forces import ForcePerturbation, per_mass
from auto_optimal_control.orbits import low_thrust_transfer
from auto_optimal_control.route import rules
from auto_optimal_control.route.diagnostics import Json
from auto_optimal_control.shooting import ArcTrajectory, Tolerances

if TYPE_CHECKING:
    from analytical_astro_prop.propagation import Force, Model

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
    """Edelbaum's change of speed between two circular orbits in one plane.

    Parameters
    ----------
    a0 : float
        Radius of the first orbit.
    af : float
        Radius of the second.

    Returns
    -------
    float
        The change of speed.
    """
    return abs(a0 ** -0.5 - af ** -0.5)


def case(objective: str, tf: float | None = None) -> TransferCase:
    """The transfer's parameters and search boxes.

    Parameters
    ----------
    objective : str
        ``"time"`` or ``"fuel"``.
    tf : float | None, default None
        The final time, for minimum fuel.

    Returns
    -------
    TransferCase
        The case.
    """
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
    (:func:`auto_optimal_control.averaged.averaged_transfer`).

    Parameters
    ----------
    objective : str
        ``"time"`` or ``"fuel"``.
    cache : str | None
        Where compiled kernels are kept.
    perturbation : ForcePerturbation | None, default None
        Forces besides the thrust and J2.
    averaged : int | None, default None
        Points per revolution of the averaged problem, ``None`` for the osculating one.
    target : str, default 'osculating'
        What the final elements are compared with.

    Returns
    -------
    Homotopy
        The solver.
    """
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
        rules.set_rule(h.settings, r, True)
    h.settings.solve_seconds = h.settings.active_set_seconds = 3600
    if h.family.bang_bang:
        _ = h.family.exact_kernels                # build the exact kernels now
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
        """The thrust's acceleration (RTN) at times ``ts``, a column per time."""
        return self._at(ts)[:3]

    def inverse_mass(self, ts: ArrayLike) -> NDArray[np.float64]:
        """The initial mass over the mass, held outside the transfer, where the spacecraft coasts.

        Parameters
        ----------
        ts : ArrayLike
            The times.

        Returns
        -------
        NDArray[np.float64]
            One value per time.
        """
        return self._at(np.clip(np.atleast_1d(ts), self.pieces[0][0], self.tf))[3:]


class ScheduledThrust:
    """An AAP force model: the schedule's RTN acceleration, as Chebyshev series over
    cells of ``cell`` seconds (and the segments cut at its switches)."""

    def __init__(self, schedule: Schedule, cell: float = 300.0, degree: int = 14) -> None:
        self.schedule, self.cell, self.degree = schedule, cell, degree

    def on_graph(self, model: "Model") -> list[int]:
        """The thrust's acceleration as steps of the model's graph.

        Parameters
        ----------
        model : Model
            The propagator's model.

        Returns
        -------
        list[int]
            The three steps.
        """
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
        """The force's acceleration at the schedule's mass, as steps of the model's graph.

        Parameters
        ----------
        model : Model
            The propagator's model.

        Returns
        -------
        list[int]
            The three steps.
        """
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
    ``frame`` ``"pole"``, about the GCRF's z axis for ``"gcrf"``.

    Parameters
    ----------
    frame : str
        ``"pole"`` or ``"gcrf"``.

    Returns
    -------
    dict[str, list[Force]]
        The force models by key.
    """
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
    has its own: EIGEN-6S's ``mu`` differs from it by 7.5e-10).

    Returns
    -------
    list[Force]
        The force models.
    """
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
    Returns the exact result (or None) and the seconds it took, compilation apart.

    Parameters
    ----------
    objective : str
        ``"time"`` or ``"fuel"``.
    r : HomotopySuccess
        The plan under J2.
    c : TransferCase
        The case.
    q : NDArray[np.float64]
        Rotation to the problem's frame.
    frame : str
        ``"pole"`` or ``"gcrf"``.
    cache : str | None
        Where compiled kernels are kept.
    target : str, default 'osculating'
        What the final elements are compared with.

    Returns
    -------
    tuple[HomotopyResult | None, float]
        The exact result, or ``None``, and the seconds it took.
    """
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


def thrust_directions(tr: Trajectory | ArcTrajectory, ts: NDArray[np.float64]) -> NDArray[np.float64]:
    """The thrust's unit vector (RTN) and throttle at times ``ts`` (s) of a trajectory.

    Parameters
    ----------
    tr : Trajectory | ArcTrajectory
        The trajectory.
    ts : NDArray[np.float64]
        The times, in seconds.

    Returns
    -------
    NDArray[np.float64]
        The direction and the throttle, a row per time.
    """
    t = np.asarray(tr.t) * UNITS.time
    u = np.asarray(tr.u)
    d = np.array([np.interp(ts, t, u[:, j]) for j in range(3)]).T
    d /= np.linalg.norm(d, axis=1)[:, None]
    return d


def problem_frame(frame: str) -> NDArray[np.float64]:
    """``Q`` with ``x_frame = Q @ x_gcrf``: the identity for ``"gcrf"``; for ``"pole"``
    the Earth's equator at the epoch (z the ITRF's z axis then, x the GCRF's x made
    perpendicular to it).

    Parameters
    ----------
    frame : str
        ``"pole"`` or ``"gcrf"``.

    Returns
    -------
    NDArray[np.float64]
        The rotation.
    """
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
    same in every replay); all in the problem frame.

    Parameters
    ----------
    schedule : Schedule
        The thrust schedule.
    x0 : NDArray[np.float64]
        The initial state in equinoctial elements.
    forces : Sequence[Force]
        The force models.
    name : str
        Name of the propagator.
    times : NDArray[np.float64]
        The samples' times, in seconds.
    q : NDArray[np.float64]
        Rotation to the problem's frame.
    in_frame : bool, default False
        Fly in the problem's frame instead of the GCRF.
    samples : int, default 96
        Number of samples of the averaged revolution.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], float]
        The states, the final elements, the averaged elements and the seconds it took.
    """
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
        rows.append(aefgi(m_mat @ r, m_mat @ v))
    m = np.mean(rows, axis=0)
    mean = {"a": (m[0] - 1) * R, "e": float(math.hypot(m[1], m[2])), "i_deg": math.degrees(m[3])}
    return np.array(states), mee, mean, time.time() - t0


def aefgi(r: NDArray[np.float64], v: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """``(a, f, g, i)`` (a in Earth radii, i in rad) of the state (km, km/s).

    Parameters
    ----------
    r : NDArray[np.float64]
        Position, in km.
    v : NDArray[np.float64]
        Velocity, in km/s.

    Returns
    -------
    tuple[float, float, float, float]
        ``a``, ``f``, ``g`` and ``i``.
    """
    x = cartesian_to_equinoctial(np.asarray(r) / UNITS.length, np.asarray(v) / UNITS.speed, 1.0)
    kep = equinoctial_to_keplerian(x)
    return float(kep[0]), float(x[1]), float(x[2]), float(kep[2])


def summary(mee: NDArray[np.float64], xf: NDArray[np.float64]) -> Ends:
    """How far a final state is from the target.

    Parameters
    ----------
    mee : NDArray[np.float64]
        The final elements.
    xf : NDArray[np.float64]
        The target's elements.

    Returns
    -------
    Ends
        The errors, the altitude and the node.
    """
    a, e, i, raan, _argp, _nu = equinoctial_to_keplerian(np.asarray(mee))
    af, ef, i_f, *_ = equinoctial_to_keplerian(np.concatenate([xf, [0.0]]))
    return Ends(a_km=float((a - af) * R), e=float(e - ef), i_deg=math.degrees(i - i_f),
                a=float(a * R - R), raan_deg=math.degrees(raan))
