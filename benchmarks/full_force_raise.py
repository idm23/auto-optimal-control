"""A rideshare raise, optimal under J2, flown through the full force models.

    python benchmarks/full_force_raise.py OUT_DIR [--objective time fuel] [--cache DIR]

The transfer: from a circular orbit 400 km up at 53 degrees to one 550 km up, the node
free (:func:`auto_optimal_control.orbits.low_thrust_transfer` with ``free_node``), with
an electric thruster of 1 mN/kg (Isp 3000 s): in minimum time, and in minimum fuel with
``t_f`` 1.5 times the minimum time.

Step 1 (this script): AOC solves it under J2 (an indirect extremal, exact). Its thrust,
as a function of time (direction in the radial / transverse / normal frame, and
magnitude ``T delta / m``), is then flown open loop by ``analytical_astro_prop``'s
compiled propagator from the same initial state:

- under the same J2 (the check: it must land where AOC's extremal does);
- under the full models: EIGEN-6S 30 x 30 with the Earth's rotation, the Sun and Moon
  (DE440), NRLMSISE-00 drag with CSSI space weather, solar radiation pressure with
  the Earth's and the Moon's shadows, and the relativistic terms;
- under J2 plus each of those alone, to see which one moves the answer.

The miss is the final orbit's semi-major axis, eccentricity and inclination against
the target's.
"""

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
from analytical_astro_prop import EARTH, CanonicalUnits, keplerian_to_equinoctial
from analytical_astro_prop.elements import (cartesian_to_equinoctial, equinoctial_to_cartesian,
                                            equinoctial_to_keplerian)

from auto_optimal_control import rules
from auto_optimal_control.homotopy import Homotopy
from auto_optimal_control.orbits import low_thrust_transfer

UNITS = CanonicalUnits.of(EARTH)
R = EARTH.radius
G0 = 9.80665e-3                                   # km/s^2
C = 3000 * G0 / UNITS.speed                       # Isp 3000 s
T = 1e-6 / UNITS.acceleration                     # 1 mN/kg = 1e-6 km/s^2
FROM, TO, INCLINATION = 400.0, 550.0, 53.0       # km, km, degrees
EPOCH = (2026, 6, 1)                             # 0h UTC
FUEL_FACTOR = 1.5
# The spacecraft for drag and radiation pressure: 150 kg, 1.5 m^2 (0.01 m^2/kg).
MASS, AREA, CD, CR = 150.0, 1.5, 2.2, 1.5


def edelbaum(a0, af):
    return abs(a0 ** -0.5 - af ** -0.5)


def case(objective, tf=None):
    a0, af = (R + FROM) / R, (R + TO) / R
    i = math.radians(INCLINATION)
    x0 = keplerian_to_equinoctial(a0, 0.0, i, 0.0, 0.0, 0.0)
    xf = keplerian_to_equinoctial(af, 0.0, i, 0.0, 0.0, 0.0)[:5]
    est = edelbaum(a0, af) / T
    params = [T, C, EARTH.J[2], *x0, *xf]
    if objective == "fuel":
        params.append(tf)
    return {"objective": objective, "params": params, "x0": x0, "xf": xf, "tf_estimate": est,
            "costates": ([-1 / T] * 7, [1 / T] * 7), "final_time": (0.5 * est, 3 * est)}


def homotopy(objective, cache):
    h = Homotopy(low_thrust_transfer(objective=objective, zonal_degree=2, free_node=True), cache_dir=cache)
    for r in rules.CENSUS_RULES:
        rules.set_rule(h, r, True)
    h.solve_seconds = h.active_set_seconds = 3600
    if h.bang_bang:
        h.exact_kernels
    return h


# ------------------------------------------------------------------ the thrust, open loop


class Schedule:
    """AOC's thrust as a function of time (s from the start): the acceleration vector
    in RTN (km/s^2), interpolated piecewise (cubic) between the extremal's samples,
    with the throttle's switches as breaks."""

    def __init__(self, tr):
        from scipy.interpolate import CubicSpline
        t = np.asarray(tr["t"]) * UNITS.time
        z, u = np.asarray(tr["z"]), np.asarray(tr["u"])
        throttle = u[:, 3] if u.shape[1] > 3 else np.ones(len(t))
        a = (T * UNITS.acceleration) * throttle / z[:, 6]
        acc = u[:, :3] * a[:, None]
        # pieces between the throttle's switches, at their exact times (``switch_times``)
        # when the extremal gives them; each piece's spline extrapolates to its ends
        exact = np.sort(np.asarray(tr.get("switch_times", []), float)) * UNITS.time
        if len(exact) == 0:
            on = throttle > 0.5
            exact = np.array([t[k] for k in range(1, len(t)) if on[k] != on[k - 1]])
        bounds = [t[0], *exact, t[-1]]
        self.pieces = []
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            inside = (t > a_) & (t < b_)
            tt, aa = t[inside], acc[inside]
            keep = np.concatenate([[True], np.diff(tt) > 0])
            tt, aa = tt[keep], aa[keep]
            spline = CubicSpline(tt, aa, axis=0) if len(tt) > 3 else None
            self.pieces.append((a_, b_, spline, aa if len(aa) else np.zeros((1, 3))))
        self.switches = list(exact)
        self.tf = t[-1]

    def __call__(self, ts):
        ts = np.atleast_1d(ts)
        out = np.zeros((3, len(ts)))
        for j, t in enumerate(ts):
            for a, b, spline, aa in self.pieces:
                if a <= t <= b:
                    out[:, j] = spline(t) if spline is not None else aa[0]
                    break
        return out


class ScheduledThrust:
    """An AAP force model: the schedule's RTN acceleration, as Chebyshev series over
    cells of ``cell`` seconds (and the segments cut at its switches)."""

    def __init__(self, schedule, cell=300.0, degree=14):
        self.schedule, self.cell, self.degree = schedule, cell, degree

    def on_graph(self, model):
        from analytical_astro_prop.atmosphere import _nodes
        import hybrid_variational_compiler as hvc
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


def force_sets():
    """``{name: [force models]}`` besides the thrust, in km and s."""
    from analytical_astro_prop import gravity
    from analytical_astro_prop.atmosphere import Drag, IsotropicDrag
    from analytical_astro_prop.ephemerides import ThirdBody
    from analytical_astro_prop.forces import Gravity
    from analytical_astro_prop.nrlmsise00 import NRLMSISE00
    from analytical_astro_prop.radiation import IsotropicRadiation, SolarRadiationPressure
    from analytical_astro_prop.relativity import DeSitter, LenseThirring, Schwarzschild
    j2 = Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]})
    field = gravity.eigen6s(30)
    extra = {
        "field 30x30": None,
        "sun, moon": [ThirdBody("sun"), ThirdBody("moon")],
        "drag": [Drag(NRLMSISE00(), IsotropicDrag(area=AREA, cd=CD, mass=MASS))],
        "radiation": [SolarRadiationPressure(IsotropicRadiation(area=AREA, cr=CR, mass=MASS), occulting=("moon",))],
        "relativity": [Schwarzschild(EARTH.mu), LenseThirring(EARTH.mu), DeSitter()],
    }
    sets = {"J2 (AOC's model)": [j2]}
    for name, fs in extra.items():
        sets[f"J2 + {name}"] = [gravity.GravityField(field)] if fs is None else [j2, *fs]
    sets["all"] = [gravity.GravityField(field), *[f for fs in extra.values() if fs for f in fs]]
    return sets


def replay(schedule, x0, forces, name, samples=96):
    """The state at ``t_f`` (equinoctial), and the elements averaged over the next
    revolution, coasting under the same forces: ``(a, e, i)`` from the mean of ``a``,
    of the eccentricity vector ``(f, g)`` and of ``i`` (the short-period terms of each
    force mostly average out, and J2's are the same in every replay)."""
    from analytical_astro_prop.propagation import Propagator
    from analytical_astro_prop.timescales import Epoch
    r0, v0 = equinoctial_to_cartesian(np.asarray(x0, float), 1.0)
    r0, v0 = np.asarray(r0) * UNITS.length, np.asarray(v0) * UNITS.speed
    prop = Propagator([*forces, ScheduledThrust(schedule)], epoch=Epoch.from_utc(*EPOCH), name=name)
    t0 = time.time()
    r, v = prop.propagate(0.0, r0, v0, schedule.tf, rtol=1e-12, atol=1e-12)
    mee = cartesian_to_equinoctial(r / UNITS.length, v / UNITS.speed, 1.0)
    a_end = equinoctial_to_keplerian(mee)[0] * UNITS.length
    period = 2 * math.pi * math.sqrt(a_end ** 3 / EARTH.mu)
    t, rows = schedule.tf, []
    for k in range(samples):
        t_next = schedule.tf + (k + 0.5) * period / samples
        r, v = prop.propagate(t, r, v, t_next, rtol=1e-12, atol=1e-12)
        t = t_next
        x = cartesian_to_equinoctial(r / UNITS.length, v / UNITS.speed, 1.0)
        kep = equinoctial_to_keplerian(x)
        rows.append((kep[0], x[1], x[2], kep[2]))
    m = np.mean(rows, axis=0)
    mean = {"a": (m[0] - 1) * R, "e": float(math.hypot(m[1], m[2])), "i_deg": math.degrees(m[3])}
    return mee, mean, time.time() - t0


def summary(mee, xf):
    a, e, i, raan, argp, nu = equinoctial_to_keplerian(np.asarray(mee))
    af, ef, i_f, *_ = equinoctial_to_keplerian(np.concatenate([xf, [0.0]]))
    return {"a_km": (a - af) * R, "e": e - ef, "i_deg": math.degrees(i - i_f),
            "a": a * R - R, "raan_deg": math.degrees(raan)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--objective", nargs="+", default=["time", "fuel"])
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    tf_min = None
    for objective in args.objective:
        h = homotopy(objective, args.cache)
        c = case(objective, None if objective == "time" else FUEL_FACTOR * tf_min)
        t0 = time.time()
        r = h.solve(c["params"], c["costates"], c["final_time"])
        sec = time.time() - t0
        print(f"{objective}: exact {r.exact} in {sec:.1f} s: {r.message}", flush=True)
        if not r.exact:
            continue
        tr = r.shooting.trajectory(r.solution.v, n_points=40000)
        z = np.asarray(tr["z"])
        if objective == "time":
            tf_min = float(r.solution.tf)
        sched = Schedule(tr)
        row = {"solve_sec": sec, "tf_days": float(r.solution.tf) * UNITS.time / 86400,
               "revolutions": float((z[-1, 5] - z[0, 5]) / (2 * np.pi)), "mass_final": float(z[-1, 6]),
               "switches": len(sched.switches), "aoc_end": summary(z[-1, :6], c["xf"]), "replays": {}}
        print(json.dumps({k: v for k, v in row.items() if k != "replays"}), flush=True)
        np.savez(out / f"{objective}_extremal.npz", t=np.asarray(tr["t"]), z=z, u=np.asarray(tr["u"]),
                 switch_times=np.asarray(tr.get("switch_times", []), float))
        for name, forces in force_sets().items():
            tag = "ffr_" + objective + "_" + "".join(ch for ch in name if ch.isalnum())
            mee, mean, s = replay(sched, c["x0"], forces, tag)
            row["replays"][name] = {**summary(mee, c["xf"]), "mean": mean, "sec": s}
            if name.startswith("J2 (AOC"):
                ref = mean
            row["replays"][name]["mean_vs_J2"] = {
                "a_m": (mean["a"] - ref["a"]) * 1e3, "e": mean["e"] - ref["e"],
                "i_mdeg": (mean["i_deg"] - ref["i_deg"]) * 1e3}
            print(f"  {name:22s} {json.dumps(row['replays'][name])}", flush=True)
        results[objective] = row
        (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
