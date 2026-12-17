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
import sys
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from analytical_astro_prop import EARTH
from numpy.typing import NDArray
from raise_export import export
from raise_model import (
    FUEL_FACTOR,
    LABELS,
    TIGHT,
    UNITS,
    RaiseRow,
    Replay,
    Schedule,
    TransferCase,
    case,
    force_sets,
    homotopy,
    problem_frame,
    replay,
    resolve,
    resolve_forces,
    summary,
    thrust_directions,
)

from auto_optimal_control.averaged import through_average
from auto_optimal_control.build import Trajectory
from auto_optimal_control.homotopy import HomotopySuccess, reached
from auto_optimal_control.route.diagnostics import Json
from auto_optimal_control.shooting import ArcTrajectory

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)




def main() -> None:
    """Plan the raise, fly it under each force set and write the results."""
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
    """Re-solve under the full forces, fly both plans through them, and compare.

    Parameters
    ----------
    objective : str
        ``"time"`` or ``"fuel"``.
    r : HomotopySuccess
        The plan under J2.
    tr : Trajectory | ArcTrajectory
        Its trajectory.
    sched : Schedule
        Its thrust schedule.
    c : TransferCase
        The case.
    q : NDArray[np.float64]
        Rotation to the problem's frame.
    args : argparse.Namespace
        The parsed arguments.
    out : Path
        Where the results are written.

    Returns
    -------
    dict[str, Json] | None
        The comparison, or ``None`` if the re-solve failed.
    """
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
    cos = np.sum(thrust_directions(tr, ts) * thrust_directions(trf, ts), axis=1)[on]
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
