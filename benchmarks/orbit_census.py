"""The orbit transfer census: low-thrust transfers around the Earth, with what each ran into.

    python benchmarks/orbit_census.py OUT.jsonl [--cases raise3 jgto1 ...] [--cap 300]
        [--parallel-routes] [--cache DIR] [--rule R2=on ...] [--export DIR] [--no-seed]
        [--verbose 1]

A ladder of minimum-time transfers (:func:`auto_optimal_control.orbits.low_thrust_transfer`),
each family in order of falling thrust, so of more and more revolutions:

- ``raise<i>``: a coplanar raise between circular equatorial orbits, from 1.1 to 1.3
  Earth radii (638 to 1913 km up);
- ``incl<i>``: the same raise with a 10 degree plane change;
- ``gto<i>``: from a geostationary transfer orbit (perigee 250 km, apogee 35,786 km,
  7 degrees) to the geostationary orbit;
- ``fuel<i>``: the raise at minimum propellant, with ``t_f`` fixed (:func:`_fuel_case`).

Each case starts from the exact answers of its :func:`neighbours` solved before it in the
run (its two-body twin, the case before it on its ladder), and from the costate draws
when none continues to it; ``--no-seed`` uses the draws alone.

Each case is two-body; ``j`` before its name (``jraise3``) adds the Earth's J2. The thrust
``T`` is the initial thrust acceleration in units of surface gravity, and the exhaust
speed is that of a 3000 s ion engine throughout. The final time is searched in [0.3, 4]
times Edelbaum's estimate ``dv / T`` and the costates in a box of half-width ``1 / T``
(a minimum-time costate is how the arrival time moves with the elements). The rules are
the arm census's, ``rules.CENSUS_RULES`` (``RULES``): one configuration of one solver.

``--cap`` is the wall-clock budget of a case (``Settings.solve_seconds``) and a case over
it is a failure. ``--export`` writes each case for the census page
(``docs/orbit_census.md``) with a manifest of the directory.
"""

import argparse
import json
import logging
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from analytical_astro_prop import EARTH, CanonicalUnits, keplerian_to_equinoctial

from auto_optimal_control.homotopy import Homotopy, HomotopyResult, HomotopySuccess
from auto_optimal_control.orbits import low_thrust_transfer
from auto_optimal_control.route import rules
from auto_optimal_control.route.diagnostics import COUNTERS, Diagnostics

sys.path.insert(0, str(Path(__file__).resolve().parent))   # importable from anywhere
from orbit_export import CensusRow, OrbitCase, export_case, write_manifest

logger = logging.getLogger(__name__)

# The censuses' one configuration (the arm census's too): rules.CENSUS_RULES.
RULES = rules.CENSUS_RULES
UNITS = CanonicalUnits.of(EARTH)
C = 3000 * 9.80665 / 1000 / UNITS.speed          # Isp 3000 s
R = EARTH.radius
# (a in Earth radii, e, i in degrees) from and to, and the thrust ladder
FAMILIES = {
    "raise": (((1.1, 0, 0), (1.3, 0, 0)),
              (0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001)),
    "incl": (((1.1, 0, 10), (1.3, 0, 0)), (0.03, 0.01, 0.003, 0.001, 0.0003)),
    "gto": ((((2 * R + 250 + 35786) / 2 / R, (35786 - 250) / (2 * R + 250 + 35786), 7),
             (42164.137 / R, 0, 0)), (0.01, 0.003, 0.001, 0.0003)),
}
# Minimum fuel: the coplanar raise at three of its rungs, with t_f fixed at multiples of
# the rung's minimum time (the census of 2026-11-26, two-body and with J2).
FUEL_RUNGS = (0, 2, 4)                  # raise0, raise2, raise4: 0.05, 0.01, 0.002 g
FUEL_FACTORS = (1.2, 1.5, 2.0)
MIN_TIME = {(0, False): 3.5836497325604464, (2, False): 7.776290810352053,
            (4, False): 38.302137443747554, (0, True): 3.5877499037007574,
            (2, True): 7.789408936905352, (4, True): 38.379028737254295}


@dataclass
class Census:
    """One run: its arguments, its solver per objective (built on first use) and its
    exact answers by case. Each case starts from its neighbours' answers
    (``Homotopy.solve(start=)``, :func:`neighbours`) when they were solved before it."""

    args: argparse.Namespace
    homotopies: dict[str, Homotopy] = field(default_factory=dict)
    solved: dict[str, HomotopySuccess] = field(default_factory=dict)


def edelbaum(a0: float, i0: float, af: float, i_f: float) -> float:
    """Edelbaum's dv between circular orbits of radii ``a0``, ``af`` and inclinations
    ``i0``, ``i_f`` (degrees).

    Parameters
    ----------
    a0 : float
        Radius of the initial orbit.
    i0 : float
        Its inclination, in degrees.
    af : float
        Radius of the final orbit.
    i_f : float
        Its inclination, in degrees.

    Returns
    -------
    float
        The change of speed.
    """
    v0, vf = a0 ** -0.5, af ** -0.5
    return float(np.sqrt(v0 ** 2 + vf ** 2
                         - 2 * v0 * vf * np.cos(np.pi / 2 * np.radians(abs(i_f - i0)))))


def case_names() -> list[str]:
    """The census's cases, in the order they run.

    Returns
    -------
    list[str]
        The names.
    """
    sizes = {**{fam: len(ladder) for fam, (_, ladder) in FAMILIES.items()},
             "fuel": len(FUEL_RUNGS) * len(FUEL_FACTORS)}
    return [f"{j}{fam}{i}" for fam, n in sizes.items() for j in ("", "j") for i in range(n)]


def case(name: str) -> OrbitCase:
    """The census case ``name``: its family, J2, thrust, parameters and search boxes.

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    OrbitCase
        The case.
    """
    known = set(FAMILIES) | {"fuel"}
    j2 = name.startswith("j") and name[1:].rstrip("0123456789") in known
    base = name[1:] if j2 else name
    fam = base.rstrip("0123456789")
    if fam not in known or fam == base:
        raise KeyError(f"no census case {name!r}")
    if fam == "fuel":
        return _fuel_case(int(base[len(fam):]), j2)
    (start, target), ladder = FAMILIES[fam]
    i = int(base[len(fam):])
    tangent = ladder[i]
    (a0, e0, i0), (af, ef, i_f) = start, target
    x0 = keplerian_to_equinoctial(a0, e0, np.radians(i0), 0, 0, 0)
    xf = keplerian_to_equinoctial(af, ef, np.radians(i_f), 0, 0, 0)[:5]
    # From an eccentric orbit, Edelbaum from its perigee: a rough guess, inside the box.
    dv = edelbaum(a0 * (1 - e0), i0, af, i_f)
    est = dv / tangent
    return OrbitCase({
        "family": fam, "j2": j2, "objective": "time", "T": tangent, "c": C,
        "setting": f"T = {tangent:g} g" + (", J2" if j2 else ""),
        "from": [float(x) for x in start], "to": [float(x) for x in target],
        "params": [tangent, C, EARTH.J[2] if j2 else 0.0, *map(float, x0), *map(float, xf)],
        "xf": [float(x) for x in xf], "tf_estimate": est,
        "costates": ([-1 / tangent] * 7, [1 / tangent] * 7), "final_time": (0.3 * est, 4 * est)})


def neighbours(name: str) -> list[str]:
    """The cases a case starts from, nearest first.

    For a J2 case its two-body twin, then the case before it on its ladder (the thrust
    above; for minimum fuel the shorter ``t_f`` at the same thrust, then the same ``t_f``
    factor at the thrust above). A census runs each family's ladder in order, two-body
    first, so these come before it.

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    list[str]
        Their names.
    """
    case(name)                                   # a KeyError for no such case
    j = "j" if name.startswith("j") and name[1:].rstrip("0123456789") in (*FAMILIES, "fuel") \
        else ""
    base = name[len(j):]
    fam = base.rstrip("0123456789")
    i = int(base[len(fam):])
    out = [base] if j else []
    if fam == "fuel":
        if i % len(FUEL_FACTORS):
            out.append(f"{j}fuel{i - 1}")                   # the shorter t_f
        if i >= len(FUEL_FACTORS):
            out.append(f"{j}fuel{i - len(FUEL_FACTORS)}")   # the thrust above
    elif i:
        out.append(f"{j}{fam}{i - 1}")
    return out


def _fuel_case(i: int, j2: bool) -> OrbitCase:
    """``fuel<i>``: the raise at rung ``FUEL_RUNGS[i // 3]`` with the throttle free in [0, 1]
    and ``t_f`` fixed at ``FUEL_FACTORS[i % 3]`` times that rung's minimum time. The
    costates are in a box of half-width ``1 / c``: a minimum-fuel costate is how the
    propellant spent moves with the elements, and the thrust's cost is ``T delta / c``."""
    if not 0 <= i < len(FUEL_RUNGS) * len(FUEL_FACTORS):
        raise KeyError(f"no census case {'j' if j2 else ''}fuel{i}")
    rung, factor = FUEL_RUNGS[i // len(FUEL_FACTORS)], FUEL_FACTORS[i % len(FUEL_FACTORS)]
    base = case(("j" if j2 else "") + f"raise{rung}")
    t_min = MIN_TIME[(rung, j2)]
    tf = factor * t_min
    duration = base["T"]
    out = base.copy()
    out.update({"family": "fuel", "objective": "fuel",
                "setting": f"T = {duration:g} g, {factor:g}× the minimum time" + (", J2" if j2 else ""),
                "params": [*base["params"], tf], "tf_min": t_min, "tf_factor": factor,
                "mass_min_time": 1 - duration * t_min / C, "tf_estimate": tf,
                "costates": ([-1 / C] * 7, [1 / C] * 7), "final_time": None})
    return out


def _homotopy(census: Census, objective: str) -> Homotopy:
    """The census's solver for ``objective``, built on first use (outside a case's time):
    minimum fuel's exact kernels carry the throttle's singular arcs, minutes to
    generate, so they are built here too."""
    if objective not in census.homotopies:
        args = census.args
        h = Homotopy(low_thrust_transfer(objective=objective, zonal_degree=2),
                     cache_dir=None if args.cache is None else Path(args.cache))
        for r in RULES:
            rules.set_rule(h.settings, r, True)
        for item in args.rule or []:
            name, state = item.split("=", 1)
            rules.set_rule(h.settings, name, state.lower() in ("on", "1", "true"))
        h.settings.solve_seconds = args.cap
        h.settings.active_set_seconds = args.cap
        h.settings.parallel_routes = args.parallel_routes
        h.log.verbose = args.verbose
        if h.family.bang_bang:
            _ = h.family.exact_kernels                # build the exact kernels now
        census.homotopies[objective] = h
        logger.info('%s %s', f"{objective}: rules on:", ", ".join(
            n for n, on in rules.enabled(h.settings).items() if on))
    return census.homotopies[objective]


def run(census: Census, name: str) -> CensusRow:
    """Solve case ``name``: its census row (a case that raises is a failed row).

    Parameters
    ----------
    census : Census
        The census's settings and solvers.
    name : str
        The case's name.

    Returns
    -------
    CensusRow
        The row.
    """
    c: OrbitCase | None = None
    r: HomotopyResult | None = None
    try:
        c = case(name)
        h = _homotopy(census, c["objective"])
        h.settings.snapshot_tag = name
        t0 = time.time()
        starts = [] if census.args.no_seed else [census.solved[n] for n in neighbours(name)
                                                 if n in census.solved]
        r = h.solve(c["params"], c["costates"], c["final_time"], start=starts)
        if isinstance(r, HomotopySuccess):
            census.solved[name] = r
        row = _row(census, name, c, r, time.time() - t0)
    except Exception as exc:          # a case that raises is a result too
        row = CensusRow(name=name, exact=False, sec=0.0, tf=None, msg=repr(exc)[:80],
                        diagnostics=Diagnostics().summary().record())
    if c is not None:
        _export(census, name, c, row, r)
    return row


def _row(census: Census, name: str, c: OrbitCase, r: HomotopyResult, sec: float) -> CensusRow:
    """The census row of case ``name`` (``c``) from its result ``r`` in ``sec`` seconds."""
    solution = r.solution if isinstance(r, HomotopySuccess) else None
    row = CensusRow(name=name, exact=solution is not None, sec=round(sec, 3),
                    tf=None if solution is None else float(solution.tf), msg=r.message[:80],
                    tf_estimate=c["tf_estimate"], diagnostics=r.diagnostics.record())
    cap = census.args.cap
    if row["exact"] and row["sec"] > cap:
        row.update({"exact": False, "tf": None, "msg": f"over the {cap:g} s cap (solved in {row['sec']} s)"})
    if row["exact"] and solution is not None and isinstance(r, HomotopySuccess):
        tr = r.shooting.trajectory(solution.v, n_points=2000)
        z, u = np.asarray(tr.z), np.asarray(tr.u)
        row.update({"revolutions": float((z[-1, 5] - z[0, 5]) / (2 * np.pi)),
                    "mass_final": float(z[-1, 6]),
                    "end_error": float(np.abs(z[-1, :5] - np.asarray(c["xf"])).max()),
                    "days": float(solution.tf) * UNITS.time / 86400, "objective": float(r.objective)})
        if c["objective"] == "fuel":
            on = u[:, 3] > 0.5
            row["switches"] = int(np.count_nonzero(on[1:] != on[:-1]))
            if "mass_min_time" in c:
                row["mass_min_time"] = c["mass_min_time"]
    return row


def _export(census: Census, name: str, c: OrbitCase, row: CensusRow, r: HomotopyResult | None) -> None:
    if census.args.export:
        try:
            export_case(census.args.export, name, c, row, r if row["exact"] else None)
        except Exception as exc:      # the census result stands without the page's copy
            logger.info(f"export of {name} failed: {exc!r}")


def all_neighbours(name: str) -> list[str]:
    """Every solved case next to a case, either way.

    Its twin (J2 or two-body) and the cases beside it on its ladder (for minimum fuel:
    the next ``t_f`` at the same thrust, and the same ``t_f`` factor at the next thrust).

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    list[str]
        Their names.
    """
    case(name)
    j = "j" if name.startswith("j") and name[1:].rstrip("0123456789") in (*FAMILIES, "fuel") \
        else ""
    base = name[len(j):]
    fam = base.rstrip("0123456789")
    i = int(base[len(fam):])
    out = [base if j else "j" + base]
    if fam == "fuel":
        k = len(FUEL_FACTORS)
        n = len(FUEL_RUNGS) * k
        out += [f"{j}fuel{m}" for m in (i - 1, i + 1) if 0 <= m < n and m // k == i // k]
        out += [f"{j}fuel{m}" for m in (i - k, i + k) if 0 <= m < n]
    else:
        out += [f"{j}{fam}{m}" for m in (i - 1, i + 1) if 0 <= m < len(FAMILIES[fam][1])]
    return out


def sweep(census: Census, name: str, row: CensusRow) -> CensusRow:
    """Solve a case again from every solved neighbour, and keep the least objective.

    The row keeps the first solve's time; ``sweep_sec`` is the sweep's.

    Parameters
    ----------
    census : Census
        The census's settings and solvers.
    name : str
        The case's name.
    row : CensusRow
        The case's row.

    Returns
    -------
    CensusRow
        The row, changed if a neighbour led to a lower cost.
    """
    c = case(name)
    h = _homotopy(census, c["objective"])
    starts = [census.solved[n] for n in all_neighbours(name) if n in census.solved]
    if not starts:
        return row
    t0 = time.time()
    try:
        r = h.solve(c["params"], c["costates"], c["final_time"], start=starts,
                    start_least=True, start_only=True)
    except Exception as exc:
        logger.info(f"sweep of {name} failed: {exc!r}")
        return row
    old = census.solved.get(name)
    if not isinstance(r, HomotopySuccess) or (old is not None and not r.objective < old.objective * (1 - 1e-9)):
        return row
    census.solved[name] = r
    new = _row(census, name, c, r, row["sec"] if row["exact"] else time.time() - t0)
    new.update({"sweep_sec": round(time.time() - t0, 3),
                "objective_before": None if old is None else float(old.objective),
                "msg": ("from the sweep: " + r.message)[:80]})
    _export(census, name, c, new, r)
    return new


def summary(rows: Sequence[CensusRow]) -> None:
    """Log how many cases solved, and how fast.

    Parameters
    ----------
    rows : Sequence[CensusRow]
        The census's rows.
    """
    ok = [r for r in rows if r["exact"]]
    secs = sorted(r["sec"] for r in ok)
    logger.info(f"solved {len(ok)} of {len(rows)}; under 60 s: {sum(s < 60 for s in secs)}; "
                f"mean {sum(secs) / len(secs) if secs else float('nan'):.3f} s")
    for fam in (*FAMILIES, "fuel"):
        for j in ("", "j"):
            part = [r for r in rows if r["name"].rstrip("0123456789") == j + fam]
            if part:
                ok_ = [r for r in part if r["exact"]]
                most = max((r.get("revolutions", 0.0) for r in ok_), default=0.0)
                logger.info(f"  {j + fam}: solved {len(ok_)} of {len(part)}; up to {most:.1f} revolutions")
    for part in COUNTERS:
        total: dict[str, int] = {}
        for r in rows:
            for k, n in r["diagnostics"][part].items():
                total[k] = total.get(k, 0) + n
        logger.info(f"  {part}: " + ", ".join(f"{k} {n}" for k, n in
                                              sorted(total.items(), key=lambda kv: -kv[1])))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the census from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default None
        Command-line arguments (default: the process's).
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--cap", type=float, default=300.0,
                    help="wall-clock seconds per case; a case over it is a failure")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rule", action="append")
    ap.add_argument("--export", default=None,
                    help="write each case for the census page to this directory "
                         "(docs/_static/orbit_census/data)")
    ap.add_argument("--parallel-routes", action="store_true",
                    help="run R15's routes at once (one core per route)")
    ap.add_argument("--verbose", type=int, default=0, help="the solver's narration: 1 or 2")
    ap.add_argument("--no-seed", action="store_true",
                    help="solve every case from the costate draws, not from its neighbours")
    ap.add_argument("--sweeps", type=int, default=1,
                    help="passes over the cases: after the first, each case is continued from "
                         "all its solved neighbours and keeps the least extremal")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    census = Census(args)
    names = args.cases or case_names()
    rows: list[CensusRow] = []
    with Path(args.out).open("w") as fo:
        for n in names:
            row = run(census, n)
            rows.append(row)
            logger.info(json.dumps({k: v for k, v in row.items() if k != "diagnostics"}))
            fo.write(json.dumps(row) + "\n")
            fo.flush()
    for k in range(1, args.sweeps):
        # Each sweep takes every case again from all its solved neighbours, either way,
        # and keeps the least extremal: a two-body answer may continue from its J2
        # twin's better one, a rung from the rung below.
        changed = 0
        for i, n in enumerate(names):
            new = sweep(census, n, rows[i])
            if new is not rows[i]:
                changed += 1
                rows[i] = new
                logger.info(json.dumps({key: v for key, v in new.items() if key != "diagnostics"}))
        logger.info(f"sweep {k}: {changed} cases changed")
        if args.sweeps > 1:
            with Path(args.out).open("w") as fo:
                for row in rows:
                    fo.write(json.dumps(row) + "\n")
    summary(rows)
    if args.export:
        logger.info(f"exported {write_manifest(args.export)} cases to {args.export}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
