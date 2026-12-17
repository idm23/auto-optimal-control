"""The six-joint arm census: 90 minimum-time solves, with what each ran into.

    python benchmarks/arm_census.py OUT.jsonl [--workers 14] [--cases goal4@90 rest11 ...]
        [--seconds 300] [--solves N] [--snapshots DIR] [--set name=value ...]
        [--rule R2=on ...] [--export docs/_static/census/data]

Cases: 10 goals from rest at the origin, each with torque limits at 90%, 80% and
70% of the way from the ends' torques to the free motion's peak (``goal<i>@<pct>``),
and 15 rest-to-rest motions with fixed limits (``rest<i>``). Then each of these again
with joint rate limits (order 2) at 90%, 80% or 70% of the jerk-limited motion's peak
rates (``vgoal<i>@<pct>``, ``vrest<i>``), frozen in ``rate_cases.json``
(``rate_cases.py``); their rows say which limits the answer holds, and which at once.
The position cases (``position_cases.json``) cap the joints that overshoot. The
obstacle cases (``ograze<i>``, ``oblock<i>``, ``owall<i>``; ``obstacle_cases.json``) put
a sphere or a wall in a rest case's way; they are no longer in the census, and run only
with ``--obstacles`` or by name with ``--cases``. Each row records the
outcome, the time, and ``HomotopyResult.diagnostics``: failed evaluations by class,
route steps by outcome, converged answers rejected by check, and rules fired.

With ``--parallel-routes`` each case runs one process per route (three by default).
Keep ``workers * 3`` within the machine's *physical* cores: on hyperthreads two
processes share a core, every case runs at about half speed, and cases near their
wall-clock budget fail (homebox-node-1 has 8 cores: use ``--workers 2``).

``--cap`` is the wall-clock budget of a whole case (``Settings.solve_seconds``: the
reversed problem and the parallel routes included), and a case over it counts as a
failure; the census page uses ``--cap 60``. ``--solves`` caps the route's path solves
(``Settings.max_path_solves``), a budget
that does not depend on the machine or its load. ``--set`` sets a Homotopy attribute
(``--set offset_start=staggered --set width_steps=True``); ``--set
MultiArcShooting.rate_junctions_default=False`` sets a class default; ``--rule
R2=on`` turns a rule of ``auto_optimal_control.route.rules`` on or off. ``--export`` writes each case's
motion for the animated census page (``docs/census.md``), with a manifest of every
case in the directory, so new cases show up on the page by themselves. The summary
at the end adds the counters up over all cases.
"""

import argparse
import ast
import contextlib
import json
import logging
import multiprocessing as mp
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control import examples, shooting
from auto_optimal_control.homotopy import Homotopy, HomotopyResult, HomotopySuccess
from auto_optimal_control.robot import GRAVITY, SIX_JOINT_LINKS, joint_torques
from auto_optimal_control.route import rules
from auto_optimal_control.route.diagnostics import COUNTERS, Diagnostics

sys.path.insert(0, str(Path(__file__).resolve().parent))   # importable from anywhere
from census_export import ArmRow, Torques, export_case, write_manifest

logger = logging.getLogger(__name__)



class RateCase(TypedDict):
    """A case of ``rate_cases.json``: the census case it repeats, the rate limits'
    percentage of its peak rates, and the parameters."""

    base: str
    pct: int
    peak: list[float]
    params: list[float]


class PositionCase(TypedDict):
    """A case of ``position_cases.json``: the case it repeats, the percentage, the joints
    whose position limits bind, the base's final time, and the parameters."""

    base: str
    pct: int
    joints: list[int]
    tf_base: float
    params: list[float]


class ObstacleCase(TypedDict):
    """A case of ``obstacle_cases.json``: the case it repeats, the obstacle's kind, the
    base's final time and its clearance, and the parameters."""

    base: str
    obstacle: str
    tf_base: float
    g_base: float
    params: list[float]


TAU = np.array([5.0, 87.3, 28.5, 2.5, 0.7, 0.2])
J = np.full(6, 30.0)
BOX, TS = ([-.5] * 18, [.5] * 18), (.3, 5.)


@dataclass
class _Census:
    """What :func:`setup` configures, per process (fork-pool workers inherit it), and
    the arms built on first use."""

    args: argparse.Namespace | None = None
    arm: Homotopy | None = None
    torques_of: Torques | None = None
    export: str | None = None
    #: The arm with rate limits ("rates", for rate_cases.json), with position limits
    #: ("positions", order 3, for position_cases.json), with both ("positions_rates") and
    #: with an obstacle ("obstacle_sphere", "obstacle_box", for obstacle_cases.json).
    arms: dict[str, Homotopy] = field(default_factory=dict)


CENSUS = _Census()
RATE_CASES: dict[str, RateCase] = json.loads(Path(__file__).resolve().with_name("rate_cases.json").read_text()) \
    if Path(__file__).resolve().with_name("rate_cases.json").exists() else {}
POSITION_CASES: dict[str, PositionCase] = json.loads(
    Path(__file__).resolve().with_name("position_cases.json").read_text()) \
    if Path(__file__).resolve().with_name("position_cases.json").exists() else {}
OBSTACLE_CASES: dict[str, ObstacleCase] = json.loads(
    Path(__file__).resolve().with_name("obstacle_cases.json").read_text()) \
    if Path(__file__).resolve().with_name("obstacle_cases.json").exists() else {}


def _args() -> argparse.Namespace:
    if CENSUS.args is None:
        raise RuntimeError("arm_census.setup() first")
    return CENSUS.args


def _cache(args: argparse.Namespace) -> Path | None:
    return None if args.cache is None else Path(args.cache)


def arm() -> Homotopy:
    """The arm of the census's own cases (after :func:`setup`).

    Returns
    -------
    Homotopy
        The solver.
    """
    if CENSUS.arm is None:
        raise RuntimeError("arm_census.setup() first")
    return CENSUS.arm


def _configure(h: Homotopy, args: argparse.Namespace) -> None:
    """Apply the run's budget, ``--set`` and ``--rule`` to a Homotopy."""
    h.settings.active_set_seconds = args.seconds
    h.settings.solve_seconds = getattr(args, "cap", None)
    if args.solves:
        h.settings.max_path_solves = args.solves
        h.settings.active_set_seconds = float("inf")
    h.settings.snapshot_dir = args.snapshots
    h.settings.parallel_routes = args.parallel_routes
    for item in args.set or []:
        name, value = item.split("=", 1)
        with contextlib.suppress(ValueError, SyntaxError):
            value = ast.literal_eval(value)
        if name.startswith("MultiArcShooting."):
            setattr(shooting.MultiArcShooting, name.split(".", 1)[1], value)
        else:
            setattr(h.settings, name, value)
    if getattr(args, "census_rules", False):
        rules.apply(h.settings)                 # rules.CENSUS_RULES, the page's configuration
    for item in args.rule or []:
        name, state = item.split("=", 1)
        rules.set_rule(h.settings, name, state.lower() in ("on", "1", "true"))


def rates_homotopy() -> Homotopy:
    """The arm with joint rate limits (built on first use, configured as :func:`arm` is).

    Returns
    -------
    Homotopy
        The solver.
    """
    return _arm_with("rates", rate_limits=True)


def positions_homotopy(rates: bool = False) -> Homotopy:
    """The arm with joint position limits, and rate limits too with ``rates`` (built on
    first use, configured as :func:`arm` is).

    Parameters
    ----------
    rates : bool, default False
        Add the rate limits too.

    Returns
    -------
    Homotopy
        The solver.
    """
    if rates:
        return _arm_with("positions_rates", rate_limits=True, position_limits=True)
    return _arm_with("positions", position_limits=True)


def _arm_with(key: str, *, rate_limits: bool = False, position_limits: bool = False) -> Homotopy:
    """The arm with these limits, built and configured on first use."""
    if key not in CENSUS.arms:
        args = _args()
        h = Homotopy(examples.six_joint_arm_min_time(rate_limits=rate_limits, position_limits=position_limits),
                     cache_dir=_cache(args))
        _configure(h, args)
        CENSUS.arms[key] = h
    return CENSUS.arms[key]


def obstacle_homotopy(kind: str) -> Homotopy:
    """The arm with one obstacle of ``kind`` (built on first use, configured as :func:`arm` is).

    Parameters
    ----------
    kind : str
        ``"sphere"`` or ``"box"``.

    Returns
    -------
    Homotopy
        The solver.
    """
    key = f"obstacle_{kind}"
    if key not in CENSUS.arms:
        args = _args()
        h = Homotopy(examples.six_joint_arm_min_time(obstacle=kind), cache_dir=_cache(args))
        _configure(h, args)
        CENSUS.arms[key] = h
    return CENSUS.arms[key]


def homotopy_for(name: str) -> Homotopy:
    """The Homotopy that solves census case ``name``.

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    Homotopy
        The solver.
    """
    if name in OBSTACLE_CASES:
        return obstacle_homotopy(OBSTACLE_CASES[name]["obstacle"])
    if name in POSITION_CASES:
        return positions_homotopy(rates=POSITION_CASES[name]["base"] in RATE_CASES)
    return rates_homotopy() if name in RATE_CASES else arm()


def _torques() -> Torques:
    """The arm's joint torques as a function of sampled states."""
    q, w, a = (sp.symbols(f"{s}1:7", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, GRAVITY), "numpy")

    def torques(q_mat: NDArray[np.float64], wd: NDArray[np.float64], a_mat: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([np.broadcast_to(np.asarray(v, dtype=float), q_mat.shape[:1])
                         for v in f(q_mat.T, wd.T, a_mat.T)]).T
    return torques


def setup(args: argparse.Namespace) -> None:
    """Configure the census from its arguments and build its arm.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.
    """
    CENSUS.args = args
    CENSUS.export = getattr(args, "export", None)
    warnings.simplefilter("ignore")
    CENSUS.torques_of = _torques()
    h = CENSUS.arm = Homotopy(examples.six_joint_arm_min_time(), cache_dir=_cache(args))
    _configure(h, args)
    logger.info('%s %s', "rules on:", ", ".join(n for n, on in rules.enabled(h.settings).items() if on))


# The free-torque solves' peaks, per goal: params() reads them from here once computed.
_FREE_TORQUES: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}


def params(name: str) -> list[float]:
    """The parameter vector of a case.

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    list[float]
        The values.
    """
    if name in OBSTACLE_CASES:
        return list(OBSTACLE_CASES[name]["params"])
    if name in POSITION_CASES:
        return list(POSITION_CASES[name]["params"])
    if name in RATE_CASES:
        return list(RATE_CASES[name]["params"])
    rng = np.random.default_rng(0)
    goals = [rng.uniform(-1.5, 1.5, 6) for _ in range(10)]
    if name.startswith("rest"):
        g = np.random.default_rng(500 + int(name[4:]))
        x0, xf = g.uniform(-1.5, 1.5, 6), g.uniform(-1.5, 1.5, 6)
        return [float(x) for x in (*x0, *xf, *J, *TAU)]
    goal, pct = name[4:].split("@")
    i = int(goal)
    base = [float(x) for x in (*np.zeros(6), *goals[i], *J)]
    if i not in _FREE_TORQUES:
        r0 = arm().solve([*base, *np.full(6, 1e4)], BOX, TS)
        if not isinstance(r0, HomotopySuccess):
            raise RuntimeError(f"goal {i} with free torques: not solved ({r0.message})")
        z = np.asarray(r0.shooting.trajectory(r0.solution.v, n_points=4001).z)
        tau = (CENSUS.torques_of or _torques())(z[:, :6], z[:, 6:12], z[:, 12:18])
        _FREE_TORQUES[i] = (np.abs(tau).max(0), 1.001 * np.maximum(np.abs(tau[0]), np.abs(tau[-1])))
    peak, ends = _FREE_TORQUES[i]
    return [*base, *(float(x) for x in ends + int(pct) / 100 * (peak - ends).clip(0))]


def run(name: str) -> ArmRow:
    """Solve case ``name``: its census row (a case that raises is a failed row).

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    ArmRow
        The row.
    """
    p: list[float] | None = None
    r: HomotopyResult | None = None
    try:
        p = params(name)
        h = homotopy_for(name)
        h.settings.snapshot_tag = name
        t0 = time.time()
        r = h.solve(p, BOX, TS)
        solution = r.solution if isinstance(r, HomotopySuccess) else None
        row = ArmRow(name=name, exact=solution is not None, sec=round(time.time() - t0, 3),
                     tf=None if solution is None else float(solution.tf), msg=r.message[:80],
                     diagnostics=r.diagnostics.record())
        cap = getattr(CENSUS.args, "cap", None)
        if cap is not None and row["exact"] and row["sec"] > cap:
            # Over the cap is a failure, even if it solved in the end.
            row.update({"exact": False, "tf": None, "msg": f"over the {cap:g} s cap (solved in {row['sec']} s)"})
        if row["exact"] and solution is not None and isinstance(r, HomotopySuccess) and (
                name in RATE_CASES or name in POSITION_CASES or name in OBSTACLE_CASES):
            # Which orders the answer holds, and whether at once (the case's group is
            # only its intent).
            from rate_cases import classify
            row["orders"] = classify(r.shooting, solution.v)
    except Exception as exc:          # a case that raises is a result too
        row = ArmRow(name=name, exact=False, sec=0.0, tf=None, msg=repr(exc)[:80],
                     diagnostics=Diagnostics().summary().record())
    export = CENSUS.export
    if export and p is not None:
        try:
            pc = POSITION_CASES.get(name)
            rates = name in RATE_CASES or (pc is not None and pc["base"] in RATE_CASES)
            oc = OBSTACLE_CASES.get(name)
            export_case(export, name, p, row, r if row["exact"] else None, CENSUS.torques_of, rates=rates,
                        positions=pc["joints"] if pc is not None else None,
                        obstacle=oc["obstacle"] if oc is not None else None)
        except Exception as exc:      # the census result stands without the page's copy
            logger.info(f"export of {name} failed: {exc!r}")
    return row


def summary(rows: Sequence[ArmRow]) -> None:
    """Log how many cases solved, and how fast.

    Parameters
    ----------
    rows : Sequence[ArmRow]
        The census's rows.
    """
    ok = [r for r in rows if r["exact"]]
    secs = sorted(r["sec"] for r in ok)
    logger.info(f"solved {len(ok)} of {len(rows)}; under 60 s: {sum(s < 60 for s in secs)}; "
                f"under 5 s: {sum(s < 5 for s in secs)}; "
                f"mean {sum(secs) / len(secs) if secs else float('nan'):.3f} s")
    for tag in ("goal", "rest", "vgoal", "vrest", "pgoal", "prest", "pvgoal", "pvrest",
                "ograze", "oblock", "owall"):
        part = [r for r in rows if r["name"].startswith(tag) and r["name"][len(tag):][:1].isdigit()]
        if part:
            ok_ = [r for r in part if r["exact"]]
            logger.info(f"  {tag}: solved {len(ok_)} of {len(part)}; "
                        f"under 60 s: {sum(r['sec'] < 60 for r in ok_)}")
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
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--cap", type=float, default=None,
                    help="wall-clock seconds per case, everything included; a case over "
                         "it is a failure (Homotopy.solve_seconds)")
    ap.add_argument("--solves", type=int, default=0)
    ap.add_argument("--snapshots", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--set", action="append")
    ap.add_argument("--census-rules", action="store_true",
                    help="turn on rules.CENSUS_RULES, the page's configuration (--rule after it)")
    ap.add_argument("--rule", action="append")
    ap.add_argument("--export", default=None,
                    help="write each case's motion for the census page to this directory "
                         "(docs/_static/census/data)")
    ap.add_argument("--parallel-routes", action="store_true",
                    help="run R15's routes at once (each case then uses one core per route)")
    ap.add_argument("--obstacles", action="store_true",
                    help="add the obstacle cases (obstacle_cases.json), which the census "
                         "and its page leave out")
    args = ap.parse_args(argv)
    setup(args)
    names = args.cases or ([f"goal{i}@{p}" for i in range(10) for p in (90, 80, 70)]
                           + [f"rest{i}" for i in range(15)] + list(RATE_CASES)
                           + list(POSITION_CASES)
                           + (list(OBSTACLE_CASES) if args.obstacles else []))
    # Every arm the cases need is built before the workers fork.
    for n in names:
        homotopy_for(n)
    rows: list[ArmRow] = []
    # Workers that may start processes of their own (Homotopy.parallel_routes): a
    # ProcessPoolExecutor's are not daemonic, unlike a Pool's.
    from concurrent.futures import ProcessPoolExecutor, as_completed
    if args.workers == 1:
        # One worker reuses one process for every case anyway: run them here, so that
        # the routes R15 forks (one per core) are the only other processes.
        with Path(args.out).open("w") as fo:
            for n in names:
                row = run(n)
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool, \
                Path(args.out).open("w") as fo:
            for fut in as_completed([pool.submit(run, n) for n in names]):
                row = fut.result()
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
    summary(rows)
    if args.export:
        logger.info(f"exported {write_manifest(args.export)} cases to {args.export}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
