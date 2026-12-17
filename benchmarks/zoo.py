"""The problem zoo: other people's optimal control problems, plugged in as stated.

    python benchmarks/zoo.py OUT.jsonl [--cases robbins glider ...] [--cap 60]
        [--build-cap 900] [--workers 4] [--cache DIR] [--census-rules]
        [--costates box|sphere] [--half-width 10] [--seed 0]

The arm and orbit censuses are one family of problems each. The zoo asks the other
question: does a problem someone else wrote down solve with no help? Its problems are
the 22 of `OptimalControlProblems.jl
<https://github.com/control-toolbox/OptimalControlProblems.jl>`_ (control-toolbox, MIT),
with the catalogue's default parameters, written here in SymPy as close to the
catalogue's statement as :class:`~auto_optimal_control.problem.OptimalControlProblem`
allows. Each :class:`Case` says what had to change (``changes``) and why.

Each problem gets the same inputs: a box of initial costates, the same for every
problem (``[-10, 10]`` in every component; ``--half-width``), and for a free final time
the range ``[tf / 3, 3 tf]`` around the catalogue's own initial guess of ``t_f`` (what a
direct solver is given). ``--costates sphere`` draws the costates as
``lambda = d / p0`` instead, with ``(p0, d)`` uniform on the unit sphere of
``n + 1`` dimensions and ``p0 > 0``: every direction, at every scale (the normalized
costates of Caillau, Cots & Gergaud's geometric preconditioning).

The reference objective is the catalogue's (``ext/MetaData/references``: JuMP with the
trapezoidal rule and Ipopt, on the catalogue's default grid, 200 to 600 steps). It is a
discretization, so it agrees with the exact optimum to about the square of the step.

Each case runs in a process of its own: the build (derivation and compilation) has its
own budget, ``--build-cap``, and the solve ``--cap`` (``Settings.solve_seconds``). A row
records the outcome as one of:

- ``unsupported``: the statement has a feature the problem class lacks (``reason``);
- ``derive``: the derivation raised (for instance a control law with no closed form);
- ``build``: generating or compiling the kernels raised or ran out of time;
- ``unsolved``: the solve ended with no exact extremal;
- ``solved``: an exact extremal, with its objective against the reference.
"""

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
import traceback
import warnings
from collections.abc import Sequence
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from zoo_problems import ZOO, Case

from auto_optimal_control.homotopy import HomotopySuccess
from auto_optimal_control.route.diagnostics import Json, as_json
from auto_optimal_control.shooting import Sampler

__all__ = [
    "ZOO",
    "Case",
    "costate_sampler",
    "main",
    "run_case",
]


logger = logging.getLogger(__name__)


# =============================================================================
# The run
# =============================================================================

def costate_sampler(kind: str, n: int, half_width: float) -> tuple[list[float], list[float]] | Sampler:
    """The costate distribution every problem gets: a box, or the sphere (module doc).

    Parameters
    ----------
    kind : str
        ``"box"`` or ``"sphere"``.
    n : int
        Number of states.
    half_width : float
        Half-width of the box.

    Returns
    -------
    tuple[list[float], list[float]] | Sampler
        The distribution.
    """
    if kind == "box":
        return ([-half_width] * n, [half_width] * n)

    def sphere(rng: Generator) -> NDArray[np.float64]:
        z = rng.standard_normal(n + 1)
        z /= np.linalg.norm(z)
        return z[1:] / max(abs(z[0]), 1e-12)
    return sphere


def run_case(name: str, args: argparse.Namespace) -> dict[str, Json]:
    """One case, in its own process: build, then solve; the row of the census.

    Parameters
    ----------
    name : str
        The case's name.
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    dict[str, Json]
        The row.
    """
    warnings.simplefilter("ignore")
    row: dict[str, Json] = {"name": name}
    t0 = time.perf_counter()
    try:
        case = ZOO[name]()
    except Exception as exc:
        return {**row, "outcome": "unsupported", "reason": f"the port raised {exc!r}"}
    row.update(reference=case.reference, changes=case.changes)
    if case.unsupported:
        return {**row, "outcome": "unsupported", "reason": case.unsupported}
    problem = case.problem
    if problem is None:
        return {**row, "outcome": "unsupported", "reason": "the port states no problem"}
    from auto_optimal_control.homotopy import Homotopy
    from auto_optimal_control.pontryagin import derive
    try:
        derive(problem)
    except Exception as exc:
        return {**row, "outcome": "derive", "reason": f"{type(exc).__name__}: {exc}"[:300],
                "build_sec": round(time.perf_counter() - t0, 3)}
    try:
        h = Homotopy(problem, cache_dir=args.cache)
        _ = h.family.exact_kernels            # build the exact kernels now, outside the solve's clock
    except Exception as exc:
        return {**row, "outcome": "build", "reason": f"{type(exc).__name__}: {exc}"[:300],
                "trace": traceback.format_exc()[-1500:],
                "build_sec": round(time.perf_counter() - t0, 3)}
    row["build_sec"] = round(time.perf_counter() - t0, 3)
    row["policy"] = h.policy_text
    h.settings.solve_seconds = args.cap
    h.settings.active_set_seconds = args.cap
    if args.census_rules:
        from auto_optimal_control.route import rules
        rules.apply(h.settings)
    n = len(problem.states)
    costates = costate_sampler(args.costates, n, args.half_width)
    final = None
    if problem.free_final_time:
        if case.tf_guess is None:
            return {**row, "outcome": "unsupported", "reason": "free t_f without a guess of it"}
        final = (case.tf_guess / 3, case.tf_guess * 3)
    t1 = time.perf_counter()
    try:
        r = h.solve([], costates, final, seed=args.seed)
    except Exception as exc:
        return {**row, "outcome": "unsolved", "reason": f"raised {type(exc).__name__}: {exc}"[:300],
                "trace": traceback.format_exc()[-1500:],
                "sec": round(time.perf_counter() - t1, 3)}
    row["sec"] = round(time.perf_counter() - t1, 3)
    row["msg"] = r.message[:200]
    row["diagnostics"] = as_json(r.diagnostics)
    if not isinstance(r, HomotopySuccess):
        return {**row, "outcome": "unsolved"}
    assert isinstance(r, HomotopySuccess), r.message
    row.update(outcome="solved", objective=float(r.objective), tf=float(r.solution.tf),
               rel=float((r.objective - case.reference) / max(abs(case.reference), 1e-12)),
               arcs=[str(a)[:80] for a in r.arcs])
    from auto_optimal_control.conjugate import ConjugateTimes, conjugate_times
    try:
        if r.shooting is None:
            raise ValueError("the result has no shooting problem")
        rep = conjugate_times(r.shooting, r.solution.v)
        row["conjugate"] = ({"times": list(rep.times), "fixed_final_state": rep.fixed_final_state,
                             "refuted": rep.local_minimum_refuted}
                            if isinstance(rep, ConjugateTimes) else {"skipped": rep.reason})
    except Exception as exc:
        row["conjugate"] = {"error": repr(exc)[:200]}
    return row


def _child(name: str, args: argparse.Namespace, path: Path) -> None:
    try:
        row = run_case(name, args)
    except BaseException as exc:          # a row even for a crash
        row = {"name": name, "outcome": "crash", "reason": repr(exc)[:300],
               "trace": traceback.format_exc()[-1500:]}
    Path(path).write_text(json.dumps(row))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the zoo from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default None
        Command-line arguments (default: the process's).
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--cap", type=float, default=60.0, help="solve seconds per case")
    ap.add_argument("--build-cap", type=float, default=900.0,
                    help="seconds for the derivation and compilation of a case")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--census-rules", action="store_true",
                    help="turn on rules.CENSUS_RULES (the arm census's configuration)")
    ap.add_argument("--costates", choices=("box", "sphere"), default="box")
    ap.add_argument("--half-width", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    names = args.cases or list(ZOO)
    tmp = Path(args.out).with_suffix(".parts")
    tmp.mkdir(exist_ok=True)
    ctx = mp.get_context("fork")
    pending: list[str] = list(names)
    running: dict[str, tuple[BaseProcess, float, Path]] = {}
    rows: list[dict[str, Json]] = []
    with Path(args.out).open("w") as fo:
        while pending or running:
            while pending and len(running) < args.workers:
                name = pending.pop(0)
                part = tmp / f"{name}.json"
                part.unlink(missing_ok=True)
                pr = ctx.Process(target=_child, args=(name, args, part))
                pr.start()
                running[name] = (pr, time.time(), part)
            time.sleep(0.5)
            for name, (pr, started, part) in list(running.items()):
                limit = args.build_cap + args.cap + 120
                if pr.is_alive() and time.time() - started < limit:
                    continue
                if pr.is_alive():
                    pr.kill()
                    pr.join()
                    row: dict[str, Json] = {"name": name, "outcome": "build",
                           "reason": f"over {limit:.0f} s in all (killed)"}
                else:
                    pr.join()
                    row = json.loads(part.read_text()) if part.exists() else {
                        "name": name, "outcome": "crash", "reason": f"exit {pr.exitcode}"}
                del running[name]
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                logger.info(f"{name:28s} {row['outcome']:11s} "
                            + (f"{row['sec']:8.2f} s  J {row['objective']:.8g}  ref "
                               f"{row['reference']:.8g}  rel {row['rel']:+.1e}"
                               if row["outcome"] == "solved" else
                               str(row.get("reason") or row.get("msg", ""))[:110]))
    counts: dict[str, int] = {}
    for r in rows:
        outcome = str(r["outcome"])
        counts[outcome] = counts.get(outcome, 0) + 1
    logger.info('%s %s', "outcomes:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
