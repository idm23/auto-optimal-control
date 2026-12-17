"""Failed steps kept on disk: load one, rebuild its shooting problem, solve it again."""

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route import path_problem, structures, widths
from auto_optimal_control.route.diagnostics import Snapshot

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.route.solver import Solver


def load_snapshot(path: str | Path) -> Snapshot:
    """A snapshot written by :meth:`Diagnostics.snapshot`.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    Snapshot
        The snapshot.
    """
    with Path(path).open("rb") as fi:
        return pickle.load(fi)


def rebuild(
    solver: "Solver", snap: Snapshot, at: Literal["attempt", "before"] = "attempt",
) -> "tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], float, NDArray[np.float64]]":
    """The shooting problem and seed of a snapshot: ``(shoot, guess, le, off)``.

    ``at="attempt"`` rebuilds the failed step (its structure and seed at the step's
    target), ``at="before"`` the consistent solution the step started from.
    ``solver`` is a solve of the same problem (:meth:`~auto_optimal_control.homotopy.Homotopy.at`).

    Parameters
    ----------
    solver : Solver
        The solver.
    snap : Snapshot
        The snapshot.
    at : Literal[attempt, before], default 'attempt'
        ``"attempt"`` or ``"before"``.

    Returns
    -------
    tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], float, NDArray[np.float64]]
        The shooting problem, the seed, the weight and the offsets.
    """
    solver = solver.at(np.asarray(snap["params"], dtype=float))
    side = snap[at]
    arcs, values, base = side["arcs"], side["values"], side["base"]
    le, off = side["le"], np.asarray(side["off"], dtype=float)
    entries, values = structures.mas_entries(solver, arcs, values)
    sh = path_problem.smoothed(solver, entries, solver.family.eps_at(le), off)
    guess = sh.pack_arcs(base, values) if arcs else np.asarray(base, dtype=float)
    return sh, guess, le, off


def replay(
    solver: "Solver", snap: Snapshot, at: Literal["attempt", "before"] = "attempt",
) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution, dict[str, int]]":
    """Solve a snapshot's step again with ``solver``'s current rules: ``(shoot, sol, failures)``,
    with ``failures`` the evaluations that failed, by class.

    Parameters
    ----------
    solver : Solver
        The solver.
    snap : Snapshot
        The snapshot.
    at : Literal[attempt, before], default 'attempt'
        ``"attempt"`` or ``"before"``.

    Returns
    -------
    tuple[MultiArcShooting | SingleShooting, ShootingSolution, dict[str, int]]
        The shooting problem, the result and the failures by class.
    """
    from auto_optimal_control.arcs.records import SolveScope

    solver = solver.at(np.asarray(snap["params"], dtype=float))
    side = snap[at]
    sink, SolveScope.sink = SolveScope.sink, {}
    try:
        sh, r = widths.solve_structure(solver, side["arcs"], side["values"], side["base"], side["le"],
                                       np.asarray(side["off"], dtype=float), snap["path_tol"])
        return sh, r, dict(SolveScope.sink)
    finally:
        SolveScope.sink = sink
