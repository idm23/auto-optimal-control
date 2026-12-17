"""What a solve ran into: failures by class, rules fired, answers rejected, and snapshots.

:class:`~auto_optimal_control.homotopy.Homotopy` keeps one :class:`Diagnostics`
per solve and returns it as ``HomotopyResult.diagnostics``. The counters are the
failure taxonomy that solver rules are judged on
(``docs/notes/structure_certificates.md``, "How a rule is specified"):

- ``evaluations``: failed residual evaluations, by
  :attr:`~auto_optimal_control.shooting.ShootingError.failure`, and
  ``"stm_relaxed"``: state transition matrices that failed and were integrated again
  at a looser tolerance (rule R105);
- ``steps``: the route's steps, by outcome (``"converged"``, or why not);
- ``rejected``: answers that converged but failed an acceptance check, by check;
- ``rules``: how often each rule fired;
- ``oracles``: lemma conclusions found false on a path solution (when
  ``Homotopy.check_lemmas`` is on).

A *snapshot* is the state of the route at a failed step, written when
``Homotopy.snapshot_dir`` is set: enough to rebuild the step's shooting problem
and seed and try a rule on it in seconds (:func:`replay`).
"""

import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.arcs.single import SingleShooting
    from auto_optimal_control.homotopy import Homotopy

#: A value JSON can hold (read-only containers, so a ``dict[str, int]`` is one).
Json: TypeAlias = "str | int | float | bool | Sequence[Json] | Mapping[str, Json] | None"
#: A route of the parallel portfolio as it ended: ``(route, seconds, outcome)``.
Route: TypeAlias = tuple[int, float, str]
#: The counter tables of :class:`Diagnostics`.
Counter: TypeAlias = Literal["evaluations", "steps", "rejected", "rules", "oracles"]
COUNTERS: tuple[Counter, ...] = ("evaluations", "steps", "rejected", "rules", "oracles")


class DiagnosticsRecord(TypedDict):
    """:meth:`DiagnosticsSummary.record`: the counters, snapshot paths and routes as plain
    data, for a census row's JSON."""

    evaluations: dict[str, int]
    steps: dict[str, int]
    rejected: dict[str, int]
    rules: dict[str, int]
    oracles: dict[str, int]
    snapshots: list[str]
    routes: list[list[int | float | str]]


@dataclass(frozen=True)
class DiagnosticsSummary:
    """What a solve ran into (:meth:`Diagnostics.summary`): its counter tables, the
    snapshots written and the parallel routes as they ended."""

    evaluations: dict[str, int] = field(default_factory=dict)
    steps: dict[str, int] = field(default_factory=dict)
    rejected: dict[str, int] = field(default_factory=dict)
    rules: dict[str, int] = field(default_factory=dict)
    oracles: dict[str, int] = field(default_factory=dict)
    snapshots: list[str] = field(default_factory=list)
    routes: list[Route] = field(default_factory=list)

    def table(self, name: Counter) -> dict[str, int]:
        """The counter table ``name``.

        Parameters
        ----------
        name : Counter
            The table's name.

        Returns
        -------
        dict[str, int]
            The counts by key.
        """
        tables = {"evaluations": self.evaluations, "steps": self.steps, "rejected": self.rejected,
                  "rules": self.rules, "oracles": self.oracles}
        return tables[name]

    def record(self) -> DiagnosticsRecord:
        """This summary as plain data (serialized in a census row).

        Returns
        -------
        DiagnosticsRecord
            The data.
        """
        return DiagnosticsRecord(
            evaluations=dict(self.evaluations), steps=dict(self.steps), rejected=dict(self.rejected),
            rules=dict(self.rules), oracles=dict(self.oracles), snapshots=list(self.snapshots),
            routes=[list(r) for r in self.routes])


class SnapshotSide(TypedDict):
    """One side of a failed step: its structure, seed, regularization and offsets."""

    arcs: list[tuple[str, int]]
    values: Sequence[Sequence[float | NDArray[np.float64]]]
    base: NDArray[np.float64]
    le: float
    off: NDArray[np.float64]


class SnapshotPayload(TypedDict):
    """What the route writes at a failed step (:meth:`Diagnostics.snapshot`)."""

    params: NDArray[np.float64]
    path_tol: float
    frac: float
    f: float
    ds: float
    before: SnapshotSide
    attempt: SnapshotSide


class Snapshot(SnapshotPayload):
    """A snapshot as read back (:func:`load_snapshot`): the payload, the failure's
    class and the solve's tag."""

    failure: str
    tag: str | None


class Diagnostics:
    """Counters of one solve (see the module docstring)."""

    def __init__(self) -> None:
        self.evaluations: dict[str, int] = {}
        self.steps: dict[str, int] = {}
        self.rejected: dict[str, int] = {}
        self.rules: dict[str, int] = {}
        self.oracles: dict[str, int] = {}
        self.snapshots: list[str] = []
        #: The parallel portfolio's routes (R15) as each ended, or was stopped when
        #: another found the answer.
        self.routes: list[Route] = []
        self._per_class: dict[str, int] = {}

    def table(self, name: Counter) -> dict[str, int]:
        """The counter table ``name``.

        Parameters
        ----------
        name : Counter
            The table's name.

        Returns
        -------
        dict[str, int]
            The counts by key.
        """
        tables = {"evaluations": self.evaluations, "steps": self.steps, "rejected": self.rejected,
                  "rules": self.rules, "oracles": self.oracles}
        return tables[name]

    @staticmethod
    def _add(table: dict[str, int], key: str, n: int = 1) -> None:
        table[key] = table.get(key, 0) + n

    def step(self, outcome: str) -> None:
        """Count a step of the route.

        Parameters
        ----------
        outcome : str
            How it ended.
        """
        self._add(self.steps, outcome)

    def reject(self, reason: str) -> None:
        """Count an exact solution turned down.

        Parameters
        ----------
        reason : str
            The check it failed.
        """
        self._add(self.rejected, reason)

    def fired(self, rule: str) -> None:
        """Count a rule that acted.

        Parameters
        ----------
        rule : str
            Its name.
        """
        self._add(self.rules, rule)

    def oracle(self, lemma: str) -> None:
        """Count a lemma's conclusion that failed on an accepted step.

        Parameters
        ----------
        lemma : str
            Its letter.
        """
        self._add(self.oracles, lemma)

    def merge(self, other: DiagnosticsSummary) -> None:
        """Add the counters of another solve's summary (a route run in its own process).

        Parameters
        ----------
        other : DiagnosticsSummary
            The other summary.
        """
        for name in COUNTERS:
            table = self.table(name)
            for key, n in other.table(name).items():
                self._add(table, key, n)

    def snapshot(
        self, directory: str | None, tag: str | None, failure: str, payload: SnapshotPayload,
        per_class: int = 2,
    ) -> str | None:
        """Write ``payload`` for a failure of class ``failure`` (at most ``per_class``
        per class and solve); returns the path or None.

        Parameters
        ----------
        directory : str | None
            Where snapshots are written, ``None`` for none.
        tag : str | None
            Start of the file's name.
        failure : str
            The failure's class.
        payload : SnapshotPayload
            The data.
        per_class : int, default 2
            The most snapshots per class and solve.

        Returns
        -------
        str | None
            The file's path, or ``None``.
        """
        if directory is None or self._per_class.get(failure, 0) >= per_class:
            return None
        self._add(self._per_class, failure)
        Path(directory).mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "@._" else "_" for ch in f"{tag or 'solve'}-{failure}")
        path = Path(directory) / f"{safe}-{self._per_class[failure]}.pkl"
        with path.open("wb") as fo:
            pickle.dump(Snapshot(failure=failure, tag=tag, **payload), fo)
        self.snapshots.append(str(path))
        return str(path)

    def summary(self) -> DiagnosticsSummary:
        """A copy of what the solve has run into so far.

        Returns
        -------
        DiagnosticsSummary
            The copy.
        """
        return DiagnosticsSummary(
            evaluations=dict(self.evaluations), steps=dict(self.steps), rejected=dict(self.rejected),
            rules=dict(self.rules), oracles=dict(self.oracles), snapshots=list(self.snapshots),
            routes=list(self.routes))


def as_json(summary: DiagnosticsSummary) -> dict[str, Json]:
    """``summary`` as a JSON object (for a census row).

    Parameters
    ----------
    summary : DiagnosticsSummary
        The summary.

    Returns
    -------
    dict[str, Json]
        The object.
    """
    r = summary.record()
    return {"evaluations": r["evaluations"], "steps": r["steps"], "rejected": r["rejected"],
            "rules": r["rules"], "oracles": r["oracles"], "snapshots": r["snapshots"], "routes": r["routes"]}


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
    h: "Homotopy", snap: Snapshot, at: Literal["attempt", "before"] = "attempt",
) -> "tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], float, NDArray[np.float64]]":
    """The shooting problem and seed of a snapshot: ``(shoot, guess, le, off)``.

    ``at="attempt"`` rebuilds the failed step (its structure and seed at the step's
    target), ``at="before"`` the consistent solution the step started from.
    ``h`` is a :class:`~auto_optimal_control.homotopy.Homotopy` for the same problem.

    Parameters
    ----------
    h : Homotopy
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
    h.params = np.asarray(snap["params"], dtype=float)
    side = snap[at]
    arcs, values, base = side["arcs"], side["values"], side["base"]
    le, off = side["le"], np.asarray(side["off"], dtype=float)
    entries, values = h._mas_entries(arcs, values)
    sh = h._smoothed(entries, h._eps_at(le), off)
    guess = sh.pack_arcs(base, values) if arcs else np.asarray(base, dtype=float)
    return sh, guess, le, off


def replay(
    h: "Homotopy", snap: Snapshot, at: Literal["attempt", "before"] = "attempt",
) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution, dict[str, int]]":
    """Solve a snapshot's step again with ``h``'s current rules: ``(shoot, sol, failures)``,
    with ``failures`` the evaluations that failed, by class.

    Parameters
    ----------
    h : Homotopy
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

    h.params = np.asarray(snap["params"], dtype=float)
    side = snap[at]
    sink, SolveScope.sink = SolveScope.sink, {}
    try:
        sh, r = h._solve_structure(side["arcs"], side["values"], side["base"], side["le"],
                                   np.asarray(side["off"], dtype=float), snap["path_tol"])
        return sh, r, dict(SolveScope.sink)
    finally:
        SolveScope.sink = sink
