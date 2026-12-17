"""What a benchmark reports, and the kernels they share."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from auto_optimal_control.build import Kernels, build_kernels
from auto_optimal_control.homotopy import HomotopySuccess, reached
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.problem import OptimalControlProblem

if TYPE_CHECKING:
    from pathlib import Path

    from auto_optimal_control.arcs.records import NamedEntry
    from auto_optimal_control.homotopy import HomotopyResult

#: One entry of a result's details, as the report prints it: a number, a note, a list
#: (the structure's entries, switch times) or a tally of the extremals found.
Detail: TypeAlias = "float | str | Sequence[float] | list[NamedEntry] | Mapping[float, int]"


@dataclass
class Result:
    benchmark: str
    quantity: str
    value: float
    reference: float
    source: str
    tolerance: float          # relative tolerance the check uses
    seconds: float
    details: "dict[str, Detail]" = field(default_factory=dict)

    @property
    def rel_error(self) -> float:
        """The error relative to the reference."""
        return abs(self.value - self.reference) / abs(self.reference)

    @property
    def ok(self) -> bool:
        """Whether the error is within the tolerance."""
        return self.rel_error <= self.tolerance


def cached_kernels(problem: OptimalControlProblem, cache_dir: "Path | None") -> Kernels:
    """The kernels of a problem, built or loaded.

    Parameters
    ----------
    problem : OptimalControlProblem
        The problem.
    cache_dir : Path | None
        Where compiled kernels are kept.

    Returns
    -------
    Kernels
        The kernels.
    """
    return build_kernels(derive(problem), cache_dir=cache_dir)


def solve_details(r: "HomotopyResult") -> "dict[str, Detail]":
    """What a :class:`~auto_optimal_control.homotopy.HomotopyResult` found, for the report.

    Parameters
    ----------
    r : HomotopyResult
        The solve's result.

    Returns
    -------
    dict[str, Detail]
        The details by name.
    """
    solution = reached(r)
    assert solution is not None, r.message
    return {"residual": solution.residual_norm,
            "unknowns scale": float(max(1.0, np.abs(solution.v).max())),
            "random draws": r.tries, "continuation steps": len(r.steps),
            "structure": (list(r.arcs) if isinstance(r, HomotopySuccess) else []) or "free arcs"}


def objective(r: "HomotopyResult") -> float:
    """The exact cost of a success; NaN (a failed row) otherwise.

    Parameters
    ----------
    r : HomotopyResult
        The solve's result.

    Returns
    -------
    float
        The cost.
    """
    return r.objective if isinstance(r, HomotopySuccess) else float("nan")
