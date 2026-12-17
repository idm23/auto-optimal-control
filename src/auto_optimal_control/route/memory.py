"""What one solve remembers from step to step."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Linearization, MemoKey
    from auto_optimal_control.route.results import Rejected
    from auto_optimal_control.route.solver import Ties


@dataclass
class SolveMemory:
    """The rules' memory within one solve; a new solve starts with a new one, so nothing
    learned about one problem reaches the next."""

    #: Each limit's scale on the active-set route.
    route_scale: NDArray[np.float64] | None = None
    #: Rule R39: the hand-overs, pairs of junctions tied to one instant.
    ties: "Ties" = field(default_factory=set)
    #: Rule R101: the pairs of junctions seen crossed, and the meetings decided.
    crossed: set[tuple[tuple[str, int], tuple[str, int]]] = field(default_factory=set)
    meetings_decided: set[tuple[tuple[str, int], tuple[str, int], float]] = field(default_factory=set)
    #: Rule R61: the last path solve's Jacobian, by its structure and number of unknowns.
    carried: dict[tuple[str, int], NDArray[np.float64]] = field(default_factory=dict)
    #: Rule R37: the contraction above which the current step's chord gives up, while a
    #: steered step is being solved.
    reject_theta: float | None = None
    #: The limit of the arc rule R5 split last.
    split_limit: int | None = None
    #: Rule R54: the last split located: its limit, its time and the rise there.
    split_memo: tuple[int, float, float] | None = None
    #: The last evaluation with its Jacobian, and what it depends on.
    linearization: "tuple[MemoKey, Linearization] | None" = None
    #: The last exact solution turned down, and why.
    last_rejected: "Rejected | None" = None


@dataclass
class SeedCache:
    """The last seed traced component by component (:func:`~auto_optimal_control.route.seeding.separate_seed`),
    kept from solve to solve: it depends only on the parameters in ``key``, those that
    matter off the path constraints."""

    key: tuple[float, ...] | None = None
    seed: NDArray[np.float64] | None = None
