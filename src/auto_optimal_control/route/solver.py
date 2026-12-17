"""What the route's functions ask of the solver, as protocols.

A solver is a few parts and the point it is solving: the problem's versions and kernels
(``family``), its budgets and rule switches (``settings``), what the solve in progress
remembers (``memory``), its log and counters (``log``, ``diagnostics``), and the
parameters' values (``params``). :class:`~auto_optimal_control.route.solve.Solve` is
composed of them, and any object with the same parts is a solver too.

Each function names the least it needs, so its signature says what it can depend on:
many take no solver at all, only the limits' names (:class:`Limits`) or two tolerances.
"""

from typing import TYPE_CHECKING, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Tolerances
    from auto_optimal_control.route.diagnostics import Diagnostics
    from auto_optimal_control.route.family import ProblemFamily
    from auto_optimal_control.route.log import Log
    from auto_optimal_control.route.memory import SeedCache, SolveMemory
    from auto_optimal_control.route.pipeline import Pipelines
    from auto_optimal_control.route.results import HomotopyResult
    from auto_optimal_control.route.settings import Settings

#: Pairs of junctions, each ``("in" or "out", limit)``, tied to one instant (rule R39);
#: a pair is there in both orders.
Ties: TypeAlias = set[tuple[tuple[str, int], tuple[str, int]]]


class Limits(Protocol):
    """The path constraints as the rules read them: their names and orders. The compiled
    kernels of any version of the problem have them."""

    CONSTRAINT_NAMES: tuple[str, ...]
    CONSTRAINT_ORDERS: tuple[int, ...]


class Configured(Protocol):
    """A problem, its solver's settings, and the tolerances it integrates to."""

    @property
    def family(self) -> "ProblemFamily":
        """The problem's versions and their kernels."""
        ...

    @property
    def settings(self) -> "Settings":
        """Budgets and rule switches."""
        ...

    @property
    def options(self) -> "Tolerances":
        """Tolerances of the integration."""
        ...


class AtParameters(Protocol):
    """A problem at given values of its parameters."""

    @property
    def family(self) -> "ProblemFamily":
        """The problem's versions and their kernels."""
        ...

    @property
    def params(self) -> NDArray[np.float64]:
        """The parameters' values."""
        ...


class Solving(Configured, AtParameters, Protocol):
    """A solve in progress: a configured problem at its parameters, and the solve's memory."""

    @property
    def memory(self) -> "SolveMemory":
        """What the solve remembers from step to step."""
        ...


class Reporting(Protocol):
    """Where a rule says what it did."""

    @property
    def log(self) -> "Log":
        """The log."""
        ...

    @property
    def diagnostics(self) -> "Diagnostics":
        """The counters of what the solve ran into."""
        ...


class Solver(Solving, Reporting, Protocol):
    """Everything a route uses: a solve in progress that reports, the pipelines of the
    rules that act at each hook, and the last separate seed."""

    @property
    def end(self) -> float | None:
        """When the solve must stop (a ``time.perf_counter()`` value), None without a budget."""
        ...

    @property
    def start(self) -> "HomotopyResult | None":
        """Rule R102: the neighbour's answer the active-set route starts from."""
        ...

    @property
    def seeds(self) -> "SeedCache":
        """The last seed traced component by component."""
        ...

    @property
    def pipelines(self) -> "Pipelines":
        """The path step's rules at each hook."""
        ...

    def at(self, params: NDArray[np.float64]) -> "Solver":
        """The same solve at other values of the parameters."""
        ...

    def with_settings(self, settings: "Settings") -> "Solver":
        """The same solve with other settings."""
        ...
