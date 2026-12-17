"""One solve in progress."""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.route.memory import SeedCache, SolveMemory

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Tolerances
    from auto_optimal_control.route.family import ProblemFamily
    from auto_optimal_control.route.log import Log
    from auto_optimal_control.route.pipeline import Pipelines
    from auto_optimal_control.route.results import HomotopyResult
    from auto_optimal_control.route.settings import Settings


@dataclass(frozen=True, eq=False)
class Solve:
    """A solve in progress: the solver's parts at one point of its parameters.

    It is never edited. A route with settings of its own, or the reversed problem at other
    parameters, works on a variant (:meth:`with_settings`, :meth:`at`), which shares the
    memory, the counters and the log, so nothing has to be put back afterwards.
    """

    #: The problem's versions and their kernels.
    family: "ProblemFamily"
    #: Budgets and rule switches.
    settings: "Settings"
    #: Tolerances of the integration.
    options: "Tolerances"
    #: The parameters' values.
    params: NDArray[np.float64]
    #: The path step's rules at each hook.
    pipelines: "Pipelines"
    log: "Log"
    seeds: SeedCache = field(default_factory=SeedCache)
    #: When the solve must stop (a ``time.perf_counter()`` value), None without a budget.
    end: float | None = None
    #: Rule R102: the neighbour's answer the active-set route starts from.
    start: "HomotopyResult | None" = None
    memory: SolveMemory = field(default_factory=SolveMemory)
    diagnostics: Diagnostics = field(default_factory=Diagnostics)

    def at(self, params: NDArray[np.float64]) -> "Solve":
        """The same solve at other values of the parameters.

        Parameters
        ----------
        params : NDArray[np.float64]
            The parameters' values.

        Returns
        -------
        Solve
            The variant.
        """
        return replace(self, params=params)

    def with_settings(self, settings: "Settings") -> "Solve":
        """The same solve with other settings.

        Parameters
        ----------
        settings : Settings
            Budgets and rule switches.

        Returns
        -------
        Solve
            The variant.
        """
        return replace(self, settings=settings)
