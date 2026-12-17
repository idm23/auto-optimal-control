"""The solver's log lines."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values

if TYPE_CHECKING:
    pass
    from auto_optimal_control.route.solver import Limits

logger = logging.getLogger(__name__)




# =============================================================================
# The solver
# =============================================================================


def junction_text(limits: "Limits", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
    """The junction times for the log, with the events' order where arcs overlap.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    str
        The text.
    """
    if isinstance(shoot, MultiArcShooting) and shoot.structure.nested:
        return " ".join(f"{ev}:{limits.CONSTRAINT_NAMES[shoot.arcs[i][1]]}"
                        for ev, i in shoot.events) + " | " + junction_text_plain(limits, shoot, v)
    return junction_text_plain(limits, shoot, v)


def junction_text_plain(limits: "Limits", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
    """Each arc's limit and junction times, for the log.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    str
        The text.
    """
    arcs, values = arc_values.arcs_of(shoot, v)
    return " ".join(f"{limits.CONSTRAINT_NAMES[c]}@" + (
        f"{val[0]:.5f}" if kind == "touch" else f"[{val[0]:.5f},{val[1]:.5f}]")
        for (kind, c), val in zip(arcs, values, strict=True)) or "-"


def names(limits: "Limits", arcs: Sequence[tuple[str, int]]) -> str:
    """The arcs' kinds and limits, for the log.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.

    Returns
    -------
    str
        The text.
    """
    return ", ".join(f"{kind} {limits.CONSTRAINT_NAMES[c]}" for kind, c in arcs) or "free"
