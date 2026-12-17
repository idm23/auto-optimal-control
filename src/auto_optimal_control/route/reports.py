"""The solver's log lines."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy

logger = logging.getLogger(__name__)




# =============================================================================
# The solver
# =============================================================================


def say(self: "Homotopy", *args: str) -> None:
    """Log a line, when verbose.

    Parameters
    ----------
    *args : str
        Its parts.
    """
    if self.verbose:
        logger.info(' '.join(map(str, args)))


def detail(self: "Homotopy", *args: str) -> None:
    """Log a line of the active-set route's detail, when ``verbose`` is 2.

    Parameters
    ----------
    *args : str
        Its parts.
    """
    if self.verbose and self.verbose > 1:
        logger.info(' '.join(map(str, args)))


def junction_text(self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
    """The junction times for the log, with the events' order where arcs overlap.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    str
        The text.
    """
    if isinstance(shoot, MultiArcShooting) and shoot._nested:
        return " ".join(f"{ev}:{self.kr.CONSTRAINT_NAMES[shoot.arcs[i][1]]}"
                        for ev, i in shoot.events) + " | " + self._junction_text_plain(shoot, v)
    return self._junction_text_plain(shoot, v)


def junction_text_plain(self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> str:
    """Each arc's limit and junction times, for the log.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    str
        The text.
    """
    arcs, values = self._arcs_of(shoot, v)
    return " ".join(f"{self.kr.CONSTRAINT_NAMES[c]}@" + (
        f"{val[0]:.5f}" if kind == "touch" else f"[{val[0]:.5f},{val[1]:.5f}]")
        for (kind, c), val in zip(arcs, values, strict=True)) or "-"


def names(self: "Homotopy", arcs: Sequence[tuple[str, int]]) -> str:
    """The arcs' kinds and limits, for the log.

    Parameters
    ----------
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.

    Returns
    -------
    str
        The text.
    """
    return ", ".join(f"{kind} {self.kr.CONSTRAINT_NAMES[c]}" for kind, c in arcs) or "free"
