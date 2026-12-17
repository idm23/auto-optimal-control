"""A structure as its arcs and the values the shooting finds for them."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcValues
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.results import Structure

if TYPE_CHECKING:

    pass


def arcs_of(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> Structure:
    """The structure and its values, as MultiArcShooting entries (``[]`` for none).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    Structure
        The structure and its values.
    """
    if not isinstance(shoot, MultiArcShooting):
        return [], []
    # An arc ridden from the start has t_in = -inf, one ridden to the end t_out = inf.
    values: list[ArcValues] = []
    for i, val in enumerate(shoot.unpack_arcs(v)):
        if not isinstance(val, tuple):
            val = (val,)               # a switch's lone time: (t_s,), packed back the same
        elif shoot.arcs[i][0] == "boundary":
            val = (-np.inf if i in shoot.structure.started else val[0],
                   np.inf if np.isnan(val[1]) else val[1], val[2])
        values.append(val)
    return [(kind, c) for kind, c, _ in shoot.arcs], values
