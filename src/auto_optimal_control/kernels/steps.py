"""What the printed graph steps take, and which step an outlined expression is."""

import sympy as sp
from hybrid_variational_compiler.symbolic import Outlined

TZP = [("double", "t"), ("const double*", "z"), ("const double*", "p")]


def step_of(node: Outlined) -> int:
    """The graph step an outlined node stands for (its first argument).

    Parameters
    ----------
    node : Outlined
        The outlined node.

    Returns
    -------
    int
        The step.
    """
    step = node.args[0]
    if not isinstance(step, sp.Integer):
        raise TypeError(f"{node!r} names no step")
    return int(step)
