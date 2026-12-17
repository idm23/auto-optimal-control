"""Symbolic expressions of the parameters as functions of their values."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import sympy as sp
from hybrid_variational_compiler import Outlined
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    pass


class OfParams(Protocol):
    """A lambdified expression of the parameters' values."""

    def __call__(self, *values: float) -> ArrayLike:
        """The expression's value at the parameters' values."""
        ...


class Evaluate(Protocol):
    """Expressions' values at the parameters' values (:func:`lambdify_values`)."""

    def __call__(self, *values: float) -> NDArray[np.float64]:
        """The expressions' values, as one array."""
        ...


def lambdify_values(params: Sequence[sp.Symbol], exprs: Sequence[sp.Expr]) -> Evaluate:
    """Expressions of the parameters as one function of their values.

    It is ``sp.lambdify``'s, or, when the expressions use graph steps
    (:class:`Outlined`, as a mean start's do), their evaluation on that graph, the
    last parameters' values remembered.

    Parameters
    ----------
    params : Sequence[sp.Symbol]
        The parameters.
    exprs : Sequence[sp.Expr]
        The expressions.

    Returns
    -------
    Evaluate
        The function, giving the values as one array.

    Raises
    ------
    ValueError
        If the graph steps belong to more than one graph.
    """
    graphs = {node.graph for e in exprs for node in e.atoms(Outlined)}
    if not graphs:
        lambdified = sp.lambdify(params, list(exprs), modules="numpy")

        def numeric(*values: float) -> NDArray[np.float64]:
            return np.array(lambdified(*values), dtype=float).reshape(len(exprs))
        return numeric
    if len(graphs) > 1:
        raise ValueError("the initial state's graph steps belong to more than one graph")
    (graph,) = graphs
    ids = [graph.from_sympy(e) for e in exprs]
    names = [str(q) for q in params]
    memo: dict[tuple[float, ...], NDArray[np.float64]] = {}

    def on_graph(*values: float) -> NDArray[np.float64]:
        key = tuple(float(v) for v in values)
        if key not in memo:
            memo.clear()
            memo[key] = np.array(graph.evaluate(ids, dict(zip(names, key, strict=True))), dtype=float)
        return memo[key].copy()
    return on_graph
