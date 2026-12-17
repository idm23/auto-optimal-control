"""Where a structure's unknowns are: each arc's values, the junction times and the nodes."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import UnpackedArc
from auto_optimal_control.arcs.structure import ArcStructure

#: How many unknowns each kind of arc has (a boundary arc's depend on its ends and order).
SIZES = {"touch": 2, "singular": 2, "singular_joined": 1, "switch": 1}


@dataclass(frozen=True, eq=False)
class ArcLayout:
    """The unknowns ``v`` of a structure: the base unknowns (as in single shooting), each
    arc's values, then the nodes' states and costates (multiple shooting)."""

    structure: ArcStructure
    n_base: int
    #: Per arc, its values' place in ``v``.
    slices: tuple[slice, ...]
    #: Where the arcs' values end and the nodes' begin.
    n_arcs_end: int
    n_nodes: int
    #: States and costates of one node.
    n_node: int

    @property
    def n_unknowns(self) -> int:
        """The length of ``v``."""
        return self.n_arcs_end + self.n_nodes * self.n_node

    def event_column(self, j: int) -> int:
        """The index in ``v`` of an event's time.

        Parameters
        ----------
        j : int
            The event's index in the structure's events.

        Returns
        -------
        int
            The index.
        """
        ev, i = self.structure.events[j]
        # An arc ridden from t0 has no entry time: its exit's comes first.
        return self.slices[i].start + (1 if ev == "out" and i not in self.structure.started else 0)

    def event_times(self, v: NDArray[np.float64]) -> list[float]:
        """The junction times in ``v``, in the order of the structure's events.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.

        Returns
        -------
        list[float]
            The times.
        """
        v = np.asarray(v, dtype=float)
        return [float(v[self.event_column(j)]) for j in range(len(self.structure.events))]

    def pack_arcs(self, base: ArrayLike, arc_values: Sequence[ArrayLike]) -> NDArray[np.float64]:
        """``v`` (without nodes) from the base unknowns and, per arc,
        ``(t_in, t_out, pi)`` for a boundary arc, ``(t_c, nu)`` for a touch,
        ``(t_in, t_out)`` for a singular arc, ``t_out`` for a joined one or
        ``t_s`` for a switch.

        Parameters
        ----------
        base : ArrayLike
            The unknowns without arcs.
        arc_values : Sequence[ArrayLike]
            The values of each arc, in the structure's order.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        st = self.structure
        parts = [np.asarray(base, dtype=float).reshape(-1)[:self.n_base]]
        for i, ((kind, _c, q), val) in enumerate(zip(st.arcs, arc_values, strict=True)):
            if kind == "boundary":
                t_in, t_out, pi = val if isinstance(val, Sequence) else np.asarray(val, dtype=float)
                pi = np.asarray(pi, dtype=float).reshape(-1)
                if pi.shape != (q,):
                    raise ValueError(f"pi must have {q} entries for an order-{q} constraint")
                # An arc open at the end has no exit time; t_out is ignored.
                if i in st.started:
                    parts.append(np.zeros(0) if i in st.open else np.array([t_out]))
                    continue
                parts.append(np.concatenate([[t_in] if i in st.open else [t_in, t_out], pi]))
            else:
                parts.append(np.asarray(val, dtype=float).reshape(SIZES[kind]))
        return np.concatenate(parts)

    def unpack_arcs(self, v: ArrayLike, t0: float) -> list[UnpackedArc]:
        """Per arc, ``(t_in, t_out, pi)``, ``(t_c, nu)``, ``(t_in, t_out)``, or
        ``t_out`` (joined singular) or ``t_s`` (switch).

        Parameters
        ----------
        v : ArrayLike
            The unknowns.
        t0 : float
            The initial time, where an arc ridden from the start begins.

        Returns
        -------
        list[UnpackedArc]
            The values of each arc, in the structure's order.
        """
        st = self.structure
        v = np.asarray(v, dtype=float).reshape(-1)
        out: list[UnpackedArc] = []
        for i, ((kind, _, q), sl) in enumerate(zip(st.arcs, self.slices, strict=True)):
            w = v[sl]
            if kind == "boundary" and i in st.started:
                out.append((t0, np.nan if i in st.open else w[0], np.zeros(q)))
            elif kind == "boundary" and i in st.open:
                out.append((w[0], np.nan, w[1:].copy()))
            elif kind == "boundary":
                out.append((w[0], w[1], w[2:].copy()))
            elif kind in ("switch", "singular_joined"):
                out.append(w[0])
            else:
                out.append((w[0], w[1]))
        return out

    def node(self, j: int) -> slice:
        """A node's place in ``v``.

        Parameters
        ----------
        j : int
            The node's index, in time order.

        Returns
        -------
        slice
            Its states' and costates' place.
        """
        start = self.n_arcs_end + self.n_node * j
        return slice(start, start + self.n_node)

    def nodes_of(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        """The nodes' values in ``v``.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.

        Returns
        -------
        NDArray[np.float64]
            The nodes' states and costates, a row each.
        """
        return np.asarray(v, dtype=float)[self.n_arcs_end:].reshape(self.n_nodes, -1)


def arc_layout(structure: ArcStructure, n_base: int, n_states: int, nodes: int = 1) -> ArcLayout:
    """Lay out a structure's unknowns.

    Parameters
    ----------
    structure : ArcStructure
        The structure.
    n_base : int
        Number of base unknowns.
    n_states : int
        Number of states.
    nodes : int, default 1
        Pieces each stretch between events is cut into, at fixed fractions of it, so a node
        moves with the events and cannot cross one.

    Returns
    -------
    ArcLayout
        The layout.
    """
    if nodes < 1:
        raise ValueError("nodes must be at least 1")
    if nodes > 1 and structure.in_sequence:
        raise ValueError("nodes > 1 needs a structure of enter, exit and touch entries")
    slices, end = [], n_base
    for i, (kind, _c, q) in enumerate(structure.arcs):
        if kind != "boundary":
            size = SIZES[kind]
        else:
            size = (0 if i in structure.started else 1 + q) + (0 if i in structure.open else 1)
        slices.append(slice(end, end + size))
        end += size
    return ArcLayout(structure, n_base, tuple(slices), end, (nodes - 1) * (len(structure.events) + 1), 2 * n_states)
