"""Extremals as an embedding: costates for any start and any goal.

Generation (:mod:`~auto_optimal_control.generation`) cannot choose where a
motion ends: it picks a start and costates, and the end is whatever the
extremal reaches. Robotics asks the inverse question, from here to there. This
module answers it with many generated extremals. Each stores its start, its
end, its costates, its arcs and their junction values, so the endpoints are a
map of the space of motions, and the costates are coordinates on it. A query
``(x0, xf)`` looks up stored extremals whose endpoints are close and polishes
one into the exact extremal between the queried states. Polishing is a
boundary-value solve, but one that starts from the right arcs, close by.

:class:`ExtremalSet` holds the extremals, :class:`EndpointIndex` finds near
ones, and :class:`Polisher` solves from them. Learned proposals
(:mod:`~auto_optimal_control.learn`) replace the index with a model of the
costates given the endpoints; the polish and its checks stay the same.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.backward.records import Extremal

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class ExtremalSet:
    """Generated extremals, as arrays, with their arcs.

    ``x0``, ``lam0``, ``xf``, ``lamf`` are ``(N, n)``; ``tf`` and ``cost`` ``(N,)``.
    ``arcs[i]`` and ``values[i]`` are extremal ``i``'s
    :class:`~auto_optimal_control.generation.Extremal` entries.
    """

    t0: float
    x0: NDArray[np.float64]
    lam0: NDArray[np.float64]
    tf: NDArray[np.float64]
    xf: NDArray[np.float64]
    lamf: NDArray[np.float64]
    cost: NDArray[np.float64]
    arcs: list[tuple[tuple[str, int], ...]] = field(default_factory=list)
    values: list[tuple[tuple[float, ...], ...]] = field(default_factory=list)

    @classmethod
    def from_extremals(cls, extremals: Sequence[Extremal]) -> "ExtremalSet":
        """Gather extremals that start at the same time into one set.

        Parameters
        ----------
        extremals : Sequence[Extremal]
            The extremals.

        Returns
        -------
        ExtremalSet
            The set.

        Raises
        ------
        ValueError
            If there are none.
        """
        ex = list(extremals)
        if not ex:
            raise ValueError("no extremals")
        return cls(t0=float(ex[0].t0), x0=np.array([e.x0 for e in ex]),
                   lam0=np.array([e.lam0 for e in ex]), tf=np.array([e.tf for e in ex]),
                   xf=np.array([e.xf for e in ex]), lamf=np.array([e.lamf for e in ex]),
                   cost=np.array([e.cost for e in ex]), arcs=[tuple(e.arcs) for e in ex],
                   values=[tuple((float(a), float(b), float(p)) for a, b, p in e.values)
                           for e in ex])

    def __len__(self) -> int:
        return len(self.tf)

    def __add__(self, other: "ExtremalSet") -> "ExtremalSet":
        if self.t0 != other.t0:
            raise ValueError("the sets start at different times")
        def cat(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.concatenate([a, b])
        return ExtremalSet(self.t0, cat(self.x0, other.x0), cat(self.lam0, other.lam0),
                           cat(self.tf, other.tf), cat(self.xf, other.xf),
                           cat(self.lamf, other.lamf), cat(self.cost, other.cost),
                           self.arcs + other.arcs, self.values + other.values)

    def extremal(self, i: int | np.int64) -> Extremal:
        """Extremal ``i`` as an :class:`~auto_optimal_control.generation.Extremal`.

        Parameters
        ----------
        i : int | np.int64
            Index in the set.

        Returns
        -------
        Extremal
            The extremal.
        """
        return Extremal(x0=self.x0[i], lam0=self.lam0[i], t0=self.t0, tf=float(self.tf[i]),
                        xf=self.xf[i], lamf=self.lamf[i], arcs=self.arcs[i],
                        values=self.values[i], cost=float(self.cost[i]), junction_residual=0.0)

    def structures(self) -> list[tuple[tuple[tuple[str, int], ...], int]]:
        """How many extremals have each structure, most common first.

        Returns
        -------
        list[tuple[tuple[tuple[str, int], ...], int]]
            Each structure with its count.
        """
        counts: dict[tuple[tuple[str, int], ...], int] = {}
        for a in self.arcs:
            counts[a] = counts.get(a, 0) + 1
        return sorted(counts.items(), key=lambda kv: -kv[1])

    def save(self, path: "Path") -> None:
        """Write the set to a file :meth:`load` reads.

        Parameters
        ----------
        path : Path
            Where the file is written.
        """
        np.savez_compressed(path, t0=self.t0, x0=self.x0, lam0=self.lam0, tf=self.tf,
                            xf=self.xf, lamf=self.lamf, cost=self.cost,
                            arcs=json.dumps([list(map(list, a)) for a in self.arcs]),
                            values=json.dumps([list(map(list, v)) for v in self.values]))

    @classmethod
    def load(cls, path: "Path") -> "ExtremalSet":
        """Read a set that :meth:`save` wrote.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        ExtremalSet
            The set.
        """
        d = np.load(path)
        arcs = [tuple((str(e), int(c)) for e, c in a) for a in json.loads(str(d["arcs"]))]
        values = [tuple(tuple(v) for v in vals) for vals in json.loads(str(d["values"]))]
        return cls(float(d["t0"]), d["x0"], d["lam0"], d["tf"], d["xf"], d["lamf"], d["cost"],
                   arcs, values)


class EndpointIndex:
    """Nearest stored extremals to a query ``(x0, xf)``, by scaled endpoint distance.

    ``invariant`` lists state indices along which the problem is symmetric
    under translation (for an arm whose first joint turns about gravity's
    axis, ``q1``): there only the difference ``xf - x0`` counts.
    """

    def __init__(self, extremals: ExtremalSet, invariant: Sequence[int] = ()) -> None:
        self.set = extremals
        self.invariant = np.asarray(invariant, dtype=int)
        f = self.features(extremals.x0, extremals.xf)
        self.scale = np.maximum(f.std(axis=0), 1e-12)
        self.F = f / self.scale

    def features(self, x0: NDArray[np.float64], xf: NDArray[np.float64]) -> NDArray[np.float64]:
        """The features of pairs of ends, unscaled, by which neighbours are found.

        Parameters
        ----------
        x0 : NDArray[np.float64]
            Initial states.
        xf : NDArray[np.float64]
            Final states.

        Returns
        -------
        NDArray[np.float64]
            One row of features per pair.
        """
        x0, xf = np.atleast_2d(x0).astype(float), np.atleast_2d(xf).astype(float)
        a, b = x0.copy(), xf.copy()
        if len(self.invariant):
            b[:, self.invariant] = xf[:, self.invariant] - x0[:, self.invariant]
            a[:, self.invariant] = 0.0
        keep = np.ones(a.shape[1], dtype=bool)
        keep[self.invariant] = False
        return np.hstack([a[:, keep], b])

    def nearest(
        self, x0: NDArray[np.float64], xf: NDArray[np.float64], k: int = 8,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Indices of the ``k`` nearest extremals, nearest first, and their distances.

        Parameters
        ----------
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.
        k : int, default 8
            How many to return.

        Returns
        -------
        tuple[NDArray[np.int64], NDArray[np.float64]]
            The indices and the distances.
        """
        q = self.features(x0, xf)[0] / self.scale
        d = np.sqrt(((self.F - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[:k]
        return idx, d[idx]

    def structures(
        self, x0: NDArray[np.float64], xf: NDArray[np.float64], k: int = 15,
    ) -> list[tuple[tuple[tuple[str, int], ...], float]]:
        """The arc structures likely at ``(x0, xf)``, most likely first: ``[(arcs, p)]``.

        A vote of the ``k`` nearest stored extremals, each weighted by the
        inverse of its distance. The structure is locally constant in the ends
        (Bonnans & Hermant 2008), so near neighbours mostly share it; on the
        six-joint arm the first structure is right about five times in six.

        Parameters
        ----------
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.
        k : int, default 15
            How many neighbours vote.

        Returns
        -------
        list[tuple[tuple[tuple[str, int], ...], float]]
            Each structure with its share of the vote.
        """
        ids, d = self.nearest(x0, xf, k=k)
        votes: dict[tuple[tuple[str, int], ...], float] = {}
        for i, di in zip(ids, d, strict=True):
            arcs = tuple(self.set.arcs[i])
            votes[arcs] = votes.get(arcs, 0.0) + 1.0 / (di + 1e-12)
        total = sum(votes.values())
        return sorted(((a, w / total) for a, w in votes.items()), key=lambda item: -item[1])

    def nearest_with(
        self,
        x0: NDArray[np.float64],
        xf: NDArray[np.float64],
        arcs: Sequence[tuple[str, int]],
        k: int = 1,
        among: int = 200,
    ) -> list[np.int64]:
        """The ``k`` nearest stored extremals whose structure is ``arcs`` (indices).

        Parameters
        ----------
        x0 : NDArray[np.float64]
            Initial state.
        xf : NDArray[np.float64]
            Final state.
        arcs : Sequence[tuple[str, int]]
            The structure wanted.
        k : int, default 1
            How many to return.
        among : int, default 200
            How many neighbours are searched for it.

        Returns
        -------
        list[np.int64]
            The indices, nearest first.
        """
        ids, _ = self.nearest(x0, xf, k=min(among, len(self.set)))
        return [i for i in ids if tuple(self.set.arcs[i]) == tuple(arcs)][:k]

    def shifted(self, i: np.int64, x0: NDArray[np.float64]) -> Extremal:
        """Extremal ``i`` as a guess from ``x0``: its start moved along the invariant directions.

        Parameters
        ----------
        i : np.int64
            Index of the stored extremal.
        x0 : NDArray[np.float64]
            Initial state.

        Returns
        -------
        Extremal
            The extremal from ``x0``.
        """
        e = self.set.extremal(i)
        if len(self.invariant):
            x = e.x0.copy()
            x[self.invariant] = x0[self.invariant]
            e.x0 = x
        return e
