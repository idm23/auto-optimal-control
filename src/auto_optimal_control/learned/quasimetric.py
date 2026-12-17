"""A quasimetric of time between states, and the waypoints it ranks."""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Unpack

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from auto_optimal_control.learned.data import NetworkOptions, Scale, Standardize, mlp

if TYPE_CHECKING:
    from torch import Tensor


logger = logging.getLogger(__name__)




# =============================================================================
# A quasimetric of time between states
# =============================================================================

class Quasimetric(nn.Module):
    """``d(x, y)``: a learned estimate of the least time from state ``x`` to state ``y``.

    The least time is a *quasimetric*: ``d(x, x) = 0`` and the triangle
    inequality ``d(x, z) <= d(x, y) + d(y, z)`` hold, with equality exactly
    when ``y`` lies on a fastest path from ``x`` to ``z`` (Bellman), but it is
    not symmetric. Here ``d(x, y) = |f(y) - f(x)| + max_i relu(g_i(y) - g_i(x))``,
    a symmetric norm plus an asymmetric part (the form of metric residual
    networks), which satisfies both for every value of the weights, so they
    need not be learned. States enter as features ``s`` (the rest of the
    state) and ``p`` (coordinates along which the problem is invariant under
    translation, e.g. a joint about gravity's axis); ``p`` enters ``f`` and
    ``g`` linearly, so only ``p(y) - p(x)`` matters.
    """

    def __init__(self, n_s: int, n_p: int, *, dim: int = 32, width: int = 128, depth: int = 3) -> None:
        super().__init__()
        self.f = mlp(n_s, dim, width, depth)
        self.g = mlp(n_s, dim, width, depth)
        self.fp = nn.Linear(n_p, dim, bias=False) if n_p else None
        self.gp = nn.Linear(n_p, dim, bias=False) if n_p else None

    def embed(self, s: "Tensor", p: "Tensor") -> "tuple[Tensor, Tensor]":
        """``(f, g)`` of states; differences of them are what ``d`` and the flow read.

        Parameters
        ----------
        s : Tensor
            Standardized features apart from the invariant coordinates.
        p : Tensor
            Scaled invariant coordinates.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``f`` and ``g``, a row per state.
        """
        f, g = self.f(s), self.g(s)
        if self.fp is not None and self.gp is not None:
            f, g = f + self.fp(p), g + self.gp(p)
        return f, g

    def forward(self, s0: "Tensor", p0: "Tensor", s1: "Tensor", p1: "Tensor") -> "Tensor":
        """The learned least time between pairs of states.

        Parameters
        ----------
        s0 : Tensor
            The first states' features.
        p0 : Tensor
            Their invariant coordinates.
        s1 : Tensor
            The second states' features.
        p1 : Tensor
            Their invariant coordinates.

        Returns
        -------
        Tensor
            One time per pair.
        """
        f0, g0 = self.embed(s0, p0)
        f1, g1 = self.embed(s1, p1)
        sym = torch.sqrt(((f1 - f0) ** 2).sum(dim=1) + 1e-12)
        asym = torch.relu(g1 - g0).max(dim=1).values
        return sym + asym


def split_state(
    xs: NDArray[np.float64], invariant: Sequence[int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(s, p)``: a state's features apart from, and along, the invariant coordinates.

    Parameters
    ----------
    xs : NDArray[np.float64]
        States, a row each.
    invariant : Sequence[int]
        Indices of the invariant coordinates.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The two blocks of columns.
    """
    xs = np.atleast_2d(np.asarray(xs, dtype=float))
    keep = np.ones(xs.shape[1], dtype=bool)
    keep[list(invariant)] = False
    return xs[:, keep], xs[:, list(invariant)]


def train_quasimetric(
    x0: NDArray[np.float64],
    x1: NDArray[np.float64],
    duration: NDArray[np.float64],
    *,
    invariant: Sequence[int] = (),
    epochs: int = 300,
    batch: int = 512,
    lr: float = 1e-3,
    over: float = 10.0,
    seed: int = 0,
    verbose: bool = False,
    **kwargs: Unpack[NetworkOptions],
) -> tuple["Quasimetric", Standardize, Scale]:
    """A :class:`Quasimetric` fitted to times ``T`` between states ``X0`` and ``X1``.

    Each pair comes from a generated extremal, a feasible motion, so its time
    bounds the least time from above: ``d > T`` costs ``over`` times as much
    as ``d < T``. Pairs taken along one extremal are tight when it is a
    fastest path. Returns ``(model, ss, sp)`` with the standardizations.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        Initial states, a row each.
    x1 : NDArray[np.float64]
        Final states, a row each.
    duration : NDArray[np.float64]
        The time of each motion.
    invariant : Sequence[int], default ()
        Indices of the invariant coordinates.
    epochs : int, default 300
        Passes over the data.
    batch : int, default 512
        Rows per step.
    lr : float, default 0.001
        Learning rate.
    over : float, default 10.0
        Extra weight of a distance above the duration.
    seed : int, default 0
        Seed of the weights and of the shuffling.
    verbose : bool, default False
        Log the loss as it trains.
    **kwargs : Unpack[NetworkOptions]
        The networks' shape (:class:`NetworkOptions`).

    Returns
    -------
    tuple[Quasimetric, Standardize, Scale]
        ``(model, ss, sp)``: the model, the features' standardization and the invariant coordinates' scale.
    """
    torch.manual_seed(seed)
    s0, p0 = split_state(x0, invariant)
    s1, p1 = split_state(x1, invariant)
    ss = Standardize(np.vstack([s0, s1]))
    sp_scale = np.maximum(np.vstack([p0, p1]).std(axis=0), 1e-12) if len(invariant) else np.ones(0)
    def sp(p: ArrayLike) -> NDArray[np.float64]:
        pa = np.asarray(p, dtype=float)
        return pa / sp_scale if len(invariant) else np.zeros((len(pa), 0))
    def tens(a: ArrayLike) -> "Tensor":
        return torch.as_tensor(a, dtype=torch.float32)
    s0t, s1t, p0t, p1t = tens(ss(s0)), tens(ss(s1)), tens(sp(p0)), tens(sp(p1))
    tt = tens(duration)
    model = Quasimetric(s0.shape[1], p0.shape[1], **kwargs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for epoch in range(epochs):
        perm = torch.randperm(len(tt))
        total = 0.0
        for i in range(0, len(tt), batch):
            idx = perm[i:i + batch]
            err = model(s0t[idx], p0t[idx], s1t[idx], p1t[idx]) - tt[idx]
            loss = (err ** 2 + over * torch.relu(err) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            logger.info(f"quasimetric epoch {epoch}: loss {total / len(tt):.5f}")
    model.eval()
    return model, ss, sp


@torch.no_grad()
def distance(
    model: "Quasimetric", ss: Standardize, sp: Scale, x0: NDArray[np.float64], x1: NDArray[np.float64],
    invariant: Sequence[int] = (),
) -> NDArray[np.float32]:
    """``d(x0, x1)`` for rows of states (broadcast if one side is a single state).

    Parameters
    ----------
    model : Quasimetric
        The trained model.
    ss : Standardize
        Standardization of the features.
    sp : Scale
        Scale of the invariant coordinates.
    x0 : NDArray[np.float64]
        Initial states, a row each.
    x1 : NDArray[np.float64]
        Final states, a row each.
    invariant : Sequence[int], default ()
        Indices of the invariant coordinates.

    Returns
    -------
    NDArray[np.float32]
        One estimate per pair.
    """
    s0, p0 = split_state(x0, invariant)
    s1, p1 = split_state(x1, invariant)
    n = max(len(s0), len(s1))
    def rep(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.repeat(a, n, axis=0) if len(a) == 1 else a
    def tens(a: ArrayLike) -> "Tensor":
        return torch.as_tensor(a, dtype=torch.float32)
    return model(tens(ss(rep(s0))), tens(sp(rep(p0))), tens(ss(rep(s1))), tens(sp(rep(p1)))).numpy()


@torch.no_grad()
def embedding_features(
    model: "Quasimetric", ss: Standardize, sp: Scale, x0: NDArray[np.float64], x1: NDArray[np.float64],
    invariant: Sequence[int] = (),
) -> NDArray[np.float64]:
    """Conditions for a flow: the start's own features, and the embedding's
    differences from start to goal (which add up along a chain of motions).

    Parameters
    ----------
    model : Quasimetric
        The trained model.
    ss : Standardize
        Standardization of the features.
    sp : Scale
        Scale of the invariant coordinates.
    x0 : NDArray[np.float64]
        Initial states, a row each.
    x1 : NDArray[np.float64]
        Final states, a row each.
    invariant : Sequence[int], default ()
        Indices of the invariant coordinates.

    Returns
    -------
    NDArray[np.float64]
        One row of conditions per pair.
    """
    s0, p0 = split_state(x0, invariant)
    s1, p1 = split_state(x1, invariant)
    def tens(a: ArrayLike) -> "Tensor":
        return torch.as_tensor(a, dtype=torch.float32)
    f0, g0 = model.embed(tens(ss(s0)), tens(sp(p0)))
    f1, g1 = model.embed(tens(ss(s1)), tens(sp(p1)))
    return np.hstack([ss(s0), (f1 - f0).numpy(), (g1 - g0).numpy()])


def waypoint_order(
    model: "Quasimetric",
    ss: Standardize,
    sp: Scale,
    starts: NDArray[np.float64],
    ends: NDArray[np.float64],
    times: NDArray[np.float64],
    x0: NDArray[np.float64],
    xf: NDArray[np.float64],
    invariant: Sequence[int] = (),
    near: ArrayLike | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.float64], float]:
    """Stored motions ranked as first legs of the fastest path from ``x0`` to ``xf``.

    A motion from near ``x0`` to ``b`` taking ``t`` is a good first leg when
    ``t + d(b, xf)`` is close to ``d(x0, xf)``: then ``b`` lies (nearly) on a
    fastest path, and by Bellman the costates that start that path are the
    leg's own. ``near`` limits the ranking to these indices (for instance, the
    stored motions whose starts are closest to ``x0``). Returns
    ``(indices best first, the triangle gaps, d(x0, xf))``.

    Parameters
    ----------
    model : Quasimetric
        The trained model.
    ss : Standardize
        Standardization of the features.
    sp : Scale
        Scale of the invariant coordinates.
    starts : NDArray[np.float64]
        Where the stored motions start, a row each.
    ends : NDArray[np.float64]
        Where they end.
    times : NDArray[np.float64]
        How long they take.
    x0 : NDArray[np.float64]
        The start.
    xf : NDArray[np.float64]
        The goal.
    invariant : Sequence[int], default ()
        Indices of the invariant coordinates.
    near : ArrayLike | None, default None
        Indices the ranking is limited to.

    Returns
    -------
    tuple[NDArray[np.intp], NDArray[np.float64], float]
        The indices, best first, their triangle gaps, and the distance from ``x0`` to ``xf``.
    """
    idx = np.arange(len(times)) if near is None else np.asarray(near)
    direct = float(distance(model, ss, sp, x0[None], xf[None], invariant)[0])
    rest = distance(model, ss, sp, ends[idx], xf[None], invariant)
    gap = times[idx] + rest - direct
    order = np.argsort(gap)
    return idx[order], gap[order], direct
