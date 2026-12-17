"""A conditional normalizing flow over costates, given the ends of a motion."""

import logging
from typing import TYPE_CHECKING, TypedDict, Unpack

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from auto_optimal_control.learned.data import Standardize, mlp

if TYPE_CHECKING:
    from torch import Tensor


logger = logging.getLogger(__name__)




class FlowOptions(TypedDict, total=False):
    """The shape of a :class:`ConditionalFlow` beyond its dimensions and seed."""

    n_layers: int
    width: int
    depth: int


# =============================================================================
# A conditional normalizing flow
# =============================================================================

class _Coupling(nn.Module):
    mask: "Tensor"            # a buffer: moves with the module, not trained

    def __init__(self, dim: int, n_cond: int, mask: "Tensor", width: int, depth: int) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = mlp(dim + n_cond, 2 * dim, width, depth)
        last = self.net[-1]
        assert isinstance(last, nn.Linear), "the network ends in a linear layer"
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, y: "Tensor", c: "Tensor") -> "tuple[Tensor, Tensor]":
        """``y -> z`` and ``log |dz/dy|``."""
        keep = y * self.mask
        s, t = self.net(torch.cat([keep, c], dim=1)).chunk(2, dim=1)
        s = torch.tanh(s) * (1 - self.mask)
        t = t * (1 - self.mask)
        z = keep + (1 - self.mask) * (y * torch.exp(s) + t)
        return z, s.sum(dim=1)

    def inverse(self, z: "Tensor", c: "Tensor") -> "Tensor":
        keep = z * self.mask
        s, t = self.net(torch.cat([keep, c], dim=1)).chunk(2, dim=1)
        s = torch.tanh(s) * (1 - self.mask)
        t = t * (1 - self.mask)
        return keep + (1 - self.mask) * ((z - t) * torch.exp(-s))


class ConditionalFlow(nn.Module):
    """``p(y | c)``: affine couplings over a standard normal, conditioned on ``c``.

    Between couplings the coordinates are permuted (fixed random permutations),
    so every coordinate is transformed given every other."""

    def __init__(
        self, dim: int, n_cond: int, *, n_layers: int = 8, width: int = 128, depth: int = 2, seed: int = 0,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.dim = dim
        self.layers = nn.ModuleList()
        self.perms = []
        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1.0
            self.layers.append(_Coupling(dim, n_cond, mask, width, depth))
            self.perms.append(torch.randperm(dim, generator=g))
        self.cond_net = mlp(n_cond, n_cond, width, 1)

    def log_prob(self, y: "Tensor", c: "Tensor") -> "Tensor":
        """The log density of ``y`` given ``c``, per row.

        Parameters
        ----------
        y : Tensor
            Standardized targets.
        c : Tensor
            Standardized conditions.

        Returns
        -------
        Tensor
            One value per row.
        """
        h = self.cond_net(c)
        logdet = torch.zeros(len(y))
        z = y
        for layer, perm in zip(self.layers, self.perms, strict=True):
            z, ld = layer(z[:, perm], h)
            logdet = logdet + ld
        base = -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)
        return base + logdet

    @torch.no_grad()
    def sample(self, c: NDArray[np.float64], n: int, seed: int | None = None) -> NDArray[np.float32]:
        """``n`` samples of ``y`` for one condition row ``c``.

        Parameters
        ----------
        c : NDArray[np.float64]
            The standardized condition.
        n : int
            Number of samples.
        seed : int | None, default None
            Seed of the draws.

        Returns
        -------
        NDArray[np.float32]
            The samples, a row each.
        """
        g = None if seed is None else torch.Generator().manual_seed(seed)
        cond = torch.as_tensor(np.asarray(c, dtype=np.float32)).reshape(1, -1).repeat(n, 1)
        h = self.cond_net(cond)
        z = torch.randn(n, self.dim, generator=g)
        for layer, perm in zip(reversed(self.layers), reversed(self.perms), strict=True):
            assert isinstance(layer, _Coupling)
            y = layer.inverse(z, h)
            inv = torch.argsort(perm)
            z = y[:, inv]
        return z.numpy()


def train_flow(
    c: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    epochs: int = 300,
    batch: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    verbose: bool = False,
    **kwargs: Unpack[FlowOptions],
) -> tuple[ConditionalFlow, Standardize, Standardize]:
    """Fit a :class:`ConditionalFlow` by maximum likelihood.

    Parameters
    ----------
    c : NDArray[np.float64]
        Conditions, a row per example.
    y : NDArray[np.float64]
        Targets, a row per example.
    epochs : int, default 300
        Passes over the data.
    batch : int, default 256
        Rows per step.
    lr : float, default 0.002
        Learning rate.
    seed : int, default 0
        Seed of the weights and of the shuffling.
    verbose : bool, default False
        Log the loss as it trains.
    **kwargs : Unpack[FlowOptions]
        The flow's shape (:class:`FlowOptions`).

    Returns
    -------
    tuple[ConditionalFlow, Standardize, Standardize]
        ``(flow, sc, sy)``: the flow, and the standardizations of the conditions and targets.
    """
    torch.manual_seed(seed)
    sc, sy = Standardize(c), Standardize(y)
    ct = torch.as_tensor(sc(c), dtype=torch.float32)
    yt = torch.as_tensor(sy(y), dtype=torch.float32)
    flow = ConditionalFlow(y.shape[1], c.shape[1], seed=seed, **kwargs)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for epoch in range(epochs):
        perm = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(yt), batch):
            idx = perm[i:i + batch]
            loss = -flow.log_prob(yt[idx], ct[idx]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(flow.parameters(), 10.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            logger.info(f"flow epoch {epoch}: nll {total / len(yt):.3f}")
    flow.eval()
    return flow, sc, sy


def flow_proposals(
    flow: ConditionalFlow, sc: Standardize, sy: Standardize, cond: NDArray[np.float64], n: int, seed: int | None = None,
) -> NDArray[np.float64]:
    """``n`` proposals ``y`` (unstandardized) for one condition row, most likely first.

    Parameters
    ----------
    flow : ConditionalFlow
        The trained flow.
    sc : Standardize
        Standardization of the conditions.
    sy : Standardize
        Standardization of the targets.
    cond : NDArray[np.float64]
        The condition row, in its own units.
    n : int
        Number of proposals.
    seed : int | None, default None
        Seed of the draws.

    Returns
    -------
    NDArray[np.float64]
        The proposals, a row each.
    """
    ys = flow.sample(sc(cond[None])[0], n, seed=seed)
    with torch.no_grad():
        lp = flow.log_prob(torch.as_tensor(ys, dtype=torch.float32),
                           torch.as_tensor(np.repeat(sc(cond[None]), n, axis=0), dtype=torch.float32))
    order = np.argsort(-lp.numpy())
    return sy.inverse(ys[order])
