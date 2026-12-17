"""A joint-embedding predictive architecture: where an extremal ends, in an embedding."""

import logging
from typing import TYPE_CHECKING, Unpack

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from auto_optimal_control.learned.data import NetworkOptions, Standardize, mlp

if TYPE_CHECKING:
    from torch import Tensor


logger = logging.getLogger(__name__)




# =============================================================================
# A joint-embedding predictive architecture
# =============================================================================

class ExtremalJEPA(nn.Module):
    """Predict the embedding of where an extremal ends from its start and costates.

    ``context(s, y)`` embeds the start features ``s`` and the costates ``y``;
    ``target(e)`` embeds the end features ``e``; ``predictor`` maps the first
    embedding to the second. The target encoder used in the loss is an
    exponential moving average of the online one, with a stop-gradient, and a
    variance-covariance term (as in VICReg) keeps the embeddings from collapsing.
    """

    def __init__(self, n_start: int, n_y: int, n_end: int, *, dim: int = 64, width: int = 256, depth: int = 3) -> None:
        super().__init__()
        self.context = mlp(n_start + n_y, dim, width, depth)
        self.target = mlp(n_end, dim, width, depth)
        self.ema = mlp(n_end, dim, width, depth)
        self.ema.load_state_dict(self.target.state_dict())
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.predictor = mlp(dim, dim, width, 2)

    def predict(self, s: "Tensor", y: "Tensor") -> "Tensor":
        """The predicted embedding of where the extremals end.

        Parameters
        ----------
        s : Tensor
            Standardized start features.
        y : Tensor
            Standardized costates.

        Returns
        -------
        Tensor
            One embedding per row.
        """
        return self.predictor(self.context(torch.cat([s, y], dim=1)))

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
        """Move the averaged target encoder towards the online one.

        Parameters
        ----------
        decay : float
            How much of the average is kept.
        """
        for pe, pt in zip(self.ema.parameters(), self.target.parameters(), strict=True):
            pe.mul_(decay).add_(pt, alpha=1 - decay)


def _variance_covariance(z: "Tensor") -> "Tensor":
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var = torch.relu(1 - std).mean()
    cov = (z.T @ z) / max(len(z) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var + (off ** 2).sum() / z.shape[1]


def train_jepa(
    s: NDArray[np.float64],
    y: NDArray[np.float64],
    e: NDArray[np.float64],
    *,
    epochs: int = 300,
    batch: int = 256,
    lr: float = 1e-3,
    decay: float = 0.996,
    reg: float = 1.0,
    seed: int = 0,
    verbose: bool = False,
    **kwargs: Unpack[NetworkOptions],
) -> tuple[ExtremalJEPA, Standardize, Standardize, Standardize]:
    """Fit an :class:`ExtremalJEPA` on starts, costates and ends.

    Parameters
    ----------
    s : NDArray[np.float64]
        Start features, a row per example.
    y : NDArray[np.float64]
        Costates, a row per example.
    e : NDArray[np.float64]
        End features, a row per example.
    epochs : int, default 300
        Passes over the data.
    batch : int, default 256
        Rows per step.
    lr : float, default 0.001
        Learning rate.
    decay : float, default 0.996
        Decay of the target encoder's moving average.
    reg : float, default 1.0
        Weight of the variance-covariance term.
    seed : int, default 0
        Seed of the weights and of the shuffling.
    verbose : bool, default False
        Log the loss as it trains.
    **kwargs : Unpack[NetworkOptions]
        The networks' shape (:class:`NetworkOptions`).

    Returns
    -------
    tuple[ExtremalJEPA, Standardize, Standardize, Standardize]
        ``(model, ss, sy, se)``: the model, and the standardizations of the starts, costates and ends.
    """
    torch.manual_seed(seed)
    ss, sy, se = Standardize(s), Standardize(y), Standardize(e)
    st, yt, et = (torch.as_tensor(f(A), dtype=torch.float32) for f, A in ((ss, s), (sy, y), (se, e)))
    model = ExtremalJEPA(s.shape[1], y.shape[1], e.shape[1], **kwargs)
    params = list(model.context.parameters()) + list(model.target.parameters()) \
        + list(model.predictor.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for epoch in range(epochs):
        perm = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(yt), batch):
            idx = perm[i:i + batch]
            pred = model.predict(st[idx], yt[idx])
            with torch.no_grad():
                goal = model.ema(et[idx])
            online = model.target(et[idx])
            # The prediction matches the slow target; the online target encoder learns
            # through the regularizer and its pull to the prediction, and feeds the EMA.
            loss = ((pred - goal) ** 2).mean() + ((online - pred.detach()) ** 2).mean() \
                + reg * _variance_covariance(online)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            model.update_ema(decay)
            total += float(loss.detach()) * len(idx)
        sched.step()
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            logger.info(f"jepa epoch {epoch}: loss {total / len(yt):.4f}")
    model.eval()
    return model, ss, sy, se


def jepa_refine(
    model: ExtremalJEPA,
    ss: Standardize,
    sy: Standardize,
    se: Standardize,
    s: NDArray[np.float64],
    e: NDArray[np.float64],
    y_init: NDArray[np.float64],
    *,
    steps: int = 200,
    lr: float = 0.05,
) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
    """Move costates until the predicted embedding matches the goal's.

    Parameters
    ----------
    model : ExtremalJEPA
        The trained model.
    ss : Standardize
        Standardization of the starts.
    sy : Standardize
        Standardization of the costates.
    se : Standardize
        Standardization of the ends.
    s : NDArray[np.float64]
        The start's features.
    e : NDArray[np.float64]
        The goal's features.
    y_init : NDArray[np.float64]
        First costates, a row each.
    steps : int, default 200
        Gradient steps.
    lr : float, default 0.05
        Step size.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float32]]
        The costates in their own units and their mismatches, lowest first.
    """
    st = torch.as_tensor(ss(np.atleast_2d(s)), dtype=torch.float32)
    with torch.no_grad():
        goal = model.ema(torch.as_tensor(se(np.atleast_2d(e)), dtype=torch.float32))
    y = torch.as_tensor(sy(np.atleast_2d(y_init)), dtype=torch.float32).clone().requires_grad_(True)
    opt = torch.optim.Adam([y], lr=lr)
    s_mat = st.repeat(len(y), 1)
    g = goal.repeat(len(y), 1)
    for _ in range(steps):
        loss = ((model.predict(s_mat, y) - g) ** 2).sum(dim=1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        final = ((model.predict(s_mat, y) - g) ** 2).sum(dim=1).numpy()
    order = np.argsort(final)
    return sy.inverse(y.detach().numpy()[order]), final[order]
