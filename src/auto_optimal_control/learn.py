"""Learned proposals for an :class:`~auto_optimal_control.embedding.ExtremalSet` (needs PyTorch).

Install with the ``learn`` extra: ``pip install auto-optimal-control[learn]``.

Every model here is trained on generated *indirect* extremals and only ever
proposes a starting point: the costates ``lam0`` and the time ``t_f`` for a
query ``(x0, xf)``. A proposal is turned into an extremal by
:class:`~auto_optimal_control.generation.ExtremalGenerator` (which finds its
arcs) and into the answer by
:class:`~auto_optimal_control.embedding.Polisher` (which solves exactly and
checks). A wrong proposal costs time, never a wrong answer.

- :class:`ConditionalFlow`: a normalizing flow of affine couplings, the density
  of ``(lam0, log t_f)`` given the endpoints. Several extremals can join the
  same endpoints, so the inverse map is many-valued; a density represents that
  where a regression would average the branches.
- :class:`ExtremalJEPA`: a joint-embedding predictive architecture. A context
  encoder embeds ``(x0, lam0, t_f)``, a target encoder (an exponential moving
  average of an online one) embeds ``xf``, and a predictor maps the first to
  the second. It is a forward model in a learned space; a query inverts it by
  gradient descent on the costates, from any starting proposal.
"""

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypedDict, Unpack

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn.modules.container import Sequential

    from auto_optimal_control.embedding import EndpointIndex, ExtremalSet

logger = logging.getLogger(__name__)


#: A rescaling of the invariant coordinates, as :func:`train_quasimetric` returns it.
Scale = Callable[[ArrayLike], NDArray[np.float64]]


class NetworkOptions(TypedDict, total=False):
    """The width and depth of a model's networks (:class:`ExtremalJEPA`, :class:`Quasimetric`)."""

    dim: int
    width: int
    depth: int


class FlowOptions(TypedDict, total=False):
    """The shape of a :class:`ConditionalFlow` beyond its dimensions and seed."""

    n_layers: int
    width: int
    depth: int


def _mlp(n_in: int, n_out: int, width: int, depth: int) -> "Sequential":
    layers, n = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(n, width), nn.SiLU()]
        n = width
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class Standardize:
    """Affine maps to zero mean and unit variance per column, and back."""

    def __init__(self, a: NDArray[np.float64]) -> None:
        a = np.asarray(a, dtype=float)
        self.mean = a.mean(axis=0)
        self.std = np.maximum(a.std(axis=0), 1e-12)

    def __call__(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        return (np.asarray(a, dtype=float) - self.mean) / self.std

    def inverse(self, z: NDArray[np.float32]) -> NDArray[np.float64]:
        return np.asarray(z, dtype=float) * self.std + self.mean


def training_data(
    extremals: "ExtremalSet", index: "EndpointIndex",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(C, Y)``: conditions (endpoint features of ``index``) and targets ``(lam0, log t_f)``.

    ``lam0`` is divided by its norm: on ``H = 0`` its scale follows from its
    direction (:meth:`~auto_optimal_control.generation.ExtremalGenerator.on_level_set`)."""
    c = index.features(extremals.x0, extremals.xf)
    lam = extremals.lam0 / np.linalg.norm(extremals.lam0, axis=1, keepdims=True)
    y = np.hstack([lam, np.log(extremals.tf - extremals.t0)[:, None]])
    return c, y


def costates_of(y: ArrayLike) -> tuple[NDArray[np.float64], float]:
    """``(lam0 direction, t_f - t0)`` from a target row."""
    y = np.asarray(y, dtype=float)
    return y[:-1], float(np.exp(y[-1]))


# =============================================================================
# A conditional normalizing flow
# =============================================================================

class _Coupling(nn.Module):
    mask: "Tensor"            # a buffer: moves with the module, not trained

    def __init__(self, dim: int, n_cond: int, mask: "Tensor", width: int, depth: int) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = _mlp(dim + n_cond, 2 * dim, width, depth)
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
        self.cond_net = _mlp(n_cond, n_cond, width, 1)

    def log_prob(self, y: "Tensor", c: "Tensor") -> "Tensor":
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
        """``n`` samples of ``y`` for one condition row ``c``."""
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
    """A :class:`ConditionalFlow` fitted by maximum likelihood; returns ``(flow, sc, sy)``,
    with the standardizations of the conditions and targets."""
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
    """``n`` proposals ``y`` (unstandardized) for one condition row, most likely first."""
    ys = flow.sample(sc(cond[None])[0], n, seed=seed)
    with torch.no_grad():
        lp = flow.log_prob(torch.as_tensor(ys, dtype=torch.float32),
                           torch.as_tensor(np.repeat(sc(cond[None]), n, axis=0), dtype=torch.float32))
    order = np.argsort(-lp.numpy())
    return sy.inverse(ys[order])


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
        self.context = _mlp(n_start + n_y, dim, width, depth)
        self.target = _mlp(n_end, dim, width, depth)
        self.ema = _mlp(n_end, dim, width, depth)
        self.ema.load_state_dict(self.target.state_dict())
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.predictor = _mlp(dim, dim, width, 2)

    def predict(self, s: "Tensor", y: "Tensor") -> "Tensor":
        return self.predictor(self.context(torch.cat([s, y], dim=1)))

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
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
    """An :class:`ExtremalJEPA` on starts ``S``, costates ``Y`` and ends ``E``;
    returns ``(model, ss, sy, se)`` with the standardizations."""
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
    """Costates ``y`` from ``y_init`` (rows) moved to make the predicted embedding
    match the goal's; returns them unstandardized, best (lowest mismatch) first."""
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
        self.f = _mlp(n_s, dim, width, depth)
        self.g = _mlp(n_s, dim, width, depth)
        self.fp = nn.Linear(n_p, dim, bias=False) if n_p else None
        self.gp = nn.Linear(n_p, dim, bias=False) if n_p else None

    def embed(self, s: "Tensor", p: "Tensor") -> "tuple[Tensor, Tensor]":
        """``(f, g)`` of states; differences of them are what ``d`` and the flow read."""
        f, g = self.f(s), self.g(s)
        if self.fp is not None and self.gp is not None:
            f, g = f + self.fp(p), g + self.gp(p)
        return f, g

    def forward(self, s0: "Tensor", p0: "Tensor", s1: "Tensor", p1: "Tensor") -> "Tensor":
        f0, g0 = self.embed(s0, p0)
        f1, g1 = self.embed(s1, p1)
        sym = torch.sqrt(((f1 - f0) ** 2).sum(dim=1) + 1e-12)
        asym = torch.relu(g1 - g0).max(dim=1).values
        return sym + asym


def split_state(
    xs: NDArray[np.float64], invariant: Sequence[int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(s, p)``: a state's features apart from, and along, the invariant coordinates."""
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
    fastest path. Returns ``(model, ss, sp)`` with the standardizations."""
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
    """``d(x0, x1)`` for rows of states (broadcast if one side is a single state)."""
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
    differences from start to goal (which add up along a chain of motions)."""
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
    ``(indices best first, the triangle gaps, d(x0, xf))``."""
    idx = np.arange(len(times)) if near is None else np.asarray(near)
    direct = float(distance(model, ss, sp, x0[None], xf[None], invariant)[0])
    rest = distance(model, ss, sp, ends[idx], xf[None], invariant)
    gap = times[idx] + rest - direct
    order = np.argsort(gap)
    return idx[order], gap[order], direct
