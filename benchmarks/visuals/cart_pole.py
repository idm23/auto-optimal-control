"""Record and animate how the cart-pole benchmark is solved.

The animation has four stages:

1. **Direct method, for comparison.** Kelly's Hermite-Simpson collocation,
   from his straight-line guess (SLSQP). The early iterates are not
   dynamically feasible: the pole turns at a constant rate while the cart
   slides. It converges to the published solution. Nothing below uses it.
2. **Shooting from a random draw.** Newton on the shooting residual from the
   first random costate draw that converges. Every evaluation is a real
   extremal of the cart and pole, which misses the target until the residual
   vanishes.
3. **Random costate search.** Shooting from random costates finds the
   extremals, one cheaper than the published solution.
4. **Both solutions**, the direct one and the cheapest extremal, swinging up
   side by side with their controls.

:func:`record` runs the solves and returns plain arrays (it can be saved with
:func:`save` and reloaded with :func:`load`). :func:`animate` renders them
with matplotlib.
"""

import contextlib
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from literature.classics import CART_POLE_PARAMS, cart_pole_problem
from literature.results import cached_kernels
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.text import Text
from numpy.typing import NDArray

from auto_optimal_control.build import Kernels, running_cost
from auto_optimal_control.shooting import ShootingError, ShootingSolution, SingleShooting
from visuals.common import (
    BLUE,
    GRID,
    INK2,
    MUTED,
    ORANGE,
    Frame,
    Problem,
    Recorded,
    load,
    recording,
    save,
    style,
    write,
)

logger = logging.getLogger(__name__)

__all__ = ["PROBLEM", "animate", "load", "record", "save"]

PUBLISHED_J = 58.80819
N_SAMPLES = 121          # time samples per recorded trajectory

PROBLEM = Problem(
    name="Cart-pole swing-up",
    story=("Swing a pole from hanging straight down to balanced upright while moving the cart "
           "1 m to the right, in exactly 2 s,\nwith the least force effort. The benchmark of "
           "Kelly's direct-collocation tutorial (SIAM Review, 2017)."),
    formulation=[
        ("minimize", r"$J = \int_0^{2} u^2\,dt$"),
        ("dynamics", r"$\ddot x = \frac{l m_2 \sin\theta\,\dot\theta^2 + u + m_2 g \cos\theta"
                     r"\sin\theta}{m_1 + m_2 \sin^2\theta}, \quad \ddot\theta = -\frac{l m_2"
                     r"\cos\theta\sin\theta\,\dot\theta^2 + u\cos\theta + (m_1 + m_2) g"
                     r"\sin\theta}{l\,(m_1 + m_2 \sin^2\theta)}$"),
        ("force limit", r"$|u| \leq 20$ N"),
        ("boundary", r"$x: 0 \to 1$ m,  $\theta: 0 \to \pi$,  at rest at $t = 0$ and "
                     r"$t = 2$ s"),
        ("constants", r"$m_1 = 1$ kg (cart),  $m_2 = 0.3$ kg (pole),  $l = 0.5$ m,  "
                      r"$g = 9.81$ m/s$^2$"),
    ],
    solved_by=[
        "For comparison: Kelly's direct method (Hermite-Simpson collocation, SLSQP) from his "
        "straight-line guess.",
        "Indirect: Newton on the shooting residual from random costate draws, nothing else.",
        "The random search finds the extremals, one cheaper than the published solution.",
    ],
    summary="min ∫u² dt,  cart-pole swing-up in T = 2 s,  |u| ≤ 20 N,  cart moves 1 m",
    source="Reference: M. Kelly, An introduction to trajectory optimization, SIAM Review 59 "
           "(2017), section 6",
)


# =============================================================================
# Recording
# =============================================================================

#: A direct-method iterate: states (n + 1, 4), controls (n + 1,), cost, ``||defects||``.
Iterate = tuple[NDArray[np.float64], NDArray[np.float64], float, float]


def _direct_iterates(p: Sequence[float], n: int = 40) -> tuple[NDArray[np.float64], list[Iterate]]:
    """Kelly's direct method with every SLSQP iterate: (t, [(X, U, J, defect)])."""
    from literature.classics import cart_pole_plant
    from scipy.optimize import minimize

    duration, umax, d = p[6], p[4], p[5]
    h = duration / n

    def split(w: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return w[:4 * (n + 1)].reshape(n + 1, 4), w[4 * (n + 1):]

    def defects(w: NDArray[np.float64]) -> NDArray[np.float64]:
        xs, us = split(w)
        out: list[NDArray[np.float64]] = []
        for i in range(n):
            fk, fk1 = cart_pole_plant(xs[i], us[i], p), cart_pole_plant(xs[i + 1], us[i + 1], p)
            um = 0.5 * (us[i] + us[i + 1])
            xm = 0.5 * (xs[i] + xs[i + 1]) + h / 8 * (fk - fk1)
            out.append(xs[i + 1] - xs[i] - h / 6 * (fk + 4 * cart_pole_plant(xm, um, p) + fk1))
        out += [xs[0], xs[-1] - [d, np.pi, 0, 0]]
        return np.concatenate(out)

    def cost(w: NDArray[np.float64]) -> float:
        _, us = split(w)
        um = 0.5 * (us[:-1] + us[1:])
        return h / 6 * float(np.sum(us[:-1] ** 2 + 4 * um ** 2 + us[1:] ** 2))

    t = np.linspace(0, duration, n + 1)
    w0 = np.concatenate([np.stack([d * t / duration, np.pi * t / duration, 0 * t, 0 * t], 1).ravel(),
                         np.zeros(n + 1)])
    iterates: list[Iterate] = []

    def keep(w: NDArray[np.float64]) -> None:
        xs, us = split(w)
        iterates.append((xs.copy(), us.copy(), float(cost(w)),
                         float(np.linalg.norm(defects(w)))))

    keep(w0)
    bounds = ([(-2, 2), (None, None), (None, None), (None, None)] * (n + 1)
              + [(-umax, umax)] * (n + 1))
    minimize(cost, w0, method="SLSQP", constraints={"type": "eq", "fun": defects},
             bounds=bounds, callback=keep, options={"maxiter": 500, "ftol": 1e-12})
    return t, iterates


def _sample(
    k: Kernels, z0: NDArray[np.float64], p: NDArray[np.float64], n: int = N_SAMPLES,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
    """(t, z, u) of the extremal from z0, or None if it cannot be propagated."""
    try:
        tr = k.trajectory(0.0, z0, p[6], p, n_points=n)
    except (RuntimeError, ValueError):
        return None
    if tr.status != 0 or not np.all(np.isfinite(tr.z)):
        return None
    return tr.t, tr.z[:, :4], tr.u[:, 0]


def record(cache_dir: Path | None = None, seed: int = 0, n_random: int = 400, verbose: bool = True) -> Recorded:
    """Run the three solve stages and keep what the animation needs.

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    seed : int, default 0
        Seed of the random draws.
    n_random : int, default 400
        Number of random draws.
    verbose : bool, default True
        Log the stages.

    Returns
    -------
    Recorded
        The recording.
    """
    def say(msg: str) -> None:
        if verbose:
            logger.info(msg)

    start = time.perf_counter()
    k = cached_kernels(cart_pole_problem(), cache_dir)
    p = np.array(CART_POLE_PARAMS)
    out: Recorded = {"params": p}

    # 1. Direct method.
    t_dir, its = _direct_iterates(CART_POLE_PARAMS)
    out["direct_t"] = t_dir
    out["direct_X"] = np.array([X for X, *_ in its])
    out["direct_U"] = np.array([U for _, U, *_ in its])
    out["direct_J"] = np.array([cost for *_, cost, _ in its])
    out["direct_defect"] = np.array([d for *_, d in its])
    say(f"direct: {len(its) - 1} SLSQP iterations, J = {its[-1][2]:.4f} "
        f"({time.perf_counter() - start:.0f} s)")

    # 2 and 3. Random costate search; the first draw that converges is
    # replayed with every Newton evaluation kept.
    plain = SingleShooting(k, p)
    rng = np.random.default_rng(seed)
    draws: list[NDArray[np.float64]] = []
    tries_j: list[float] = []
    tries_z: list[NDArray[np.float64]] = []
    tries_ok: list[bool] = []
    for _ in range(n_random):
        lam0 = rng.uniform(-60, 60, 4)
        draws.append(lam0)
        s: ShootingSolution | None = None
        with contextlib.suppress(ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError):
            s = plain.solve(plain.guess_multipliers(lam0))
        # A draw counts if it converged and its extremal can be sampled.
        sample = _sample(k, s.z0, p) if s is not None and s.residual_norm < 1e-10 else None
        if s is None or sample is None:
            tries_ok.append(False)
            tries_j.append(np.nan)
            tries_z.append(np.full((N_SAMPLES, 4), np.nan))
            continue
        tries_ok.append(True)
        tries_j.append(running_cost([k.propagate(0, s.z0, p[6], p, cost=True)]))
        tries_z.append(sample[1])
    search_ok = np.array(tries_ok)
    out["search_J"], out["search_ok"] = np.array(tries_j), search_ok
    out["search_z"] = np.array(tries_z)
    # The direct solution, resampled for the motion (orange).
    from scipy.interpolate import CubicSpline
    t_m = np.linspace(0, p[6], 241)
    out["published_t"] = t_m
    out["published_z"] = CubicSpline(t_dir, its[-1][0])(t_m)
    out["published_u"] = CubicSpline(t_dir, its[-1][1])(t_m)
    out["published_J"] = np.asarray(its[-1][2])
    if not search_ok.any():
        raise RuntimeError(f"none of {n_random} random costate draws converged: use more")
    first = int(np.flatnonzero(search_ok)[0])
    shoot = SingleShooting(k, p)
    v0 = shoot.guess_multipliers(draws[first])
    evaluations = recording(shoot)
    shoot.solve(v0)
    polish_t: list[NDArray[np.float64]] = []
    polish_z: list[NDArray[np.float64]] = []
    polish_u: list[NDArray[np.float64]] = []
    polish_r: list[float] = []
    for v, res in [(v0, np.nan), *evaluations]:
        smp = _sample(k, np.concatenate([np.zeros(4), v[:4]]), p)
        if smp is None:
            continue
        polish_t.append(smp[0])
        polish_z.append(smp[1])
        polish_u.append(smp[2])
        polish_r.append(res)
    out["polish_t"], out["polish_z"] = polish_t[0], np.array(polish_z)
    out["polish_u"], out["polish_R"] = np.array(polish_u), np.array(polish_r)
    say(f"draw {first + 1}: {len(evaluations)} evaluations to converge")
    best = int(np.nanargmin(out["search_J"]))
    out["best_J"] = out["search_J"][best]
    say(f"search: {int(search_ok.sum())}/{n_random} converged, "
        f"best J = {out['best_J']:.6f} ({time.perf_counter() - start:.0f} s)")
    lam_best = plain.solve(plain.guess_multipliers(draws[best])).lam0

    # 4. The cheapest extremal, finely sampled for the motion.
    fine = _sample(k, np.concatenate([np.zeros(4), lam_best]), p, n=241)
    if fine is None:
        raise RuntimeError("the cheapest extremal could not be resampled")
    t, z, u = fine
    out["best_t"], out["best_z"], out["best_u"] = t, z, u
    return out


# =============================================================================
# Rendering
# =============================================================================

POLE = 0.5                                     # pole length l (params[2])


def _poses(z: NDArray[np.float64], k: int = 9) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cart and pole-tip positions at k evenly spaced times of a trajectory z (n, 4)."""
    idx = np.linspace(0, len(z) - 1, k).round().astype(int)
    x, q = z[idx, 0], z[idx, 1]
    return x, np.stack([x + POLE * np.sin(q), -POLE * np.cos(q)], 1)


def _frame_plan(data: Recorded, fps: int) -> list[Frame]:
    plan: list[Frame] = []
    n_dir = len(data["direct_J"])
    for i in np.unique(np.linspace(0, n_dir - 1, min(n_dir, 45)).round().astype(int)):
        plan += [("direct", int(i))] * 2
    plan += [("direct", n_dir - 1)] * fps
    n_pol = len(data["polish_R"])
    for i in range(n_pol):
        plan += [("polish", i)] * max(2, int(60 / n_pol))
    plan += [("polish", n_pol - 1)] * fps
    n_try = len(data["search_J"])
    per = max(1, int(np.ceil(n_try / 150)))
    for i in range(per - 1, n_try + per - 1, per):
        plan.append(("search", min(i, n_try - 1)))
    plan += [("search", n_try - 1)] * fps
    n_mot = len(data["best_t"])
    for _ in range(2):
        plan += [("motion", int(i)) for i in np.linspace(0, n_mot - 1, 2 * fps)]
        plan += [("motion", n_mot - 1)] * (fps // 2)
    return plan


CAPTIONS = {
    "direct": ("1  For comparison: the direct method (Kelly 2017)",
               "Hermite-Simpson collocation from a straight-line guess; nothing below uses it. "
               "Early iterates are not\ndynamically feasible: the defects measure how far each is "
               "from the equations of motion."),
    "polish": ("2  Shooting from a random costate draw",
               "Newton on the shooting residual from the first random draw that converges. "
               "Every evaluation is a\nreal extremal of the cart and pole; it misses the target "
               "until the residual vanishes."),
    "search": ("3  Random costate search",
               "Shooting from random costates. {n_ok} of {n} starts converge, {to_best} to an "
               "extremal that never\npushes the cart past x = 1 and costs {gain:.1f}% less "
               "than the published one."),
    "motion": ("4  The two solutions",
               "The direct solution, which is the published one (orange), and the cheaper "
               "extremal found by search (blue),\nin real time (slowed 2x)."),
}


@dataclass
class _Scene:
    """The animation's stage-dependent artists."""

    stage: str | None = None
    m_line: Line2D | None = None             # the metric's history, direct or polish
    m_dots: PathCollection | None = None     # the search's costs
    best: Text | None = None
    mhead: Line2D | None = None


def animate(
    data: Recorded, path: str | Path, fps: int = 30, dpi: int = 100, stills_dir: str | Path | None = None,
) -> Path:
    """Render the recording.

    Parameters
    ----------
    data : Recorded
        What :func:`record` kept.
    path : str | Path
        Where the animation is written: ``.mp4`` needs ffmpeg, ``.gif`` Pillow.
    fps : int, default 30
        Frames per second.
    dpi : int, default 100
        Dots per inch.
    stills_dir : str | Path | None, default None
        Where each stage's last frame is saved as a PNG, if given.

    Returns
    -------
    Path
        Where it was written.
    """
    import matplotlib.pyplot as plt

    style()
    p = data["params"]
    duration, d = p[6], p[5]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], left=0.05, right=0.97, top=0.80,
                          bottom=0.08, hspace=0.45, wspace=0.18)
    scene = fig.add_subplot(gs[:, 0])
    ax_q = fig.add_subplot(gs[0, 1])
    ax_x = fig.add_subplot(gs[1, 1], sharex=ax_q)
    ax_m = fig.add_subplot(gs[2, 1])
    title = fig.text(0.05, 0.94, "", fontsize=17, weight="bold")
    caption = fig.text(0.05, 0.85, "", fontsize=10.5, color=INK2, va="bottom")
    status = scene.text(0.02, 0.97, "", transform=scene.transAxes, va="top", fontsize=11)

    # The scene: track, target pose (dashed), and the moving or strobed cart-poles.
    scene.set_aspect("equal")
    scene.set(xlim=(-0.75, 1.75), ylim=(-0.75, 0.75), xticks=[0, 0.5, 1], yticks=[])
    scene.spines[["left"]].set_visible(False)
    scene.axhline(0, color=INK2, lw=1.2, zorder=1)
    scene.plot([d, d], [0, POLE], color=INK2, lw=2, ls="--", zorder=1)
    scene.plot([d - 0.12, d + 0.12], [0, 0], color=INK2, lw=10, alpha=0.15, zorder=1,
               solid_capstyle="butt")
    scene.text(d, POLE + 0.06, "target", ha="center", color=INK2)
    key = scene.text(0.02, 0.03, "poses at 9 evenly spaced times; darker = later",
                     transform=scene.transAxes, color=INK2, fontsize=9)
    scene.set_xlabel("cart position x [m]")
    strobe_poles = LineCollection([], linewidths=2.5, zorder=3)
    strobe_carts = LineCollection([], linewidths=12, zorder=2, capstyle="butt")
    scene.add_collection(strobe_carts)
    scene.add_collection(strobe_poles)
    movers: dict[str, tuple[Line2D, Line2D]] = {}
    for name, color in (("published", ORANGE), ("best", BLUE)):
        cart, = scene.plot([], [], color=color, lw=16, solid_capstyle="butt", alpha=0.85,
                           zorder=4)
        pole, = scene.plot([], [], color=color, lw=3.5, marker="o", markevery=[1], ms=9,
                           zorder=5)
        movers[name] = (cart, pole)

    for ax, label, target in ((ax_q, "pole angle θ [rad]", np.pi), (ax_x, "cart x [m]", d)):
        ax.axhline(target, color=INK2, lw=1, ls="--")
        ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlim(0, duration)
    ax_x.set_xlabel("t [s]")
    ax_q.set_ylim(-1.5, 4.8)
    ax_x.set_ylim(-0.8, 1.8)
    ax_m.grid(color=GRID, lw=0.8)
    hist_q = LineCollection([], colors=MUTED, linewidths=1, alpha=0.5)
    hist_x = LineCollection([], colors=MUTED, linewidths=1, alpha=0.5)
    ax_q.add_collection(hist_q)
    ax_x.add_collection(hist_x)
    cur_q, = ax_q.plot([], [], color=BLUE, lw=2)
    cur_x, = ax_x.plot([], [], color=BLUE, lw=2)
    ref_q, = ax_q.plot([], [], color=ORANGE, lw=2)
    ref_x, = ax_x.plot([], [], color=ORANGE, lw=2)
    head = [ax.axvline(np.nan, color=INK2, lw=1) for ax in (ax_q, ax_x)]

    def strobe(z: NDArray[np.float64], color: str) -> None:
        xs, tips = _poses(z)
        alphas = np.linspace(0.15, 1.0, len(xs))
        r, g, b = to_rgb(color)
        rgba = [(r, g, b, float(a)) for a in alphas]
        strobe_poles.set_segments([[(x, 0), tuple(tp)] for x, tp in zip(xs, tips, strict=True)])
        strobe_carts.set_segments([[(x - 0.12, 0), (x + 0.12, 0)] for x in xs])
        strobe_poles.set_colors(rgba)
        strobe_carts.set_colors([(r, g, b, a * 0.6) for r, g, b, a in rgba])

    def clear_movers() -> None:
        for cart, pole in movers.values():
            cart.set_data([], [])
            pole.set_data([], [])

    state = _Scene()

    def setup(stage: str) -> None:
        """Reset the stage-dependent artists when a stage begins."""
        ax_m.cla()
        ax_m.grid(color=GRID, lw=0.8)
        for art in (cur_q, cur_x, ref_q, ref_x):
            art.set_data([], [])
        hist_q.set_segments([])
        hist_x.set_segments([])
        for h in head:
            h.set_xdata([np.nan])
        clear_movers()
        key.set_visible(stage != "motion")
        strobe_poles.set_segments([])
        strobe_carts.set_segments([])
        t_head, body = CAPTIONS[stage]
        if stage == "search":
            ok = data["search_ok"].astype(bool)
            cost = data["search_J"][ok]
            n_best = int(np.sum(np.abs(cost - data["best_J"]) < 1e-6))
            if len(cost):
                body = body.format(n_ok=int(ok.sum()), n=len(ok),
                                   to_best="all" if n_best == len(cost) else f"{n_best} of them",
                                   gain=100 * (1 - data["best_J"] / data["published_J"]))
            else:
                body = (f"Shooting from random costates. None of {len(ok)} starts converged "
                        "(use more starts).")
        title.set_text(t_head)
        caption.set_text(body)
        if stage == "direct":
            n = len(data["direct_defect"])
            ax_m.set(yscale="log", xlim=(-1, n), xlabel="SLSQP iteration",
                     ylabel="‖defects‖")
            ax_m.set_ylim(max(np.nanmin(data["direct_defect"]) * 0.3, 1e-14),
                          np.nanmax(data["direct_defect"]) * 3)
            state.m_line, = ax_m.plot([], [], color=BLUE, lw=2, marker="o", ms=3)
        elif stage == "polish":
            res = data["polish_R"]
            n = len(res)
            ax_m.set(yscale="log", xlim=(-0.5, n - 0.5), xlabel="residual evaluation",
                     ylabel="‖shooting residual‖")
            finite = res[np.isfinite(res) & (res > 0)]
            ax_m.set_ylim(max(finite.min() * 0.3, 1e-16), finite.max() * 3)
            state.m_line, = ax_m.plot([], [], color=BLUE, lw=2, marker="o", ms=4)
        elif stage == "search":
            cost = data["search_J"][data["search_ok"].astype(bool)]
            if not len(cost):
                cost = np.array([data["published_J"]])
            j_pub = float(data["published_J"])
            lo = min(float(np.nanmin(cost)), j_pub)
            hi = max(float(np.nanpercentile(cost, 95)), j_pub)
            pad = 0.25 * (hi - lo) + 0.1
            ax_m.set(xlim=(0, len(data["search_J"])), ylim=(lo - pad, hi + pad),
                     xlabel="random start", ylabel="cost J of the extremal")
            ax_m.axhline(j_pub, color=ORANGE, lw=1.5, ls="--")
            ax_m.text(0.99, (j_pub - lo + pad) / (hi - lo + 2 * pad) + 0.04,
                      f"published J = {j_pub:.3f}", transform=ax_m.transAxes,
                      ha="right", color=ORANGE)
            state.m_dots = ax_m.scatter([], [], s=12, color=BLUE)
            state.best = ax_m.text(0.01, 0.06, "", transform=ax_m.transAxes, color=BLUE)
        else:
            ax_m.set(xlim=(0, duration), xlabel="t [s]", ylabel="force u [N]")
            ax_m.axhline(0, color=INK2, lw=0.8)
            ax_m.plot(data["published_t"], data["published_u"], color=ORANGE, lw=2)
            ax_m.plot(data["best_t"], data["best_u"], color=BLUE, lw=2)
            state.mhead = ax_m.axvline(0, color=INK2, lw=1)
            for z, lq, lx, tt in ((data["published_z"], ref_q, ref_x, data["published_t"]),
                                  (data["best_z"], cur_q, cur_x, data["best_t"])):
                lq.set_data(tt, z[:, 1])
                lx.set_data(tt, z[:, 0])
        state.stage = stage

    def draw(frame: Frame) -> Iterable[Artist]:
        stage, i = frame
        if stage == "__reset__":
            state.stage = None
            return ()
        if stage != state.stage:
            setup(stage)
        if stage == "direct":
            t = data["direct_t"]
            xs_ = data["direct_X"]
            lo = max(0, i - 6)
            hist_q.set_segments([np.column_stack([t, xs_[j, :, 1]]) for j in range(lo, i)])
            hist_x.set_segments([np.column_stack([t, xs_[j, :, 0]]) for j in range(lo, i)])
            cur_q.set_data(t, xs_[i, :, 1])
            cur_x.set_data(t, xs_[i, :, 0])
            strobe(xs_[i], BLUE)
            dfc = data["direct_defect"][: i + 1]
            assert state.m_line is not None
            state.m_line.set_data(np.arange(i + 1), dfc)
            status.set_text(f"iteration {i}   J = {data['direct_J'][i]:.3f}   "
                            f"‖defects‖ = {dfc[-1]:.1e}")
        elif stage == "polish":
            t, zs = data["polish_t"], data["polish_z"]
            hist_q.set_segments([np.column_stack([t, zs[j, :, 1]]) for j in range(i)])
            hist_x.set_segments([np.column_stack([t, zs[j, :, 0]]) for j in range(i)])
            cur_q.set_data(t, zs[i, :, 1])
            cur_x.set_data(t, zs[i, :, 0])
            strobe(zs[i], BLUE)
            res = data["polish_R"][: i + 1]
            assert state.m_line is not None
            state.m_line.set_data(np.arange(i + 1), res)
            miss = np.abs(zs[i, -1] - [d, np.pi, 0, 0]).max()
            r_txt = "initial guess" if not np.isfinite(res[-1]) else f"‖R‖ = {res[-1]:.1e}"
            status.set_text(f"evaluation {i}   {r_txt}   end-state miss = {miss:.1e}")
        elif stage == "search":
            ok, cost, zs = data["search_ok"].astype(bool), data["search_J"], data["search_z"]
            idx = np.flatnonzero(ok[: i + 1])
            t = data["polish_t"]
            shown = idx[-40:]
            hist_q.set_segments([np.column_stack([t, zs[j, :, 1]]) for j in shown])
            hist_x.set_segments([np.column_stack([t, zs[j, :, 0]]) for j in shown])
            if len(idx):
                j = idx[-1]
                cur_q.set_data(t, zs[j, :, 1])
                cur_x.set_data(t, zs[j, :, 0])
                strobe(zs[j], BLUE)
                assert state.m_dots is not None and state.best is not None
                state.m_dots.set_offsets(np.column_stack([idx, cost[idx]]))
                best = np.nanmin(cost[idx])
                state.best.set_text(f"best so far J = {best:.3f}")
            status.set_text(f"start {i + 1} / {len(cost)}   converged: {len(idx)}")
        else:
            strobe_poles.set_segments([])
            strobe_carts.set_segments([])
            for name in ("published", "best"):
                z = data[f"{name}_z"][i]
                cart, pole = movers[name]
                cart.set_data([z[0] - 0.12, z[0] + 0.12], [0, 0])
                pole.set_data([z[0], z[0] + POLE * np.sin(z[1])], [0, -POLE * np.cos(z[1])])
            tt = data["best_t"][i]
            for h in head:
                h.set_xdata([tt])
            assert state.mhead is not None
            state.mhead.set_xdata([tt])
            status.set_text(f"t = {tt:.2f} s   direct J = {data['published_J']:.3f}   "
                            f"found J = {data['best_J']:.3f}")
        return ()

    plan = _frame_plan(data, fps)
    # The motion's still is mid-swing, not at the target where both coincide.
    mid = next(j for j, f in enumerate(plan) if f[0] == "motion" and f[1] >= len(data["best_t"]) // 2)
    return write(fig, draw, plan, path, fps, stills_dir, prefix="cart_pole_",
                 still_frames={"motion": mid}, problem=PROBLEM)
