"""Record and animate how the Earth-Mars fuel-optimal rendezvous is solved.

1. **Energy-optimal shooting.** Random costates in [0, 1]^7 until one
   converges. Every Newton evaluation of the winning start is a real
   trajectory from Earth; it misses Mars until the residual vanishes.
2. **Energy-to-fuel continuation.** ``L = (T/c)(delta - eps delta (1 - delta))``
   from ``eps = 1`` (smooth throttle) to ``1e-4``: the throttle sharpens into
   bang-bang, and the final mass rises.
3. **The fuel-optimal flight**, solved exactly with located switches: the
   spacecraft thrusts where the switching function is negative and coasts
   where it is positive.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from literature.results import cached_kernels
from literature.transfers import MARS, TU, earth_mars_problem
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.build import Kernels, Trajectory
from auto_optimal_control.shooting import ShootingError, ShootingSolution, SingleShooting, continuation
from visuals.common import (
    BLUE,
    GRID,
    INK,
    INK2,
    MUTED,
    ORANGE,
    RAMP,
    Evaluation,
    Frame,
    Problem,
    Recorded,
    header,
    load,
    recording,
    save,
    style,
    write,
)

logger = logging.getLogger(__name__)

__all__ = ["PROBLEM", "animate", "load", "record", "save"]
DAY = 86400.0 / TU


PROBLEM = Problem(
    name="Earth-to-Mars low-thrust rendezvous",
    story=("A 1000 kg spacecraft with a 0.5 N ion engine (specific impulse 2000 s) starts at "
           "Earth's position and velocity and must\nmatch Mars's 348.8 days later, using the "
           "least propellant. A benchmark of Taheri et al. (arXiv:2409.01490)."),
    formulation=[
        ("maximize", r"$m(t_f)$,  i.e.  minimize $\int_0^{t_f} \frac{T_{max}}{c}\,\delta\,dt$"),
        ("dynamics", r"$\ddot{\mathbf{r}} = -\frac{\mu}{r^3}\,\mathbf{r} + \frac{T_{max}\,"
                     r"\delta}{m}\,\hat{\mathbf{a}}, \quad \dot m = -\frac{T_{max}\,\delta}{c}$"),
        ("controls", r"throttle $\delta \in [0, 1]$,  thrust direction $|\hat{\mathbf{a}}| = 1$"),
        ("boundary", r"$(\mathbf{r}, \mathbf{v})(0)$ = Earth,  $(\mathbf{r}, \mathbf{v})(t_f)$ "
                     r"= Mars,  $t_f = 348.795$ days"),
    ],
    solved_by=[
        "Energy-optimal first: random costates in [0, 1]⁷ until shooting converges (a smooth "
        "throttle).",
        "Energy-to-fuel continuation: L = (T/c)(δ − ε δ(1 − δ)), ε lowered from 1 to 1e-4.",
        "Fuel-optimal bang-bang shooting, every throttle switch located exactly.",
    ],
    summary="max m(t_f),  Earth → Mars rendezvous in 348.8 days,  0.5 N,  Isp 2000 s,  "
            "throttle δ ∈ [0, 1]",
    source="Reference: m(t_f) = 603.935 kg, arXiv:2409.01490 Table 2",
)

def _kepler(
    r0: NDArray[np.float64], v0: NDArray[np.float64], ts: NDArray[np.float64], mu: float,
) -> NDArray[np.float64]:
    """Two-body positions at times ts (sorted either way) from (r0, v0) at ts[0]."""
    from scipy.integrate import solve_ivp

    def f(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        r = y[:3]
        return np.concatenate([y[3:], -mu * r / np.linalg.norm(r) ** 3])

    sol = solve_ivp(f, (ts[0], ts[-1]), np.concatenate([r0, v0]), t_eval=ts, rtol=1e-11,
                    atol=1e-12)
    return sol.y[:3].T


def _period(r0: NDArray[np.float64], v0: NDArray[np.float64], mu: float) -> float:
    a = 1.0 / (2.0 / np.linalg.norm(r0) - np.dot(v0, v0) / mu)
    return float(2 * np.pi * np.sqrt(a ** 3 / mu))


def _sample(k: Kernels, z0: NDArray[np.float64], params: ArrayLike, tf: float, n: int) -> Trajectory | None:
    try:
        tr = k.trajectory(0.0, z0, tf, params, n_points=n)
    except (RuntimeError, ValueError):
        return None
    if tr.status != 0 or not np.all(np.isfinite(tr.z)):
        return None
    return tr


def record(cache_dir: Path | None = None, seed: int = 0, n_tries: int = 200, verbose: bool = True) -> Recorded:
    """Run the solve stages and keep what the animation needs.

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where compiled kernels are kept.
    seed : int, default 0
        Seed of the random draws.
    n_tries : int, default 200
        The most random draws.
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

    kh = cached_kernels(earth_mars_problem(True), cache_dir)
    kf = cached_kernels(earth_mars_problem(False), cache_dir)
    m = MARS
    x0 = m.start()
    base = m.params()
    tf = m.tf
    out: Recorded = {"tf": np.asarray(tf), "m0": np.asarray(m.m0)}

    # 1. Energy-optimal shooting from random costates.
    energy = SingleShooting(kh, [*base, 1.0])
    evaluations = recording(energy)
    rng = np.random.default_rng(seed)
    tries_r: list[float] = []
    win: tuple[NDArray[np.float64], list[Evaluation], ShootingSolution] | None = None
    for _ in range(n_tries):
        try:
            guess = energy.guess_multipliers(rng.uniform(0, 1, 7))
        except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError):
            tries_r.append(np.nan)
            continue
        evaluations.clear()
        sol = energy.solve(guess)
        tries_r.append(sol.residual_norm)
        if sol.success:
            win = (guess, list(evaluations), sol)
            break
    if win is None:
        raise RuntimeError(f"none of {n_tries} random costate draws converged: use more")
    guess, evals, sol = win
    out["tries_R"] = np.array(tries_r)
    pos: list[NDArray[np.float64]] = []
    thr: list[NDArray[np.float64]] = []
    mass: list[NDArray[np.float64]] = []
    r_s: list[float] = []
    for v, res in [(guess, np.nan), *evals]:
        tr = _sample(kh, np.concatenate([x0, v[:7]]), [*base, 1.0], tf, 201)
        if tr is None:
            continue
        pos.append(tr.z[:, :3])
        thr.append(tr.u[:, 3])
        mass.append(tr.z[:, 6] * m.m0)
        r_s.append(res)
    out["shoot_t"] = np.linspace(0, tf, 201)
    out["shoot_r"], out["shoot_delta"], out["shoot_R"] = np.array(pos), np.array(thr), np.array(r_s)
    out["shoot_m"] = np.array(mass)
    say(f"energy: {len(tries_r)} random starts, {len(evals)} evaluations in the winner")

    # 2. Continuation in eps.
    def at(eps: float, g: NDArray[np.float64]) -> ShootingSolution:
        return SingleShooting(kh, [*base, eps]).solve(g, tol=1e-9)

    path = [(1.0, sol), *continuation(at, 1.0, [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4], sol.v)]
    eps: list[float] = []
    cr: list[NDArray[np.float64]] = []
    cd: list[NDArray[np.float64]] = []
    cm: list[NDArray[np.float64]] = []
    for e, s in path:
        tr = _sample(kh, s.z0, [*base, e], tf, 601)
        eps.append(e)
        if tr is None:
            raise RuntimeError(f"the continuation's extremal at eps = {e:g} cannot be sampled")
        cr.append(tr.z[:, :3])
        cd.append(tr.u[:, 3])
        cm.append(tr.z[:, 6] * m.m0)
    out["cont_t"] = np.linspace(0, tf, 601)
    out["cont_eps"], out["cont_r"] = np.array(eps), np.array(cr)
    out["cont_delta"], out["cont_m"] = np.array(cd), np.array(cm)
    say(f"continuation: {len(path) - 1} steps, final mass {cm[-1][-1]:.3f} kg")

    # 3. The exact fuel-optimal flight.
    fuel = SingleShooting(kf, base).solve(path[-1][1].v)
    tr = _sample(kf, fuel.z0, base, tf, 721)
    if tr is None:
        raise RuntimeError("the fuel-optimal extremal cannot be sampled")
    s_mat = np.array([kf.switching(ti, zi, base)[0] for ti, zi in zip(tr.t, tr.z, strict=True)])
    r = kf.propagate(fuel.t0, fuel.z0, tf, base)
    out["fuel_t"], out["fuel_r"] = tr.t, tr.z[:, :3]
    out["fuel_delta"], out["fuel_dir"] = tr.u[:, 3], tr.u[:, :3]
    out["fuel_m"], out["fuel_S"] = tr.z[:, 6] * m.m0, s_mat
    out["switch_t"] = r.switch_times
    out["fuel_residual"] = np.asarray(fuel.residual_norm)
    say(f"fuel: m(tf) = {out['fuel_m'][-1]:.4f} kg, switches at "
        f"{np.round(out['switch_t'] / DAY, 1).tolist()} days")

    # Planets along the flight, and their full orbits.
    out["earth"] = _kepler(m.r_earth, m.v_earth, tr.t, m.mu)
    out["mars"] = _kepler(m.r_mars, m.v_mars, tr.t[::-1], m.mu)[::-1]
    for name, r0, v0 in (("earth_orbit", m.r_earth, m.v_earth), ("mars_orbit", m.r_mars, m.v_mars)):
        p = _period(r0, v0, m.mu)
        out[name] = _kepler(r0, v0, np.linspace(0, p, 361), m.mu)
    return out


CAPTIONS = {
    "shoot": ("1  Energy-optimal shooting",
              "Random initial costates until one converges ({n} start{s}). Every Newton "
              "evaluation is a real flight from\nEarth with a smooth throttle; it misses Mars "
              "until the shooting residual vanishes."),
    "cont": ("2  Energy-to-fuel continuation",
             "The cost moves from energy to fuel, L = (T/c)(δ − ε δ(1 − δ)), as ε goes from 1 to "
             "1e-4. The throttle\nsharpens from smooth into full-on / off, and the spacecraft "
             "arrives heavier."),
    "flight": ("3  The fuel-optimal flight",
               "Solved exactly: the throttle is full on where the switching function S < 0 and "
               "off where S > 0, with\nthe {n} switches located by the integrator. Arrival "
               "mass {m:.3f} kg of {m0:.0f} kg."),
}


def _plan(data: Recorded, fps: int) -> list[Frame]:
    plan: list[Frame] = []
    n = len(data["shoot_R"])
    for i in range(n):
        plan += [("shoot", i)] * max(2, int(75 / n))
    plan += [("shoot", n - 1)] * fps
    for i in range(len(data["cont_eps"])):
        plan += [("cont", i)] * 12
    plan += [("cont", len(data["cont_eps"]) - 1)] * fps
    n = len(data["fuel_t"])
    plan += [("flight", int(i)) for i in np.linspace(0, n - 1, 8 * fps)]
    plan += [("flight", n - 1)] * fps
    return plan


@dataclass
class _Scene:
    """The animation's stage-dependent artists."""

    stage: str | None = None
    k: Line2D | None = None          # the metric's history, or the time cursor in flight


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
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    style()
    cmap = LinearSegmentedColormap.from_list("throttle", [RAMP[0], RAMP[-1]])

    def days(t: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(t, dtype=float) / DAY

    t_days = float(days(data["tf"]))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], left=0.05, right=0.97, top=0.80,
                          bottom=0.105, hspace=0.45, wspace=0.16)
    sky = fig.add_subplot(gs[:, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1], sharex=ax_d)
    ax_k = fig.add_subplot(gs[2, 1])
    title, caption = header(fig)
    status = sky.text(0.02, 0.98, "", transform=sky.transAxes, va="top", fontsize=11)

    sky.set_aspect("equal")
    sky.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), xlabel="x [AU]", ylabel="y [AU]")
    sky.grid(color=GRID, lw=0.6)
    sky.plot(*data["earth_orbit"][:, :2].T, color=MUTED, lw=1)
    sky.plot(*data["mars_orbit"][:, :2].T, color=MUTED, lw=1, ls="--")
    sky.plot(0, 0, "o", color="#eda100", ms=12)
    e0, mf = data["earth"][0], data["mars"][-1]
    sky.plot(*e0[:2], "o", color=INK2, ms=6, mfc="none")
    sky.plot(*mf[:2], "o", color=ORANGE, ms=7, mfc="none")
    sky.text(e0[0] + 0.08, e0[1] - 0.15, "Earth at departure", color=INK2, fontsize=9)
    sky.text(mf[0] + 0.08, mf[1] + 0.05, "Mars at arrival", color=ORANGE, fontsize=9)
    hist = LineCollection([], colors=MUTED, linewidths=0.8, alpha=0.6)
    traj = LineCollection([], linewidths=2.2, cmap=cmap)
    traj.set_clim(0, 1)
    sky.add_collection(hist)
    sky.add_collection(traj)
    craft, = sky.plot([], [], "o", color=INK, ms=6, zorder=6)
    thrust, = sky.plot([], [], color=ORANGE, lw=2.5, zorder=5)
    earth, = sky.plot([], [], "o", color=BLUE, ms=8, zorder=5, label="Earth")
    mars, = sky.plot([], [], "o", color=ORANGE, ms=7, zorder=5, label="Mars")
    craft.set_label("spacecraft (thrust in orange)")
    sky.legend(handles=[earth, mars, craft], loc="lower left", frameon=False, fontsize=9)
    cax = sky.inset_axes((0.6, 0.13, 0.36, 0.025))
    cb = fig.colorbar(traj, cax=cax, orientation="horizontal")
    cb.set_label("throttle δ along the path", fontsize=9)
    cax.tick_params(labelsize=8)

    for ax in (ax_d, ax_m):
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlim(0, t_days)
    ax_d.set(ylim=(-0.05, 1.08), ylabel="throttle δ")
    m_all = np.concatenate([data["cont_m"].ravel(), data["fuel_m"], data["shoot_m"][-1]])
    ax_m.set(ylim=(m_all.min() - 15, data["m0"] + 10), ylabel="mass [kg]", xlabel="t [days]")
    hist_d = LineCollection([], colors=MUTED, linewidths=1, alpha=0.6)
    hist_m = LineCollection([], colors=MUTED, linewidths=1, alpha=0.6)
    ax_d.add_collection(hist_d)
    ax_m.add_collection(hist_m)
    cur_d, = ax_d.plot([], [], color=BLUE, lw=2)
    cur_m, = ax_m.plot([], [], color=BLUE, lw=2)
    heads = [ax.axvline(np.nan, color=INK2, lw=1) for ax in (ax_d, ax_m)]
    state = _Scene()

    def colored(r: NDArray[np.float64], delta: NDArray[np.float64]) -> None:
        pts = r[:, :2]
        traj.set_segments(list(np.stack([pts[:-1], pts[1:]], 1)))
        traj.set_array(0.5 * (delta[:-1] + delta[1:]))

    def setup(stage: str) -> None:
        ax_k.cla()
        ax_k.grid(color=GRID, lw=0.8)
        for art in (hist, hist_d, hist_m, traj):
            art.set_segments([])
        for art in (cur_d, cur_m, craft, thrust, earth, mars):
            art.set_data([], [])
        for h in heads:
            h.set_xdata([np.nan])
        head, body = CAPTIONS[stage]
        if stage == "shoot":
            n = len(data["tries_R"])
            body = body.format(n=n, s="" if n == 1 else "s")
            res = data["shoot_R"]
            fin = res[np.isfinite(res) & (res > 0)]
            ax_k.set(yscale="log", xlim=(-0.5, len(res) - 0.5), ylim=(fin.min() * 0.3, fin.max() * 3),
                     xlabel="residual evaluation", ylabel="‖shooting residual‖")
            state.k, = ax_k.plot([], [], color=BLUE, lw=2, marker="o", ms=4)
        elif stage == "cont":
            mf_ = data["cont_m"][:, -1]
            ax_k.set(xlim=(-0.5, len(mf_) - 0.5), ylim=(mf_.min() - 3, data["fuel_m"][-1] + 3),
                     xlabel="continuation step", ylabel="arrival mass [kg]")
            ax_k.set_xticks(range(len(mf_)), [f"{e:g}" for e in data["cont_eps"]], fontsize=8)
            ax_k.set_xlabel("ε")
            ax_k.axhline(data["fuel_m"][-1], color=INK2, lw=1, ls="--")
            ax_k.text(0.01, 0.9, f"exact fuel-optimal: {data['fuel_m'][-1]:.3f} kg",
                      transform=ax_k.transAxes, color=INK2, fontsize=9)
            state.k, = ax_k.plot([], [], color=BLUE, lw=2, marker="o", ms=5)
        else:
            body = body.format(n=len(data["switch_t"]), m=data["fuel_m"][-1], m0=data["m0"])
            t = days(data["fuel_t"])
            s = data["fuel_S"]
            ax_k.plot(t, s, color=BLUE, lw=2)
            ax_k.axhline(0, color=INK2, lw=1)
            ax_k.fill_between(t, s, 0, where=s < 0, color=BLUE, alpha=0.15, lw=0)
            for ts in days(data["switch_t"]):
                ax_k.axvline(ts, color=INK2, lw=0.8, ls=":")
            ax_k.set(xlim=(0, t_days), xlabel="t [days]", ylabel="switching function S")
            state.k = ax_k.axvline(0, color=INK2, lw=1)
            cur_d.set_data(t, data["fuel_delta"])
            cur_m.set_data(t, data["fuel_m"])
        title.set_text(head)
        caption.set_text(body)
        state.stage = stage

    def draw(frame: Frame) -> Iterable[Artist]:
        stage, i = frame
        if stage == "__reset__":
            state.stage = None
            return ()
        if stage != state.stage:
            setup(stage)
        k = state.k
        assert k is not None
        if stage == "shoot":
            t = days(data["shoot_t"])
            r, d = data["shoot_r"], data["shoot_delta"]
            hist.set_segments([r[j][:, :2] for j in range(max(0, i - 8), i)])
            colored(r[i], d[i])
            hist_d.set_segments([np.column_stack([t, d[j]]) for j in range(max(0, i - 8), i)])
            cur_d.set_data(t, d[i])
            m = data["shoot_m"]
            hist_m.set_segments([np.column_stack([t, m[j]]) for j in range(max(0, i - 8), i)])
            cur_m.set_data(t, m[i])
            res = data["shoot_R"][: i + 1]
            k.set_data(np.arange(i + 1), res)
            miss = np.linalg.norm(r[i][-1] - data["mars"][-1])
            r_txt = "initial guess" if not np.isfinite(res[-1]) else f"‖R‖ = {res[-1]:.1e}"
            status.set_text(f"evaluation {i}   {r_txt}   miss at arrival = {miss:.3f} AU")
        elif stage == "cont":
            t = days(data["cont_t"])
            r, d, m = data["cont_r"], data["cont_delta"], data["cont_m"]
            hist.set_segments([r[j][:, :2] for j in range(i)])
            colored(r[i], d[i])
            hist_d.set_segments([np.column_stack([t, d[j]]) for j in range(i)])
            hist_m.set_segments([np.column_stack([t, m[j]]) for j in range(i)])
            cur_d.set_data(t, d[i])
            cur_m.set_data(t, m[i])
            k.set_data(np.arange(i + 1), m[: i + 1, -1])
            status.set_text(f"ε = {data['cont_eps'][i]:g}   arrival mass = {m[i][-1]:.3f} kg")
        else:
            r, d, a = data["fuel_r"], data["fuel_delta"], data["fuel_dir"]
            if i > 0:
                colored(r[: i + 1], d[: i + 1])
            else:
                traj.set_segments([])
            craft.set_data([r[i, 0]], [r[i, 1]])
            ell = 0.25 * d[i]
            thrust.set_data([r[i, 0], r[i, 0] + ell * a[i, 0]], [r[i, 1], r[i, 1] + ell * a[i, 1]])
            earth.set_data([data["earth"][i, 0]], [data["earth"][i, 1]])
            mars.set_data([data["mars"][i, 0]], [data["mars"][i, 1]])
            tt = float(days(data["fuel_t"][i]))
            for h in heads:
                h.set_xdata([tt])
            k.set_xdata([tt])
            status.set_text(f"day {tt:5.1f}   {'THRUST' if d[i] > 0.5 else 'coast'}   "
                            f"mass = {data['fuel_m'][i]:.2f} kg")
        return ()

    plan = _plan(data, fps)
    mid = next(j for j, f in enumerate(plan) if f[0] == "flight" and f[1] >= 0.62 * len(data["fuel_t"]))
    return write(fig, draw, plan, path, fps, stills_dir, prefix="earth_mars_",
                 still_frames={"flight": mid}, problem=PROBLEM)
