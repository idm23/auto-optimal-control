"""Growing an extremal backward from its end, limit by limit."""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.backward.records import FAILURES, Arc, Extremal, RejectedError
from auto_optimal_control.kernels.sampled import running_cost

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.generation import ExtremalGenerator


def out_of_time(self: "ExtremalGenerator") -> None:
    """Reject the draw when its time budget is spent.

    Raises
    ------
    RejectedError
        If it is.
    """
    if time.perf_counter() > self._deadline:
        raise RejectedError("out of time", f"{self.max_seconds} s")


def on_level_set(self: "ExtremalGenerator", x0: NDArray[np.float64], lam0: NDArray[np.float64]) -> NDArray[np.float64]:
    """``lam0`` scaled along its ray so that ``H(t0) = 0`` (free final time).

    Along ``s lam0`` the Hamiltonian ``min_u L + s lam0 . f`` is concave
    in ``s`` and starts at ``min_u L``, so there is at most one positive
    root; :class:`RejectedError` when there is none.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.

    Returns
    -------
    NDArray[np.float64]
        The scaled costates.

    Raises
    ------
    RejectedError
        If no scale gives ``H = 0``.
    """
    k, p = self.kernels, self.params
    lam0 = np.asarray(lam0, dtype=float)
    if not self.free_time:
        return lam0

    def ham(s: float) -> float:
        return k.hamiltonian(self.t0, np.concatenate([x0, s * lam0]), p)

    lo, hi = 0.0, 1.0
    if ham(lo) <= 0:
        raise RejectedError("no level set", "H(0) <= 0")
    while ham(hi) > 0:
        hi *= 2
        if hi > 1e8:
            raise RejectedError("no level set", "H stays positive along the ray")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ham(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * hi:
            break
    return hi * lam0


def generate(
    self: "ExtremalGenerator", x0: NDArray[np.float64], lam0: NDArray[np.float64], tf: float | None = None,
    rng: "int | Generator | None" = None,
) -> Extremal:
    """The exact extremal from ``x0`` nearest the costates ``lam0``, over ``[t0, tf]``.

    ``tf`` is required when the final time is free (it is then the end of
    the motion generated) and must be omitted otherwise. Raises
    :class:`RejectedError` when the draw gives no valid extremal.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    tf : float | None, default None
        The final time, when it is free.
    rng : int | Generator | None, default None
        Generator of the random draws, or its seed.

    Returns
    -------
    Extremal
        The extremal.

    Raises
    ------
    RejectedError
        If the draw gives no valid extremal.
    """
    n = self.kernels.N_STATES
    x0 = np.asarray(x0, dtype=float).reshape(n)
    if self.free_time:
        if tf is None:
            raise ValueError("the final time is free: give tf")
        tf = float(tf)
    else:
        if tf is not None:
            raise ValueError("the final time is fixed by the problem")
        if self.fixed_tf is None:
            raise ValueError("the problem fixes no final time: give tf")
        tf = self.fixed_tf
    self._rng = np.random.default_rng(rng)
    self._deadline = (time.perf_counter() + self.max_seconds if self.max_seconds
                      else np.inf)
    lam0 = self.on_level_set(x0, lam0)
    return self._grow(x0, lam0, [], tf)


def grow(
    self: "ExtremalGenerator",
    x0: NDArray[np.float64],
    lam0: NDArray[np.float64],
    arcs: Sequence[Arc],
    tf: float,
) -> Extremal:
    """From ``(x0, lam0)`` and the arcs ``(c, t_in, t_out, pi)`` so far, the
    extremal with every violated limit made an arc (or truncated before it).

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.

    Returns
    -------
    Extremal
        The extremal.
    """
    k = self.kernels
    span = tf - self.t0
    tf_cap = self.t0 + self.extend * span
    valid = None                 # (x0, lam0, arcs, err, t_violation): valid up to t_violation
    for _ in range(self.max_rounds + 12):
        self._out_of_time()
        try:
            x0, lam0, arcs, err = self._project(x0, lam0, arcs, tf)
        except RejectedError:
            if valid is None or not self.truncate:
                raise
            return self._truncated(*valid, why="projection")
        dead = [i for i, a in enumerate(arcs) if a[3] < -1e-9 * max(1.0, abs(a[3]))
                or a[2] - a[1] < 1e-9 * span]
        if dead:
            arcs = [a for i, a in enumerate(arcs) if i not in dead]
            continue
        try:
            shoot, order = self._shooting(x0, arcs)
            _, _, v, segs = self._rows(shoot, order, x0, lam0, arcs, tf, jac=False)
            broken = self._negative_multiplier(shoot, v, arcs, order)
        except FAILURES as exc:
            if valid is None or not self.truncate:
                raise RejectedError("propagation failed", str(exc)) from exc
            return self._truncated(*valid, why="propagation failed")
        if broken is not None:
            # mu crosses zero inside the arc: it ends there (the free arc after is checked next).
            i, t_zero = broken
            c, t_in, _, pi = arcs[i]
            if t_zero <= t_in + 1e-6 * span:
                arcs.pop(i)
            else:
                arcs[i] = (c, t_in, t_zero, pi)
            continue
        try:
            hit = self._violations(shoot, v, segs)
        except FAILURES as exc:
            if valid is None or not self.truncate:
                raise RejectedError("propagation failed", str(exc)) from exc
            return self._truncated(*valid, why="propagation failed")
        if hit is None:
            return self._finish(x0, lam0, arcs, tf, err)
        c, a, b, peak, tp = hit
        valid = (x0, lam0, list(arcs), err, a)
        if k.CONSTRAINT_NAMES[c] in self.unsupported:
            if self.truncate:
                return self._truncated(*valid, why="unsupported limit")
            raise RejectedError("unsupported limit", k.CONSTRAINT_NAMES[c])
        if c in self._offsets and self.regular:
            if np.isnan(b):
                # Still rising at the end: its peak, where the arc is born, lies
                # beyond. The duration is free, so extend the motion past it.
                if tf < tf_cap:
                    tf = min(1.25 * tf - 0.25 * self.t0, tf_cap)
                    span = tf - self.t0
                    continue
                if self.truncate:
                    return self._truncated(*valid, why="rising at the end")
                raise RejectedError("violated at the end", k.CONSTRAINT_NAMES[c])
            try:
                x0, lam0, arcs = self._birth(x0, lam0, arcs, tf, c, peak, tp, rng=self._rng)
            except RejectedError as exc:
                if self.truncate:
                    return self._truncated(*valid, why="birth: " + exc.reason)
                raise
            continue
        near = 1e-3 * span
        def reach(arc: Arc, tf: float = tf) -> float:
            return tf if np.isnan(arc[2]) else arc[2]
        same = [i for i, arc in enumerate(arcs)
                if arc[0] == c and arc[1] - near <= (tf if np.isnan(b) else b)
                and reach(arc) + near >= a]
        if same:
            i = same[0]
            cc, t_in, t_out, pi = arcs[i]
            t_out = np.nan if np.isnan(b) or np.isnan(t_out) else max(t_out, b)
            arcs[i] = (cc, min(t_in, a), t_out, pi)
        else:
            if not np.isnan(b) and b - a < 1e-6 * span:
                a, b = tp - 1e-4 * span, tp + 1e-4 * span
            a = max(a, self.t0 + 1e-4 * span)
            if not np.isnan(b):
                b = min(max(b, a + 1e-4 * span), tf - 1e-4 * span)
            arcs.append((c, a, b, 0.0))
        arcs.sort(key=lambda arc: arc[1])
    if valid is not None and self.truncate:
        return self._truncated(*valid, why="too many rounds")
    raise RejectedError("too many rounds", f"{len(arcs)} arcs")


def birth(
    self: "ExtremalGenerator",
    x0: NDArray[np.float64],
    lam0: NDArray[np.float64],
    arcs: Sequence[Arc],
    tf: float,
    c: int,
    peak: float,
    tp: float,
    rng: "int | Generator | None" = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Arc]]:
    """Arcs with a new one of limit ``c``, whose free trajectory peaks above it at ``tp``.

    First the peak is brought down to the limit: with the limit raised to
    just below the peak, the contact (a touch, zero jump) is nearly
    satisfied already, and lowering the raise to zero in adaptive steps,
    projecting at each, moves the costates (and the start, if free) until
    the free trajectory peaks exactly on the limit. Then the arc: its jump
    ``pi`` (``mu`` at the entry) is free going forward, so it is chosen for
    an arc of a sampled length, and the arc ends where ``mu`` reaches zero.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    c : int
        The limit that is broken.
    peak : float
        How far it is broken.
    tp : float
        Time of the peak.
    rng : int | Generator | None, default None
        Generator of the random draws, or its seed.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], list[Arc]]
        The start, the costates and the arcs.
    """
    span = tf - self.t0
    i_off = self._offsets[c]
    base = self.params.copy()
    o0 = float(peak) * (1 - 1e-4)
    arcs = sorted([*arcs, (c, tp, tp + 1e-07 * span, 0.0)], key=lambda a: a[1])
    j = next(i for i, a in enumerate(arcs) if a[0] == c and a[1] == tp)
    s, ds = 0.0, 0.05
    x_s, lam_s, arcs_s = x0, lam0, arcs
    try:
        for _ in range(self.birth_steps):
            self._out_of_time()
            f = min(s + ds, 1.0) if s > 0 else 0.0
            self.params = base.copy()
            self.params[i_off] = base[i_off] + (1 - f) * o0
            try:
                x_t, lam_t, arcs_t, _ = self._project(x_s, lam_s, arcs_s, tf, touch={j})
            except RejectedError:
                if s == 0.0 or ds < 1e-5:
                    raise
                ds /= 2
                continue
            x_s, lam_s, arcs_s = x_t, lam_t, arcs_t
            if f >= 1.0:
                break
            s = f if f > 0 else 1e-12
            ds = min(ds * 1.5, 0.5)
        else:
            raise RejectedError("birth too slow", f"offset fraction {s:.3f}")
    finally:
        self.params = base
    rng = np.random.default_rng(rng)          # a Generator passes through
    target = rng.uniform(*self.arc_fraction) * span
    pi = self._jump_for_length(x_s, lam_s, arcs_s, tf, j, target)
    cc, t_in, _, _ = arcs_s[j]
    arcs_s[j] = (cc, t_in, t_in + 1e-6 * span, pi)
    arcs_s, _ = self._settle_exits(x_s, lam_s, arcs_s, tf)
    return x_s, lam_s, arcs_s


def jump_for_length(
    self: "ExtremalGenerator",
    x: NDArray[np.float64],
    lam: NDArray[np.float64],
    arcs: Sequence[Arc],
    tf: float,
    j: int,
    target: float,
) -> float:
    """The jump ``pi`` of arc ``j`` that makes it last about ``target``, by bisection.

    Parameters
    ----------
    x : NDArray[np.float64]
        The start.
    lam : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    j : int
        Index of the arc.
    target : float
        The length wanted.

    Returns
    -------
    float
        The jump.
    """
    span = tf - self.t0
    c, t_in, _, _ = arcs[j]

    def length(pi: float) -> float | None:
        trial = list(arcs)
        trial[j] = (c, t_in, t_in + 1e-6 * span, pi)
        try:
            out, settled = self._settle_exits(x, lam, trial, tf)
        except FAILURES:
            return None
        if j not in settled:
            return None                     # the arc cannot be ridden that long
        t_out = out[j][2]
        return float((tf - t_in) if np.isnan(t_out) else t_out - t_in)

    scale = max(1e-12, float(np.max(np.abs(lam))))
    lo, hi = 0.0, 1e-3 * scale
    ell = length(hi)
    for _ in range(60):
        if ell is None or target <= ell:
            break
        lo, hi = hi, 2 * hi
        ell = length(hi)
    if ell is None:
        hi = lo if lo > 0 else hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lm = length(mid)
        if lm is None or lm > target:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-6 * hi:
            break
    return lo if lo > 0 else hi


def truncated(
    self: "ExtremalGenerator",
    x0: NDArray[np.float64],
    lam0: NDArray[np.float64],
    arcs: Sequence[Arc],
    err: float,
    t_violation: float,
    why: str = "",
) -> Extremal:
    """The valid extremal ``(lam0, arcs)`` ended just before its first violation.

    Nothing before ``t_violation`` changes, so its junction conditions still
    hold; an arc still ridden there stays open at the new end.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    err : float
        The junction conditions' residual.
    t_violation : float
        Time of the first violation.
    why : str, default ''
        What was violated, for the record.

    Returns
    -------
    Extremal
        The extremal.
    """
    span = t_violation - self.t0
    if span <= 1e-6:
        raise RejectedError("violated at the start")
    tf = t_violation - 1e-6 * span
    kept = []
    for c, t_in, t_out, pi in arcs:
        if t_in >= tf:
            continue
        kept.append((c, t_in, np.nan if np.isnan(t_out) or t_out >= tf else t_out, pi))
    if not self.free_time:
        raise RejectedError("cannot truncate", "the final time is fixed")
    ext = self._finish(x0, lam0, kept, tf, err)
    ext.truncated = why or True
    return ext


def finish(
    self: "ExtremalGenerator",
    x0: NDArray[np.float64],
    lam0: NDArray[np.float64],
    arcs: Sequence[Arc],
    tf: float,
    err: float,
) -> Extremal:
    """Assemble the extremal and check it.

    Parameters
    ----------
    x0 : NDArray[np.float64]
        The start.
    lam0 : NDArray[np.float64]
        The initial costates.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    tf : float
        The final time.
    err : float
        The junction conditions' residual.

    Returns
    -------
    Extremal
        The extremal, with its checks.
    """
    n = self.kernels.N_STATES
    shoot, order = self._shooting(x0, arcs)
    v = self._pack(shoot, order, lam0, arcs, tf)
    _, _, segs = shoot._evaluate(v, jac=False, record=True)
    zf = segs[-1][-1].z
    cost = running_cost(r for *_, r in segs)
    entries = tuple((kind, int(c)) for kind, c in shoot.entries)
    values = tuple((arcs[i][1], arcs[i][2], arcs[i][3]) for i in order)
    ext = Extremal(x0=x0.copy(), lam0=np.asarray(lam0, float).copy(), t0=self.t0, tf=tf,
                   xf=zf[:n].copy(), lamf=zf[n:].copy(), arcs=entries, values=values,
                   cost=cost, junction_residual=err)
    checks = ext.checks = self.check(ext)
    if checks.multiplier_min < -1e-8 or checks.bound_violation > 1e-8:
        raise RejectedError("multiplier or bound", str(checks))
    return ext
