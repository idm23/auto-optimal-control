"""Extremals grown from an entry onto a limit, backward to the start and forward to the end."""

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.backward.records import FAILURES, Extremal, RejectedError
from auto_optimal_control.kernels.kernel_types import ArcFailure

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.generation import ExtremalGenerator


def generate_anchored(
    self: "ExtremalGenerator",
    c: int,
    z: NDArray[np.float64],
    before: float,
    after: float,
    rng: "int | Generator | None" = None,
    start: Mapping[int, float] | None = None,
) -> Extremal:
    """An extremal through an entry onto limit ``c`` at ``z = (x, lam)`` (anchored first).

    From the anchor the free equations integrate backward for ``before``,
    which gives the start (cut short at the latest broken limit, so the
    start is wherever the motion can begin), and the arc and the rest of
    the motion run forward for ``after``, its jump chosen for an arc of a
    length drawn from :attr:`arc_fraction`. The entry is exact by
    construction, so the saturated controls and the out-of-reach peaks that
    stop :meth:`generate` do not arise there; later limits are handled as
    there. Requires a free final time. ``start`` maps state indices to
    values the motion must start on (for instance zero rates and
    accelerations, for a start at rest); the anchor moves to meet them.

    Parameters
    ----------
    c : int
        Index of the limit.
    z : NDArray[np.float64]
        States and costates.
    before : float
        How long before the entry the motion starts.
    after : float
        How long the motion lasts after the entry.
    rng : int | Generator | None, default None
        Generator of the random draws, or its seed.
    start : Mapping[int, float] | None, default None
        Values of the start's fixed states, by index.

    Returns
    -------
    Extremal
        The extremal.

    Raises
    ------
    RejectedError
        If the draw gives no valid extremal.
    """
    if not self.free_time:
        raise NotImplementedError("anchored generation needs a free final time")
    self._rng = np.random.default_rng(rng)
    self._deadline = (time.perf_counter() + self.max_seconds if self.max_seconds
                      else np.inf)
    try:
        return self._generate_anchored(c, z, before, after, start)
    except FAILURES as exc:      # an integration that fails or runs past max_nfev
        raise RejectedError("propagation failed", str(exc)) from exc


def anchored_on_level(
    self: "ExtremalGenerator", c: int, z: NDArray[np.float64], before: float, after: float,
    start: Mapping[int, float] | None = None,
) -> Extremal:
    """:func:`generate_anchored`, letting a failed integration raise as it is.

    Parameters
    ----------
    c : int
        Index of the limit.
    z : NDArray[np.float64]
        States and costates.
    before : float
        How long before the entry the motion starts.
    after : float
        How long the motion lasts after the entry.
    start : Mapping[int, float] | None, default None
        Values of the start's fixed states, by index.

    Returns
    -------
    Extremal
        The extremal.

    Raises
    ------
    RejectedError
        If the draw gives no valid extremal.
    """
    k, p, n = self.kernels, self.params, self.kernels.N_STATES
    za = self.anchor(c, z)
    if start:
        za = self._start_at(c, za, before, start)
        if self._curvature(c, self.t0, za) >= 0:
            raise RejectedError("anchor not reached from inside")
    t_a = self.t0 + float(before)
    # Backward to the start. Events are not used: integrating backward a limit is
    # crossed the other way. Instead the stretch is sampled, and the motion starts
    # just after the last point where a limit is broken.
    eps = 1e-7 * before
    r = k.propagate(t_a, za, t_a - eps, p, constraint_events=False,
                    rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
    rb = k.propagate(t_a - eps, r.z, self.t0, p, constraint_events=False,
                     rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
    if isinstance(rb, ArcFailure):
        raise RejectedError("propagation failed", f"status {int(rb.reason)}")
    ts = np.linspace(self.t0, t_a - eps, 400)
    tr = k.trajectory(self.t0, rb.z, t_a - eps, p, t_eval=ts, constraint_events=False,
                      rtol=self.options.rtol, atol=self.options.atol)
    tol_g = 1e-9 * np.maximum(1.0, np.abs(tr.g).max(axis=0))
    broken = np.flatnonzero((tr.g > tol_g).any(axis=1))
    t_start = self.t0
    if len(broken):
        lo, hi = float(ts[broken[-1]]), float(ts[min(broken[-1] + 1, len(ts) - 1)])
        for _ in range(50):                      # the last crossing, by bisection
            mid = 0.5 * (lo + hi)
            zm = k.propagate(t_a - eps, r.z, mid, p, constraint_events=False,
                             rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev).z
            if (k.constraint(mid, zm, p) > tol_g).any():
                lo = mid
            else:
                hi = mid
        t_start = hi + 1e-3 * (t_a - hi)
        if start:
            raise RejectedError("violated before the anchor", "the start is fixed")
        if t_a - t_start < 1e-3 * before:
            raise RejectedError("violated just before the anchor")
        rb = k.propagate(t_a - eps, r.z, t_start, p, constraint_events=False,
                         rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
    # Shift time so the motion starts at t0 (the problem does not depend on time).
    shift = t_start - self.t0
    x0, lam0 = rb.z[:n], rb.z[n:]
    t_in = t_a - shift
    tf = t_in + float(after)
    arcs = [(c, t_in, np.nan, 0.0)]
    span = tf - self.t0
    target = self._rng.uniform(*self.arc_fraction) * span
    pi = self._jump_for_length(x0, lam0, arcs, tf, 0, min(target, 0.9 * (tf - t_in)))
    arcs, _ = self._settle_exits(x0, lam0, [(c, t_in, t_in + 1e-6 * span, pi)], tf)
    # An arc that cannot be ridden at all leaves a touch: the anchor is a peak of g
    # at the limit, so the free motion through it is an extremal without the arc.
    arcs = [a for a in arcs if np.isnan(a[2]) or a[2] - a[1] > 1e-8 * span]
    ext = self._grow(x0, lam0, arcs, tf)
    # The anchored arc, if it survived the rest of the motion (later limits can close it).
    kept = [val for (kind, cc), val in zip([a for a in ext.arcs if a[0] == "enter"], ext.values, strict=True)
            if cc == c and abs(val[0] - t_in) < 1e-6 * span]
    ext.anchored = k.CONSTRAINT_NAMES[c] if kept else None
    return ext
