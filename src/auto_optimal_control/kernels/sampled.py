"""What an extremal's propagation gives: its samples and its running cost."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from fast_numerical_integration.integrators import solve_hybrid
from fast_numerical_integration.results import DenseSolveSuccess
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.kernels.kernel_types import AnyPropagation, ArcFailure

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.kernels.library import Kernels


@dataclass(frozen=True, eq=False)
class Trajectory:
    """An extremal sampled by :meth:`Kernels.trajectory`: ``t``, ``z`` (len, NZ), ``u``
    (len, NU), ``H`` (len,), ``g`` (len, NC), the switches and the constraint events
    (times and indices) and ``status`` (-4 if it stopped at a violation)."""

    t: NDArray[np.float64]
    z: NDArray[np.float64]
    u: NDArray[np.float64]
    H: NDArray[np.float64]
    g: NDArray[np.float64]
    switch_times: NDArray[np.float64]
    switch_index: NDArray[np.intp]
    constraint_times: NDArray[np.float64]
    constraint_index: NDArray[np.intp]
    status: int


def running_cost(records: Iterable[AnyPropagation]) -> float:
    """The running cost summed over propagations made with ``cost=True``.

    Parameters
    ----------
    records : Iterable[AnyPropagation]
        The propagations.

    Returns
    -------
    float
        The cost.

    Raises
    ------
    ValueError
        If a propagation failed or was made without ``cost=True``.
    """
    total = 0.0
    for r in records:
        if isinstance(r, ArcFailure):
            raise ValueError(f"a failed propagation carries no running cost ({r.reason.name})")
        cost = r.cost
        if cost is None:
            raise ValueError("a propagation made without cost=True carries no running cost")
        total += cost
    return total


def trajectory(
    self: "Kernels",
    t0: float,
    z0: ArrayLike,
    t1: float,
    params: ArrayLike | None = None,
    *,
    t_eval: ArrayLike | None = None,
    n_points: int = 201,
    arc: NDArray[np.int32] | None = None,
    method: "MethodName" = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_switches: int = 10000,
    terminate: bool = False,
    n_interior: int = 4,
    constraint_events: bool = True,
    frozen: Sequence[int] = (),
) -> Trajectory:
    """The extremal from ``z0``, sampled: states, costates, controls, ``H`` and ``g``.

    Integrates like :meth:`propagate`, as one FNI hybrid integration (``solve_hybrid`` on
    :class:`ArcDynamics`, with each mode function a guard whose reset map flips the arc),
    then samples the piecewise dense output.

    Parameters
    ----------
    t0 : float
        Start time.
    z0 : ArrayLike
        States and costates at the start.
    t1 : float
        End time.
    params : ArrayLike | None, default None
        Parameter values.
    t_eval : ArrayLike | None, default None
        Times to sample at (default: evenly spaced).
    n_points : int, default 201
        Number of evenly spaced samples.
    arc : NDArray[np.int32] | None, default None
        Flags of the first arc (default: from ``z0``).
    method : MethodName, default 'DOP853'
        Integration method.
    rtol : float, default 1e-10
        Relative tolerance.
    atol : float, default 1e-12
        Absolute tolerance.
    max_switches : int, default 10000
        The most switches followed.
    terminate : bool, default False
        Stop at the first violation, and sample only the times reached.
    n_interior : int, default 4
        Points within each step where the modes are tested.
    constraint_events : bool, default True
        Record the constraints' events.
    frozen : Sequence[int], default ()
        Modes whose flags are held.

    Returns
    -------
    Trajectory
        The samples and events.
    """
    mod = self.module
    nsw, nm = mod.N_SWITCHING, mod.N_MODES
    held = {int(k) for k in frozen}
    p = None if params is None else np.asarray(params, dtype=float)
    z = np.asarray(z0, dtype=float)
    modes: NDArray[np.intc] = mod.initial_arc(t0, z, p) if arc is None else np.array(arc, dtype=np.intc)
    nc = mod.N_CONSTRAINTS if constraint_events else 0
    if not constraint_events:
        modes[nsw:] = 0
    stop = np.zeros(mod.N_CONSTRAINTS, dtype=bool)
    if nc:
        stop[:] = mod._stop_mask(terminate)[:mod.N_CONSTRAINTS]
    dynamics = mod.ArcDynamics(p, modes if nm else None)
    violated = []

    rates = [mod.ConstraintRate(c, p, modes) for c in range(nc)]
    kinks = [mod.Kink(i, p, modes, True, 0.0) for i in range(mod.N_KINKS)]
    unchanged = []                   # resets that left the arc as it was

    def flip(k: int, t: float, y: NDArray[np.float64]) -> NDArray[np.float64] | None:
        # As the compiled reset map: a flag follows the sign of its mode
        # function's rate at the crossing, and a tangential zero flips it.
        # A saturation kink only restarts the step.
        if k >= nsw + nc:
            return y
        if k in held:
            unchanged.append((t, k))
            return y
        a = dynamics.arc
        flag = 1 - a[k]
        if k < nsw:
            # As for constraints: the side S moves to (upper where it falls).
            st, sz, _ = mod.switching_gradient(t, y[:mod.N_Z], p)
            rate = st[k] + sz[k] @ mod.rhs_arc(t, y[:mod.N_Z], p, a)
            flag = 1 if rate < 0 else 0 if rate > 0 else flag
            if flag == a[k]:
                unchanged.append((t, k))
                return y
        if k >= nsw:
            rate = mod.constraint_rate(t, y[:mod.N_Z], p, a)[k - nsw]
            flag = 1 if rate > 0 else 0 if rate < 0 else flag
            if flag == 1 and stop[k - nsw]:
                violated.append((t, k))
                return None
        a[k] = flag
        dynamics.arc = a
        for r in rates + kinks:
            r.arc = a
        return y

    status = 0
    if any(stop[c] and modes[nsw + c] for c in range(mod.N_CONSTRAINTS)):
        t_end, sol = t0, None
        status = mod.STATUS_VIOLATED
    else:
        detection = ({"event_detection": "interior", "n_interior": int(n_interior)}
                     if (nc or nsw) and n_interior else {})
        events = ([mod.Switching(k, p, True, 0.0) for k in range(nsw)]
                  + [mod.Constraint(c, p, True, 0.0) for c in range(nc)]
                  + kinks + rates)
        # Constraint events report g, the mode function is -g: same zeros.
        # The rate events (peaks and troughs of g) only split steps.
        # Kinks come before them so the guards' indices stay contiguous.
        sol = solve_hybrid(dynamics, (t0, t1), z, events, flip if events else None,
                           method=method, dense_output=True, rtol=rtol, atol=atol,
                           max_resets=max_switches, **detection)
        t_end = sol.t[-1]
        fni_status = int(sol.stop) if isinstance(sol, DenseSolveSuccess) else int(sol.reason)
        status = mod.STATUS_VIOLATED if violated else fni_status
    if t_eval is None:
        t_eval = np.linspace(t0, t_end, n_points)
    t_eval = np.asarray(t_eval, dtype=float)
    if sol is None:
        t_eval = np.array([t0])
        z_mat = z[None, :].copy()
    elif isinstance(sol, DenseSolveSuccess):
        lo, hi = sorted((t0, t_end))
        t_eval = t_eval[(t_eval >= lo) & (t_eval <= hi)]
        z_mat = sol.sol(t_eval).T.reshape(len(t_eval), mod.N_Z)
    else:                            # a failed integration has no interpolant: its steps
        t_eval = np.asarray(sol.t, dtype=float)
        z_mat = np.asarray(sol.y, dtype=float).T.reshape(len(t_eval), mod.N_Z)
    u = mod.control_batch(t_eval, z_mat, p).reshape(len(t_eval), mod.N_CONTROLS)
    ham = mod.hamiltonian_batch(t_eval, z_mat, p)
    g_mat = mod.constraint_batch(t_eval, z_mat, p).reshape(len(t_eval), mod.N_CONSTRAINTS)
    times = np.zeros(0) if sol is None else np.asarray(sol.resets.t, dtype=float)
    index = (np.zeros(0, dtype=np.intp) if sol is None
             else np.asarray(sol.resets.events, dtype=np.intp))
    keep = (index < nsw + nc) & ~np.array(   # drop the kinks and the no-op resets
        [(ti, ki) in unchanged for ti, ki in zip(times, index, strict=True)], dtype=bool).reshape(-1)
    times, index = times[keep], index[keep]
    if violated:                     # a stopping reset is not recorded by FNI
        times = np.append(times, violated[0][0])
        index = np.append(index, violated[0][1])
    sw = index < nsw
    c_times, c_index = times[~sw], index[~sw] - nsw
    return Trajectory(t=t_eval, z=z_mat, u=u, H=ham, g=g_mat, switch_times=times[sw],
                      switch_index=index[sw], constraint_times=c_times,
                      constraint_index=c_index, status=int(status))
