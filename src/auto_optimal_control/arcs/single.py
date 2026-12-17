"""Single shooting: the extremal as one propagation from the initial costates."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs import evaluations, minpack, newton, unknowns
from auto_optimal_control.arcs.evaluations import check_deadline
from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import (
    MAX_NFEV,
    Integrator,
    Observer,
    ShootingError,
    SolveScope,
    SwitchOptions,
    UnpackedArc,
)
from auto_optimal_control.arcs.structure import NO_ARCS
from auto_optimal_control.arcs.unknowns import chains_of, looser_stm_rtol, unknown_layout
from auto_optimal_control.kernels.kernel_types import (
    ArcFailure,
    FreePropagationSuccess,
    PropagationFailureReason,
    PropagationSuccess,
)

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.kernels.closed_form import IntegratorChains
    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.kernels.sampled import Trajectory


class SingleShooting:
    """The single-shooting system of one problem at fixed parameters.

    Parameters
    ----------
    kernels : Kernels
        From :func:`~auto_optimal_control.build.build_kernels`.
    params : sequence of float
        The runtime parameters, in the order of ``kernels.param_names``.
    x0 : sequence of float, optional
        The fixed initial state. Defaults to the problem's. Entries for free
        initial states are ignored; they are unknowns.
    method, rtol, atol, max_switches, terminate, n_interior
        Passed to ``Kernels.propagate``. With ``terminate``, unknowns whose
        extremal violates one of those path constraints raise
        :class:`ShootingError`.
    """

    def __init__(
        self,
        kernels: "Kernels",
        params: ArrayLike = (),
        *,
        x0: ArrayLike | None = None,
        method: "MethodName" = "DOP853",
        rtol: float = 1e-12,
        atol: float = 1e-12,
        max_switches: int = 10000,
        terminate: bool = False,
        n_interior: int = 4,
    ) -> None:
        self.kernels = kernels
        self.failures: dict[str, int] = {}     # failed evaluations by class (ShootingError.failure)
        u = unknown_layout(kernels, params, x0)
        self.params, self.t0, self.fixed_tf, self.x0 = u.params, u.t0, u.fixed_tf, u.x0
        self.x0_given, self.free_states, self.n_free = u.x0_given, u.free_states, len(u.free_states)
        #: The unknowns before any arc's (all of them here: a single shooting is a
        #: multi-arc one with no arcs).
        self.n_unknowns = self.n_base = u.n_unknowns
        self.residual_rows, self._start_columns, self._transversality = u.rows, u.zcols, u.transversality
        self.options = Integrator(rtol=rtol, atol=atol, method=method)
        self.switches = SwitchOptions(max_switches=max_switches, terminate=terminate, n_interior=n_interior)

    #: Rule R105 (Lemma SE): a state transition matrix that cannot be integrated to its
    #: tolerance (steps below round-off) is taken again at a looser one
    #: (:data:`TANGENCY_STM_RTOLS`); :attr:`relaxed_jacobians` counts the retries.
    tangency_jacobians = True
    #: No arcs: the whole motion is one free arc.
    structure = NO_ARCS
    relaxed_jacobians = 0
    # Tolerance of the state transition matrix, when it may be looser than the state's
    # (None: the same). Steps fall by half or more, but a Jacobian this rough cannot bring
    # the residual below about this level times the unknowns' size.
    jacobian_rtol: float | None = None
    #: Rule R75: riding arcs' STMs from FNI's decoupled tangent propagator at this
    #: tolerance (None: the variational equations integrated with the state).
    tangent_rtol: float | None = None
    max_nfev = MAX_NFEV
    # Use the tangential rows even with some control at its bound. In minimum time some control
    # nearly always is; one that stays there across the junction does not stop the arrival
    # being tangential. A control that has to jump does, and the solve then fails or is rejected.
    tangent_junctions = False
    # Residuals apart from the Jacobians. MINPACK asks for far more of the first, and without
    # the matrix they cost a small fraction as much. But their steps are longer, and each
    # saturation corner carries the error of its step, so they reach only about 1e-9.
    fast_residuals = False
    #: How :func:`solve_chord` treats its Jacobian between fresh evaluations: ``None``
    #: keeps it (the chord method), ``"broyden"`` updates it after each accepted step.
    chord_updates: str | None = None
    #: Rule R63 (Lemma AC 5): a fresh Newton step from the start that contracts by more
    #: than this ends the chord at once (None: never). Its backtracking could not pass.
    theta_abort: float | None = None
    #: Rule R55 (Lemma AC): :func:`solve_chord` judges a step by Newton's natural
    #: monotonicity, the simplified correction ``||J^-1 R(v + dv)||`` against
    #: ``||dv||``, instead of the residual's norm, which is not invariant under a
    #: rescaling of the equations and can grow by up to ``cond(J)`` times the contraction.
    natural_monotonicity = False
    #: Called with each point :meth:`residual_jacobian` evaluates and its residual (None:
    #: nothing), to watch a root finder's iterates.
    observer: Observer | None = None

    # The shared functions above, as methods.
    pack = unknowns.pack
    unpack = unknowns.unpack
    with_params = unknowns.with_params
    solve = minpack.solve_root
    solve_chord = newton.solve_chord
    solve_newton = newton.solve_newton
    solve_line_newton = newton.solve_line_newton
    multistart = minpack.multistart
    count_failure = evaluations.count_failure
    safe_evaluation = evaluations.safe_evaluation
    try_evaluation = evaluations.try_evaluation
    safe_residual = evaluations.safe_residual
    chord_result = evaluations.chord_result
    failed_start = evaluations.failed_start

    def __repr__(self) -> str:
        return (f"<SingleShooting {self.kernels.module.__name__}: {self.n_unknowns} unknowns, "
                f"params={self.params.tolist()}>")

    # -- unknowns -----------------------------------------------------------

    def pack_arcs(
        self, base: ArrayLike, arc_values: Sequence[ArrayLike],
    ) -> NDArray[np.float64]:
        """``v`` from the base unknowns: there are no arcs (as for
        :meth:`MultiArcShooting.pack_arcs` with none).

        Parameters
        ----------
        base : ArrayLike
            The unknowns.
        arc_values : Sequence[ArrayLike]
            The arcs' values: none.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        if len(arc_values):
            raise ValueError("a single shooting has no arcs to take values for")
        return np.asarray(base, dtype=float).reshape(-1)[:self.n_base].copy()

    def unpack_arcs(self, v: ArrayLike) -> list[UnpackedArc]:
        """No arcs: an empty list (as :meth:`MultiArcShooting.unpack_arcs`).

        Parameters
        ----------
        v : ArrayLike
            The unknowns.

        Returns
        -------
        list[UnpackedArc]
            An empty list.
        """
        return []

    # -- the system ---------------------------------------------------------

    def propagate(
        self, z0: NDArray[np.float64], tf: float, stm: bool,
    ) -> PropagationSuccess | FreePropagationSuccess:
        """The motion from ``z0`` at ``t0`` to ``tf``.

        Parameters
        ----------
        z0 : NDArray[np.float64]
            Initial states and costates.
        tf : float
            The final time.
        stm : bool
            Compute the state transition matrix too.

        Returns
        -------
        PropagationSuccess | FreePropagationSuccess
            The propagation.

        Raises
        ------
        ShootingError
            If it fails, or ``tf`` is not after ``t0``.
        """
        check_deadline()
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        chains = self.closed_chains()
        if chains is not None:
            # Rule R23 (Lemma T): the whole trajectory is one free arc of integrator
            # chains, so its flow and STM are the closed form, not an integration.
            return chains.propagate(self.t0, z0, tf, self.params, stm=stm)
        # A bound on the work: coincident saturation corners can otherwise never finish.
        o, s = self.options, self.switches
        stm_rtol = self.jacobian_rtol if stm else None
        while True:
            r = self.kernels.propagate(self.t0, z0, tf, self.params, stm=stm, stm_rtol=stm_rtol,
                                       max_nfev=self.max_nfev, method=o.method, rtol=o.rtol, atol=o.atol,
                                       max_switches=s.max_switches, terminate=s.terminate,
                                       n_interior=s.n_interior, constraint_events=s.constraint_events)
            # Rule R105 (Lemma SE): past a tangency guard (a shadow's edge) the variational
            # equation's coefficient grows as |t - t_g|^(-1/2), integrable but out of reach
            # of a tight tolerance in steps above round-off, while the state's flow is
            # smooth. The residual stays exact; only its Jacobian is taken more roughly.
            # Only where the problem has guards of its own (its dynamics' kinks): the
            # clipped laws' corners have bounded derivatives, and the lemma says nothing there.
            looser = (looser_stm_rtol(stm_rtol, o.rtol)
                      if stm and self.tangency_jacobians and self.kernels.system.problem.kinks else None)
            if not (isinstance(r, ArcFailure) and r.reason is PropagationFailureReason.STEP_TOO_SMALL
                    and looser is not None):
                break
            stm_rtol = looser
            self.relaxed_jacobians += 1
            if SolveScope.sink is not None:     # the solve's diagnostics, by class
                SolveScope.sink["stm_relaxed"] = SolveScope.sink.get("stm_relaxed", 0) + 1
        if isinstance(r, ArcFailure):
            if r.reason is PropagationFailureReason.CONSTRAINT_VIOLATED:
                raise ShootingError(f"path constraint violated at t = {r.t}", "violated")
            raise ShootingError(f"propagation failed with status {int(r.reason)}", "free_failed")
        return r

    def closed_chains(self) -> "IntegratorChains | None":
        """R23's closed form for this single arc, or None: off, not certified, or the
        integration must stop at a violation (``terminate``)."""
        if "_chains" not in self.__dict__:
            self._chains = (chains_of(self.kernels)
                            if MultiArcShooting.closed_free_default
                            and not self.switches.terminate else None)
        return self._chains

    def residual(self, v: ArrayLike) -> NDArray[np.float64]:
        """The residual ``R(v)``.

        Parameters
        ----------
        v : ArrayLike
            The unknowns.

        Returns
        -------
        NDArray[np.float64]
            The residual.

        Raises
        ------
        ShootingError
            If the propagation fails.
        """
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self.propagate(z0, tf, stm=False).z
        return self.kernels.residual(z0, zf, nu, tf, self.params)[self.residual_rows]

    def residual_jacobian(self, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(R(v), dR/dv)``, with the exact Jacobian.

        Parameters
        ----------
        v : ArrayLike
            The unknowns.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            The residual and its Jacobian.

        Raises
        ------
        ShootingError
            If the propagation fails.
        """
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        r = self.propagate(z0, tf, stm=True)
        zf = r.z
        res = k.residual(z0, zf, nu, tf, self.params)[self.residual_rows]
        jac = k.residual_jacobian(z0, zf, nu, tf, self.params)
        r_z0, r_zf = jac.z0[self.residual_rows], jac.zf[self.residual_rows]
        phi = r.stm
        assert phi is not None, "propagated with stm=True"
        cols = [(r_z0 + r_zf @ phi)[:, self._start_columns], jac.nu[self.residual_rows]]
        if k.FREE_FINAL_TIME:
            cols.append((jac.tf[self.residual_rows] + r_zf @ r.dz_dt1)[:, None])
        if self.observer is not None:
            self.observer(np.asarray(v, dtype=float), res)
        return res, np.hstack(cols)

    __call__ = residual_jacobian

    def parameter_jacobian(
        self, v: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(R(v), dR/dv, dR/dp)``, both derivatives exact.

        The parameters' columns come from the generated sensitivities
        (``Psi' = A Psi + dF/dp``, with the switches' saltation in ``dS/dp``), the boundary
        kernel's ``dR/dp``, and the symbolic start (``dx0/dp``, ``dt0/dp``) and fixed final
        time (``dtf/dp``). No difference.

        Parameters
        ----------
        v : ArrayLike
            The unknowns.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
            The residual and its two Jacobians.
        """
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        check_deadline()
        o, s = self.options, self.switches
        r = k.propagate(self.t0, z0, tf, self.params, stm=True, param_sensitivity=True,
                        max_nfev=self.max_nfev, method=o.method, rtol=o.rtol, atol=o.atol,
                        max_switches=s.max_switches, terminate=s.terminate, n_interior=s.n_interior,
                        constraint_events=s.constraint_events)
        if isinstance(r, ArcFailure):
            raise ShootingError(f"propagation failed with status {int(r.reason)}", "free_failed")
        zf, phi, psi = r.z, np.asarray(r.stm), np.asarray(r.dz_dp)
        res = k.residual(z0, zf, nu, tf, self.params)[self.residual_rows]
        jb = k.residual_jacobian(z0, zf, nu, tf, self.params)
        r_z0, r_zf = jb.z0[self.residual_rows], jb.zf[self.residual_rows]
        cols = [(r_z0 + r_zf @ phi)[:, self._start_columns], jb.nu[self.residual_rows]]
        if k.FREE_FINAL_TIME:
            cols.append((jb.tf[self.residual_rows] + r_zf @ r.dz_dt1)[:, None])
        jac = np.hstack(cols)
        n = k.N_STATES
        dx0, dt0, dtf = k.start_gradients(self.params)
        dz0 = np.zeros((2 * n, len(self.params)))
        fixed = np.setdiff1d(np.arange(n), self.free_states)
        if not self.x0_given:               # a given start does not move with them
            dz0[fixed] = dx0[fixed]
        # The flow from (t0, z0) to tf: z0 and both ends move with the parameters.
        f0 = np.asarray(k.rhs(self.t0, z0, self.params), dtype=float)
        dzf = phi @ dz0 + psi - np.outer(phi @ f0, dt0)
        if not k.FREE_FINAL_TIME:
            dzf += np.outer(np.asarray(r.dz_dt1, dtype=float), dtf)
        r_p = jb.p[self.residual_rows] + r_z0 @ dz0 + r_zf @ dzf
        return res, jac, r_p

    def guess_multipliers(
        self, lam0: ArrayLike, tf: float | None = None, x0_free: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Least-squares ``nu`` for a costate guess.

        The transversality residuals are linear in ``nu``. This propagates the
        guess and fits ``nu`` to them, so only ``lam0`` (and ``tf``) need
        guessing. It returns ``pack(lam0, nu, tf, x0_free)``.

        Parameters
        ----------
        lam0 : ArrayLike
            Initial costates.
        tf : float | None, default None
            The final time, when it is free.
        x0_free : ArrayLike | None, default None
            The free initial states.

        Returns
        -------
        NDArray[np.float64]
            The unknowns.
        """
        k = self.kernels
        v = self.pack(lam0, None, tf, x0_free)
        if k.N_MULTIPLIERS == 0:
            return v
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self.propagate(z0, tf, stm=False).z
        res = k.residual(z0, zf, nu, tf, self.params)[self._transversality]
        a = k.residual_jacobian(z0, zf, nu, tf, self.params).nu[self._transversality]
        nu = np.linalg.lstsq(a, -res, rcond=None)[0]
        return self.pack(lam0, nu, None if self.fixed_tf is not None else tf, x0_free)

    # -- solving ------------------------------------------------------------

    def max_violation(self, v: NDArray[np.float64]) -> float:
        """The largest violation of a path constraint.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.

        Returns
        -------
        float
            Its value.
        """
        if not self.kernels.N_CONSTRAINTS:
            return 0.0
        return float(np.max(self.constraint_violation(v)))

    def constraint_violation(self, v: NDArray[np.float64], n_points: int = 2001) -> NDArray[np.float64]:
        """Per path constraint, the largest ``max(0, g)`` along the extremal at ``v``.

        Samples the dense output at ``n_points`` times, plus the midpoints of
        the intervals on which a constraint is violated, between its crossings.

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.
        n_points : int, default 2001
            Number of samples.

        Returns
        -------
        NDArray[np.float64]
            One value per path constraint.
        """
        k = self.kernels
        if not k.N_CONSTRAINTS:
            return np.zeros(0)
        x0, lam0, _, tf = self.unpack(v)
        o, s = self.options, self.switches
        tr = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params, n_points=n_points,
                          method=o.method, rtol=o.rtol, atol=o.atol, max_switches=s.max_switches,
                          n_interior=s.n_interior, constraint_events=s.constraint_events)
        ts = np.concatenate([[self.t0], tr.constraint_times, [tf]])
        mids = 0.5 * (ts[:-1] + ts[1:])
        extra = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params, t_eval=mids,
                             method=o.method, rtol=o.rtol, atol=o.atol, max_switches=s.max_switches,
                             n_interior=s.n_interior, constraint_events=s.constraint_events,
                             ).g if len(mids) else np.zeros((0, 1))
        g = np.vstack([tr.g, extra])
        return np.maximum(g.max(axis=0), 0.0)

    def trajectory(
        self, v: NDArray[np.float64], n_points: int | None = None, *,
        rtol: float | None = None, atol: float | None = None,
    ) -> "Trajectory":
        """The extremal at ``v``, sampled; see ``Kernels.trajectory``.

        It integrates with this shooting's options (method, tolerances, switch handling)
        unless ``rtol`` or ``atol`` say otherwise: at the kernels' looser defaults a
        bang-bang extremal whose switching function nearly grazes zero gained a switch and
        missed its target (a minimum-fuel orbit raise, by 0.018 in ``p``).

        Parameters
        ----------
        v : NDArray[np.float64]
            The unknowns.
        n_points : int | None, default None
            Number of samples (default: 201).
        rtol : float | None, default None
            Relative tolerance (default: the shooting's).
        atol : float | None, default None
            Absolute tolerance (default: the shooting's).

        Returns
        -------
        Trajectory
            The samples.
        """
        n_points = 201 if n_points is None else n_points
        x0, lam0, _, tf = self.unpack(v)
        o, s = self.options, self.switches
        return self.kernels.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params,
                                       n_points=n_points, method=o.method,
                                       rtol=o.rtol if rtol is None else rtol,
                                       atol=o.atol if atol is None else atol,
                                       max_switches=s.max_switches, terminate=s.terminate,
                                       n_interior=s.n_interior, constraint_events=s.constraint_events)
