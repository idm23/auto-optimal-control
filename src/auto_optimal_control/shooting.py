"""Single shooting on the compiled kernels: residuals, exact Jacobians, and a solver.

This module is an optional layer over :class:`~auto_optimal_control.build.Kernels`.
The rest of the package does not depend on it. The forward map,
``Kernels.propagate``, stays the primitive: give it initial costates and it
returns the extremal. :class:`SingleShooting` wraps that map as a square
nonlinear system ``R(v) = 0``.

Any root finder or sampler can drive it. :meth:`SingleShooting.residual` and
:meth:`SingleShooting.residual_jacobian` need only NumPy, and
:meth:`SingleShooting.solve` adds SciPy's MINPACK. Install SciPy with the
``shooting`` extra: ``pip install auto-optimal-control[shooting]``.

The unknowns ``v`` are, in order:

- the free components of the initial state;
- the initial costates ``lam0``;
- the terminal multipliers ``nu``;
- ``t_f``, if the final time is free.

The fixed initial states are eliminated, so their residual rows are dropped
and the system stays square. The Jacobian is exact. It chains the generated
boundary-condition Jacobians with the STM that ``propagate`` integrates,
switching jumps included, and with ``dz/dt_f`` when the final time is free.

Path constraints enter in two ways. A penalty weight is a runtime parameter,
so :func:`parameter_continuation` can raise it from solve to solve. And
``terminate`` makes any propagation that violates a constraint fail with
:class:`ShootingError`, which :meth:`SingleShooting.solve` reports to the
root finder as a large residual.

:class:`MultiArcShooting` solves for exact constrained and singular extremals
instead: given the sequence of boundary arcs, touch points and singular arcs,
its unknowns add the junction times and the costate-jump multipliers, and its
Jacobian chains the STM across the arcs. :meth:`MultiArcShooting.from_penalty`
seeds it from a penalty solution, :meth:`MultiArcShooting.from_smoothed` from
a smoothed problem, given the structure.
:mod:`auto_optimal_control.homotopy` finds the structure itself.
"""

from dataclasses import dataclass

import time
from pathlib import Path

import numpy as np


MAX_NFEV = 1000000                 # right-hand-side evaluations per propagation




_CHAINS = {}


def _chains_of(kernels):
    """The closed-form free arcs of ``kernels``' problem, or ``None`` where its
    certificate fails (cached per kernels)."""
    key = id(kernels)
    if key not in _CHAINS:
        from .closed_form import IntegratorChains
        system = getattr(kernels, "system", None)
        chains = IntegratorChains.certify(system)[0] if system is not None else None
        if chains is not None:
            path = getattr(kernels, "path", None)
            chains.use_compiled(Path(path).parent.parent if path is not None else None)
        _CHAINS[key] = (kernels, chains)
    return _CHAINS[key][1]


class ShootingError(FloatingPointError):
    """The extremal could not be propagated from these unknowns.

    ``failure`` names the class of failure, for the solver's diagnostics:
    ``"negative_width"`` (an arc's exit before its entry), ``"riding_failed"``
    (a boundary arc's riding could not be integrated, as past the edge of the
    holdable set), ``"free_failed"``, ``"singular_failed"``, ``"bad_final_time"``,
    ``"violated"`` or ``"other"``."""

    def __init__(self, message="", failure="other"):
        super().__init__(message)
        self.failure = failure


class EdgeReached(ShootingError):
    """A boundary arc's riding stopped being feasible at ``t_edge`` in ``[ta, tb]``:
    past it no admissible control holds the limits (the edge of the holdable set)."""

    def __init__(self, message, t_edge, ta, tb):
        super().__init__(message, "riding_failed")
        self.t_edge, self.ta, self.tb = t_edge, ta, tb


def sample_segment(dynamics, ta, tb, za, m, sampler=None, **options):
    """``(t, z)``: the flow of ``dynamics`` from ``(ta, za)`` sampled at ``m`` times from
    ``ta`` to ``tb`` (either direction). A segment narrower than ``m`` distinct floats (two
    junctions at one instant, to rounding) is sampled at its two ends, and at zero
    width it is the one point: an integrator takes only strictly monotone times.
    ``sampler(t_eval)``, if given, integrates in place of FNI's ``solve_ivp``."""
    te = np.linspace(ta, tb, m)
    steps = np.diff(te)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        if ta == tb:
            return np.array([float(ta)]), np.asarray(za, dtype=float)[None, :].copy()
        te = np.array([ta, tb], dtype=float)
    if sampler is not None:
        return sampler(te)
    from fast_numerical_integration.integrators import solve_ivp

    sol = solve_ivp(dynamics, (ta, tb), za, t_eval=te, **options)
    return sol.t, sol.y.T


@dataclass
class ShootingSolution:
    """The result of :meth:`SingleShooting.solve`.

    ``success`` means the residual norm reached the requested tolerance. A
    nonzero residual can still be a converged *local* solve; MINPACK's own
    report is in ``result``. ``max_violation`` is the largest ``max(0, g)``
    over the path constraints along the solution (0 without constraints);
    a penalized solution violates its limits slightly.
    """

    v: np.ndarray
    x0: np.ndarray
    lam0: np.ndarray
    nu: np.ndarray
    t0: float
    tf: float
    residual_norm: float
    success: bool
    nfev: int
    result: object = None
    max_violation: float = 0.0

    @property
    def z0(self):
        return np.concatenate([self.x0, self.lam0])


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

    def __init__(self, kernels, params=(), *, x0=None, method="DOP853", rtol=1e-12, atol=1e-12,
                 max_switches=10000, terminate=False, n_interior=4):
        self.kernels = k = kernels
        self.failures = {}                 # failed evaluations by class (ShootingError.failure)
        self.params = np.asarray(params, dtype=float).reshape(-1)
        if len(self.params) != k.N_PARAMS:
            raise ValueError(f"expected {k.N_PARAMS} parameters {k.param_names}, "
                             f"got {len(self.params)}")
        problem = k.system.problem
        values = dict(zip(k.system.params, self.params))
        # A solve builds hundreds of these, and subs is slow even on a constant.
        at = lambda e: float(e) if e.is_number else float(e.subs(values))
        self.t0 = at(problem.initial_time)
        self.fixed_tf = None if k.FREE_FINAL_TIME else at(problem.final_time)

        self._x0_given = x0 is not None
        n = k.N_STATES
        default = k.initial_state(self.params)
        self.free_states = np.flatnonzero(np.isnan(default))
        x = default if x0 is None else np.asarray(x0, dtype=float).reshape(-1).copy()
        if x.shape != (n,):
            raise ValueError(f"x0 must have {n} entries")
        x[self.free_states] = 0.0
        if np.isnan(x).any():
            raise ValueError("x0 is NaN at a fixed initial state")
        self.x0 = x
        self.options = dict(method=method, rtol=rtol, atol=atol, max_switches=max_switches,
                            terminate=terminate, n_interior=n_interior)

        self.n_free = len(self.free_states)
        self.n_unknowns = self.n_free + n + k.N_MULTIPLIERS + int(k.FREE_FINAL_TIME)
        # Residual rows kept: lambda_i(t0) = 0 for free initial states, then
        # every terminal row (constraints, transversality, H(tf)).
        self._rows = np.concatenate([self.free_states, np.arange(n, k.N_RESIDUALS)])
        # Columns of the z0 derivative that are unknowns.
        self._zcols = np.concatenate([self.free_states, np.arange(n, 2 * n)])
        n_terminal = len(k.system.boundary.terminal)
        self._transversality = slice(n + n_terminal, 2 * n + n_terminal)

    # Tolerance of the state transition matrix, when it may be looser than the state's
    # (None: the same). Steps fall by half or more, but a Jacobian this rough cannot bring
    # the residual below about this level times the unknowns' size.
    jacobian_rtol = None
    #: Rule R75: riding arcs' STMs from FNI's decoupled tangent propagator at this
    #: tolerance (None: the variational equations integrated with the state).
    tangent_rtol = None
    max_nfev = MAX_NFEV
    # Use the tangential rows even with some control at its bound. In minimum time some control
    # nearly always is; one that stays there across the junction does not stop the arrival
    # being tangential. A control that has to jump does, and the solve then fails or is rejected.
    tangent_junctions = False
    # Residuals apart from the Jacobians. MINPACK asks for far more of the first, and without
    # the matrix they cost a small fraction as much. But their steps are longer, and each
    # saturation corner carries the error of its step, so they reach only about 1e-9.
    fast_residuals = False

    def __repr__(self):
        return (f"<SingleShooting {self.kernels.module.__name__}: {self.n_unknowns} unknowns, "
                f"params={self.params.tolist()}>")

    # -- unknowns -----------------------------------------------------------

    def pack(self, lam0, nu=None, tf=None, x0_free=None):
        """Assemble ``v``. ``nu`` defaults to zeros; ``tf`` is required iff it is free."""
        k = self.kernels
        lam0 = np.asarray(lam0, dtype=float).reshape(-1)
        if lam0.shape != (k.N_STATES,):
            raise ValueError(f"lam0 must have {k.N_STATES} entries")
        nu = np.zeros(k.N_MULTIPLIERS) if nu is None else np.asarray(nu, dtype=float).reshape(-1)
        if nu.shape != (k.N_MULTIPLIERS,):
            raise ValueError(f"nu must have {k.N_MULTIPLIERS} entries")
        xf = np.zeros(self.n_free) if x0_free is None else np.asarray(x0_free, float).reshape(-1)
        if xf.shape != (self.n_free,):
            raise ValueError(f"x0_free must have {self.n_free} entries")
        parts = [xf, lam0, nu]
        if k.FREE_FINAL_TIME:
            if tf is None:
                raise ValueError("the final time is free: pass a guess for tf")
            parts.append([float(tf)])
        elif tf is not None:
            raise ValueError("the final time is fixed by the problem")
        return np.concatenate(parts)

    def unpack(self, v):
        """``(x0, lam0, nu, tf)`` from ``v``; ``x0`` is the full initial state."""
        k = self.kernels
        v = np.asarray(v, dtype=float).reshape(-1)
        if v.shape != (self.n_unknowns,):
            raise ValueError(f"v must have {self.n_unknowns} entries")
        m, n = self.n_free, k.N_STATES
        x0 = self.x0.copy()
        x0[self.free_states] = v[:m]
        lam0 = v[m:m + n]
        nu = v[m + n:m + n + k.N_MULTIPLIERS]
        tf = v[m + n + k.N_MULTIPLIERS] if k.FREE_FINAL_TIME else self.fixed_tf
        return x0, lam0, nu, float(tf)

    # -- the system ---------------------------------------------------------

    def _propagate(self, z0, tf, stm):
        self._check_deadline()
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        chains = self._closed_chains()
        if chains is not None:
            # Rule R23 (Lemma T): the whole trajectory is one free arc of integrator
            # chains, so its flow and STM are the closed form, not an integration.
            return chains.propagate(self.t0, z0, tf, self.params, stm=stm)
        # A bound on the work: coincident saturation corners can otherwise never finish.
        tolerance = {"stm_rtol": self.jacobian_rtol} if stm else {}
        r = self.kernels.propagate(self.t0, z0, tf, self.params, stm=stm, **tolerance,
                                   max_nfev=self.max_nfev, **self.options)
        if r["status"] == self.kernels.STATUS_VIOLATED:
            raise ShootingError(f"path constraint violated at t = {r['t']}", "violated")
        if r["status"] != 0:
            raise ShootingError(f"propagation failed with status {r['status']}", "free_failed")
        return r

    def _closed_chains(self):
        """R23's closed form for this single arc, or None: off, not certified, or the
        integration must stop at a violation (``terminate``)."""
        if "_chains" not in self.__dict__:
            self._chains = (_chains_of(self.kernels)
                            if MultiArcShooting.closed_free_default
                            and not self.options.get("terminate") else None)
        return self._chains

    def residual(self, v):
        """``R(v)``. Raises :class:`ShootingError` if propagation fails."""
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self._propagate(z0, tf, stm=False)["z"]
        return self.kernels.residual(z0, zf, nu, tf, self.params)[self._rows]

    def residual_jacobian(self, v):
        """``(R(v), dR/dv)``, with the exact Jacobian."""
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        r = self._propagate(z0, tf, stm=True)
        zf = r["z"]
        R = k.residual(z0, zf, nu, tf, self.params)[self._rows]
        J = k.residual_jacobian(z0, zf, nu, tf, self.params)
        Rz0, Rzf = J["z0"][self._rows], J["zf"][self._rows]
        cols = [(Rz0 + Rzf @ r["stm"])[:, self._zcols], J["nu"][self._rows]]
        if k.FREE_FINAL_TIME:
            cols.append((J["tf"][self._rows] + Rzf @ r["dz_dt1"])[:, None])
        return R, np.hstack(cols)

    __call__ = residual_jacobian

    def with_params(self, params):
        """A copy at other parameters, with what they set computed again: the initial
        time, a fixed final time and the fixed initial state (unless it was given)."""
        import copy
        out = copy.copy(self)
        k = self.kernels
        out.params = np.asarray(params, dtype=float).reshape(-1)
        problem = k.system.problem
        values = dict(zip(k.system.params, out.params))
        at = lambda e: float(e) if e.is_number else float(e.subs(values))   # noqa: E731
        out.t0 = at(problem.initial_time)
        out.fixed_tf = None if k.FREE_FINAL_TIME else at(problem.final_time)
        if not self._x0_given:
            x = k.initial_state(out.params)
            x[self.free_states] = 0.0
            out.x0 = x
        return out

    def parameter_jacobian(self, v):
        """``(R(v), dR/dv, dR/dp)``, both derivatives exact: the parameters' columns from
        the generated sensitivities (``Psi' = A Psi + dF/dp``, with the switches'
        saltation in ``dS/dp``), the boundary kernel's ``dR/dp``, and the symbolic start
        (``dx0/dp``, ``dt0/dp``) and fixed final time (``dtf/dp``). No difference."""
        k = self.kernels
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        if not tf > self.t0:
            raise ShootingError(f"final time {tf} is not after the initial time {self.t0}",
                                "bad_final_time")
        self._check_deadline()
        r = k.propagate(self.t0, z0, tf, self.params, stm=True, param_sensitivity=True,
                        max_nfev=self.max_nfev, **self.options)
        if r["status"] != 0:
            raise ShootingError(f"propagation failed with status {r['status']}", "free_failed")
        zf, Phi, Psi = r["z"], np.asarray(r["stm"]), np.asarray(r["dz_dp"])
        R = k.residual(z0, zf, nu, tf, self.params)[self._rows]
        Jb = k.residual_jacobian(z0, zf, nu, tf, self.params)
        Rz0, Rzf = Jb["z0"][self._rows], Jb["zf"][self._rows]
        cols = [(Rz0 + Rzf @ Phi)[:, self._zcols], Jb["nu"][self._rows]]
        if k.FREE_FINAL_TIME:
            cols.append((Jb["tf"][self._rows] + Rzf @ r["dz_dt1"])[:, None])
        J = np.hstack(cols)
        n = k.N_STATES
        dx0, dt0, dtf = k.start_gradients(self.params)
        dz0 = np.zeros((2 * n, len(self.params)))
        fixed = np.setdiff1d(np.arange(n), self.free_states)
        if not self._x0_given:               # a given start does not move with them
            dz0[fixed] = dx0[fixed]
        # The flow from (t0, z0) to tf: z0 and both ends move with the parameters.
        F0 = np.asarray(k.rhs(self.t0, z0, self.params), dtype=float)
        dzf = Phi @ dz0 + Psi - np.outer(Phi @ F0, dt0)
        if not k.FREE_FINAL_TIME:
            dzf += np.outer(np.asarray(r["dz_dt1"], dtype=float), dtf)
        Rp = Jb["p"][self._rows] + Rz0 @ dz0 + Rzf @ dzf
        return R, J, Rp

    def guess_multipliers(self, lam0, tf=None, x0_free=None):
        """Least-squares ``nu`` for a costate guess.

        The transversality residuals are linear in ``nu``. This propagates the
        guess and fits ``nu`` to them, so only ``lam0`` (and ``tf``) need
        guessing. It returns ``pack(lam0, nu, tf, x0_free)``.
        """
        k = self.kernels
        v = self.pack(lam0, None, tf, x0_free)
        if k.N_MULTIPLIERS == 0:
            return v
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        zf = self._propagate(z0, tf, stm=False)["z"]
        R = k.residual(z0, zf, nu, tf, self.params)[self._transversality]
        A = k.residual_jacobian(z0, zf, nu, tf, self.params)["nu"][self._transversality]
        nu = np.linalg.lstsq(A, -R, rcond=None)[0]
        return self.pack(lam0, nu, None if self.fixed_tf is not None else tf, x0_free)

    # -- solving ------------------------------------------------------------

    #: A dict that every instance's failed evaluations are also counted in (the
    #: solver sets it for the length of a solve; see ``Homotopy.diagnostics``).
    sink = None

    #: A ``time.perf_counter()`` value past which every propagation fails at once
    #: (``"deadline"``), so that a solve over its budget stops inside a root-finder or a
    #: continuation, not only between them (the solver sets it for the length of a
    #: solve from ``Homotopy.solve_seconds``).
    deadline = None

    @staticmethod
    def _check_deadline():
        if SingleShooting.deadline is not None and time.perf_counter() > SingleShooting.deadline:
            raise ShootingError("past the solve's deadline", "deadline")

    def _failed(self, exc):
        """Count a failed evaluation by its class (see :class:`ShootingError`)."""
        failure = getattr(exc, "failure", "other")
        self.failures[failure] = self.failures.get(failure, 0) + 1
        if SingleShooting.sink is not None:
            SingleShooting.sink[failure] = SingleShooting.sink.get(failure, 0) + 1

    def _safe(self, v):
        try:
            return self.residual_jacobian(v)
        except (ShootingError, RuntimeError, ValueError) as exc:
            self._failed(exc)
            # A large residual makes MINPACK step back without stopping it.
            m = len(v)
            return np.full(m, 1e6), np.eye(m)

    def _try(self, v):
        """``(R, J)`` at ``v``, or ``None`` where the propagation fails.

        For Newton-type iterations of our own. :meth:`_safe`'s stand-in (a large
        residual with the identity for its Jacobian) steers MINPACK back, but read as
        a Jacobian it gives the step ``-R``: every unknown, the junction times among
        them, moved by ``1e6``."""
        try:
            return self.residual_jacobian(v)
        except (ShootingError, RuntimeError, ValueError) as exc:
            self._failed(exc)
            return None

    def _safe_residual(self, v):
        try:
            return self.residual(v)
        except (ShootingError, RuntimeError, ValueError) as exc:
            self._failed(exc)
            return np.full(len(v), 1e6)

    def solve(self, guess, method="hybr", tol=1e-10, options=None):
        """Solve ``R(v) = 0`` from ``guess`` with ``scipy.optimize.root``.

        ``method`` is ``"hybr"`` (Powell hybrid, the default) or ``"lm"``
        (Levenberg-Marquardt), and both use the exact Jacobian. Unknowns whose
        propagation fails are reported to the solver as a large residual,
        so a poor guess fails the solve without raising. ``success`` means
        ``||R|| < tol``.
        """
        try:
            from scipy.optimize import root
        except ImportError as exc:      # pragma: no cover
            raise ImportError("SingleShooting.solve needs SciPy: "
                              "pip install auto-optimal-control[shooting]") from exc
        if options is None:
            options = {"xtol": 1e-13} if method == "hybr" else {"xtol": 1e-14, "ftol": 1e-14}
        if self.fast_residuals:
            sol = root(self._safe_residual, np.asarray(guess, dtype=float),
                       jac=lambda v: self._safe(v)[1], method=method, options=options)
            err = float(np.linalg.norm(self._safe_residual(sol.x)))
        else:
            sol = root(self._safe, np.asarray(guess, dtype=float), jac=True, method=method,
                       options=options)
            err = float(np.linalg.norm(self._safe(sol.x)[0]))
        x0, lam0, nu, tf = self.unpack(sol.x)
        violation = 0.0
        if err < tol:
            try:
                violation = self._max_violation(sol.x)
            except (ShootingError, RuntimeError, ValueError):
                err = violation = float("inf")      # the solution does not propagate again
        return ShootingSolution(v=sol.x, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=err < tol,
                                nfev=int(getattr(sol, "nfev", 0)), result=sol,
                                max_violation=violation)

    #: How :meth:`solve_chord` treats its Jacobian between fresh evaluations: ``None``
    #: keeps it (the chord method), ``"broyden"`` updates it after each accepted step.
    chord_updates = None
    #: Rule R63 (Lemma AC 5): a fresh Newton step from the start that contracts by more
    #: than this ends the chord at once (None: never). Its backtracking could not pass.
    theta_abort = None
    #: Rule R55 (Lemma AC): :meth:`solve_chord` judges a step by Newton's natural
    #: monotonicity, the simplified correction ``||J^-1 R(v + dv)||`` against
    #: ``||dv||``, instead of the residual's norm, which is not invariant under a
    #: rescaling of the equations and can grow by up to ``cond(J)`` times the contraction.
    natural_monotonicity = False

    def solve_chord(self, guess, tol=1e-10, max_iterations=12, contraction=0.5,
                    reject_theta=None, jacobian=None):
        """Newton with one Jacobian reused while the residual falls by ``contraction``.

        On a path with a good predictor a step needs one Jacobian and a few
        residuals, and a hopeless one stops after a fresh Jacobian fails to
        contract, where a quasi-Newton iteration would use its whole budget.
        Returns a ``ShootingSolution`` (``max_violation`` is not computed).

        The solution carries ``contraction``: Newton's first contraction from the guess,
        ``theta = ||J^-1 R(v1)|| / ||J^-1 R(v0)||`` with the Jacobian at the guess (the
        affine-covariant estimate of half the Kantorovich quantity ``omega ||dv0||``;
        Deuflhard 2004, sec. 2.1). With ``reject_theta``, a first step that contracts
        less than that (or does not propagate) ends the iteration at the guess, with
        ``too_far`` set: a continuation reads this as a step too long for Newton.

        Rule R61 (Lemma AC, carried Jacobian): ``jacobian``, a Jacobian from a nearby
        point (the last solve of a path), starts the chord in place of a fresh one; the
        tests that refresh a chord's Jacobian (a contraction above 1/4, or none) refresh
        it. Not with ``reject_theta``, whose test needs Newton's own contraction. The
        solution carries ``jacobian``, the last Jacobian factored."""
        from scipy.linalg import lu_factor, lu_solve
        v = np.asarray(guess, dtype=float).copy()
        nfev = 1
        fresh = True
        if (jacobian is not None and reject_theta is None
                and np.shape(jacobian) == (len(v), len(v))):
            try:
                R = self.residual(v)
            except (ShootingError, RuntimeError, ValueError) as exc:
                self._failed(exc)
                return self._failed_start(v, nfev)
            J, fresh = jacobian, False
        else:
            start = self._try(v)
            if start is None:
                return self._failed_start(v, nfev)
            R, J = start
        err = float(np.linalg.norm(R))
        lu = None if not np.isfinite(err) else lu_factor(J)
        theta, first = None, True
        for _ in range(max_iterations):
            if err < tol or lu is None:
                break
            dv = lu_solve(lu, -R)
            if not np.all(np.isfinite(dv)):
                break
            Rt = self._safe_residual(v + dv)
            nfev += 1
            trial = float(np.linalg.norm(Rt))
            if first:
                first = False
                size = float(np.linalg.norm(dv))
                if np.isfinite(trial) and trial < tol:
                    # Converged in one step: the corrections are at the integration's
                    # noise, where their ratio says nothing; the residuals' ratio is a
                    # bound on theta's order.
                    theta = trial / err
                elif np.isfinite(trial) and size > 0:
                    theta = float(np.linalg.norm(lu_solve(lu, -Rt))) / size
                elif size > 0:
                    theta = float("inf")
                if reject_theta is not None and theta is not None and not theta <= reject_theta:
                    sol = self._chord_result(v, err, nfev)
                    sol.contraction, sol.too_far, sol.jacobian = theta, True, J
                    return sol
                if (self.theta_abort is not None and fresh and theta is not None
                        and not theta <= self.theta_abort):
                    # Rule R63 (Lemma AC 5): no damping the chord tries (down to 1/16) can
                    # pass its monotonicity test at this contraction: the solve ends here.
                    sol = self._chord_result(v, err, nfev)
                    sol.contraction, sol.too_far, sol.jacobian = theta, False, J
                    sol.hopeless = True
                    return sol
            ratio = self._natural_ratio(lu, Rt, dv) if self.natural_monotonicity else None
            if np.isfinite(trial) and (trial < tol or (
                    ratio < contraction if self.natural_monotonicity
                    else trial < contraction * err)):
                if (self.natural_monotonicity and trial >= tol and ratio > 0.25
                        and not self.chord_updates):
                    # Lemma AC (3): the chord contracts linearly, by about the ratio, so
                    # above 1/4 it would not reach the tolerance in its iterations: a
                    # fresh Jacobian at the accepted point, for Newton's quadratic rate.
                    fresh_RJ = self._try(v + dv)
                    nfev += 1
                    if fresh_RJ is None:
                        break
                    v, fresh = v + dv, True
                    R, J = fresh_RJ
                    err = float(np.linalg.norm(R))
                    lu = lu_factor(J)
                    continue
                if self.chord_updates == "broyden":
                    # Broyden's update: the secant condition J dv = dR at the cost of one
                    # rank-one correction and a small LU, where a fresh Jacobian costs a
                    # sensitivity integration (most of it on boundary arcs).
                    J = J + np.outer((Rt - R) - J @ dv, dv) / float(dv @ dv)
                    lu = lu_factor(J)
                v, R, err, fresh = v + dv, Rt, trial, False
                continue
            if fresh:
                # Backtrack along the fresh Newton direction before giving up.
                step, moved = 0.5, False
                for _ in range(4):
                    Rt = self._safe_residual(v + step * dv)
                    nfev += 1
                    trial = float(np.linalg.norm(Rt))
                    # Deuflhard's restricted monotonicity test, in the natural norm with
                    # R55 (the simplified correction against the full Newton correction)
                    if np.isfinite(trial) and (
                            self._natural_ratio(lu, Rt, dv) < 1 - 0.25 * step
                            if self.natural_monotonicity else trial < (1 - 0.25 * step) * err):
                        v, R, err, moved = v + step * dv, Rt, trial, True
                        break
                    step *= 0.5
                if not moved:
                    break
                fresh_RJ = self._try(v)
                nfev += 1
                if fresh_RJ is None:
                    break
                R, J = fresh_RJ
                lu = lu_factor(J)
                continue
            fresh_RJ = self._try(v)
            nfev += 1
            if fresh_RJ is None:
                break
            R, J = fresh_RJ
            lu, fresh = lu_factor(J), True
        sol = self._chord_result(v, err, nfev, tol)
        sol.contraction, sol.too_far, sol.jacobian = theta, False, J
        return sol

    @staticmethod
    def _natural_ratio(lu, R, dv):
        """``||J^-1 R|| / ||dv||`` with ``J`` factored in ``lu`` (Lemma AC): the simplified
        Newton correction at a trial point against the correction that led there."""
        from scipy.linalg import lu_solve
        bar = lu_solve(lu, -R)
        size = float(np.linalg.norm(dv))
        if not (np.all(np.isfinite(bar)) and size > 0):
            return float("inf")
        return float(np.linalg.norm(bar)) / size

    def _chord_result(self, v, err, nfev, tol=0.0):
        """:meth:`solve_chord`'s result at ``v`` (``max_violation`` is not computed)."""
        x0, lam0, nu, tf = self.unpack(v)
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=err < tol, nfev=nfev, result=None,
                                max_violation=0.0)

    def _failed_start(self, v, nfev):
        """The result of an iteration whose starting point cannot be propagated. Its
        residual is :meth:`_safe`'s stand-in, as before."""
        x0, lam0, nu, tf = self.unpack(v)
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=float(np.linalg.norm(np.full(len(v), 1e6))), success=False, nfev=nfev, result=None,
                                max_violation=0.0)

    def solve_newton(self, guess, tol=1e-10, max_iterations=5, polish=1):
        """Newton's method with a fresh Jacobian at every step, for a guess already
        close to a solution (a path solution handed to the exact problem).

        Every residual is the one evaluated with the Jacobian, the same one MINPACK
        judges convergence by: the residual alone is integrated without the
        sensitivities and can sit a little above it. A step counts only if it lowers
        ``||R||``; the iteration stops at the first that does not. Once below ``tol``,
        ``polish`` more steps are taken (convergence is quadratic there), so the answer
        is as tight as the integration allows rather than just inside ``tol``. Returns
        a ``ShootingSolution`` (``max_violation`` is not computed)."""
        v = np.asarray(guess, dtype=float).copy()
        nfev = 1
        start = self._try(v)
        if start is None:
            return self._failed_start(v, nfev)
        R, J = start
        err = float(np.linalg.norm(R))
        extra = polish
        for _ in range(max_iterations + polish):
            if not np.isfinite(err):
                break
            if err < tol:
                if extra <= 0:
                    break
                extra -= 1
            try:
                dv = np.linalg.solve(J, -R)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dv)):
                break
            trial_RJ = self._try(v + dv)
            nfev += 1
            if trial_RJ is None:
                break
            Rt, Jt = trial_RJ
            trial = float(np.linalg.norm(Rt))
            if not (np.isfinite(trial) and trial < err):
                break
            v, R, J, err = v + dv, Rt, Jt, trial
        x0, lam0, nu, tf = self.unpack(v)
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=bool(err < tol), nfev=nfev,
                                result=None, max_violation=0.0)

    def solve_line_newton(self, guess, tol=1e-10, max_iterations=12, max_halvings=8):
        """Newton's method with a fresh Jacobian at every accepted iterate and a
        backtracking line search on the residual alone (Armijo's test on ``||R||``).

        The Newton direction descends ``||R||^2`` wherever the Jacobian is nonsingular,
        so halving it finds a decrease unless the model is wrong at every length (the
        guess is outside Newton's radius in the direction itself). A trial that fails to
        propagate counts as no decrease. The Jacobian is evaluated only where a step is
        taken, and convergence is judged by the residual evaluated with it, as MINPACK
        judges. Returns a ``ShootingSolution`` (``max_violation`` is not computed)."""
        v = np.asarray(guess, dtype=float).copy()
        nfev = 1
        start = self._try(v)
        if start is None:
            return self._failed_start(v, nfev)
        R, J = start
        err = float(np.linalg.norm(R))
        for _ in range(max_iterations):
            if not np.isfinite(err) or err < tol:
                break
            try:
                dv = np.linalg.lstsq(J, -R, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dv)):
                break
            lam, moved = 1.0, False
            for _ in range(max_halvings):
                nfev += 1
                try:
                    trial = float(np.linalg.norm(self.residual(v + lam * dv)))
                except (ShootingError, RuntimeError, ValueError, FloatingPointError):
                    trial = np.inf
                if np.isfinite(trial) and trial < (1.0 - 1e-4 * lam) * err:
                    moved = True
                    break
                lam *= 0.5
            if not moved:
                break
            step = self._try(v + lam * dv)
            nfev += 1
            if step is None:
                break
            v = v + lam * dv
            R, J = step
            err = float(np.linalg.norm(R))
        x0, lam0, nu, tf = self.unpack(v)
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=bool(err < tol), nfev=nfev,
                                result=None, max_violation=0.0)

    def multistart(self, sample, n_tries=50, seed=0, deadline=None, **solve_options):
        """Solve from random guesses ``sample(rng) -> v`` until one succeeds.

        ``seed`` is an int or a ``numpy.random.Generator`` (to continue one
        stream across calls). Returns ``(solution, tries)``. The solution is
        the first success, or else the smallest residual found. A ``sample`` that raises
        :class:`ShootingError` (for example in :meth:`guess_multipliers`)
        skips that draw. No draw starts after ``deadline`` (a
        ``time.perf_counter()`` value), when one is given.
        """
        rng = np.random.default_rng(seed)
        best, tries = None, 0
        for tries in range(1, n_tries + 1):
            if deadline is not None and tries > 1 and time.perf_counter() > deadline:
                tries -= 1
                break
            try:
                guess = sample(rng)
            except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
            sol = self.solve(guess, **solve_options)
            if best is None or sol.residual_norm < best.residual_norm:
                best = sol
            if sol.success:
                break
        return best, tries

    def _max_violation(self, v):
        if not self.kernels.N_CONSTRAINTS:
            return 0.0
        return float(np.max(self.constraint_violation(v)))

    def constraint_violation(self, v, n_points=2001):
        """Per path constraint, the largest ``max(0, g)`` along the extremal at ``v``.

        Samples the dense output at ``n_points`` times, plus the midpoints of
        the intervals on which a constraint is violated, between its crossings.
        """
        k = self.kernels
        if not k.N_CONSTRAINTS:
            return np.zeros(0)
        x0, lam0, _, tf = self.unpack(v)
        opts = {key: val for key, val in self.options.items() if key != "terminate"}
        tr = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params,
                          n_points=n_points, **opts)
        ts = np.concatenate([[self.t0], tr["constraint_times"], [tf]])
        mids = 0.5 * (ts[:-1] + ts[1:])
        extra = k.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params,
                             t_eval=mids, **opts)["g"] if len(mids) else np.zeros((0, 1))
        g = np.vstack([tr["g"], extra])
        return np.maximum(g.max(axis=0), 0.0)

    def trajectory(self, v, **kwargs):
        """The extremal at ``v``, sampled; see ``Kernels.trajectory``. It integrates with
        this shooting's options (method, tolerances, switch handling) unless ``kwargs``
        say otherwise: at the kernels' looser defaults a bang-bang extremal whose
        switching function nearly grazes zero gained a switch and missed its target
        (a minimum-fuel orbit raise, by 0.018 in ``p``)."""
        x0, lam0, _, tf = self.unpack(v)
        return self.kernels.trajectory(self.t0, np.concatenate([x0, lam0]), tf, self.params,
                                       **{**self.options, **kwargs})


class MultiArcShooting(SingleShooting):
    """Exact extremals with constrained and singular arcs: shooting over a fixed sequence of arcs.

    ``arcs`` lists the special arcs and junctions in time order. Free arcs,
    where no limit is active and every control follows its law, lie between
    them and at both ends. Each entry is one of:

    - ``("boundary", c)``: the extremal rides path constraint ``c`` (``g = 0``),
      for a constraint of order 1 to 3. Unknowns: the entry and exit times
      and the jump multipliers ``pi`` (one per order). Conditions:
      ``N = (g, ..., g^(q-1)) = 0`` at the entry, and ``H`` continuous at both
      junctions. The costates jump by ``-dN/dx^T pi`` at the entry and are
      continuous at the exit (indirect adjoining, Bryson, Denham & Dreyfus
      1963; Maurer 1977).
    - ``("start", c)``: the start is on order-1 limit ``c`` and the motion
      rides it from ``t0``; give an ``("exit", c)`` later, unless it is ridden
      to the end. Unknown: the exit time. There is no entry or jump.
    - ``("touch", c)``: an isolated contact with a constraint of order 2
      or more. Unknowns: the contact time and the jump ``nu`` (``lambda+ =
      lambda- - nu dg/dx``). Conditions: ``g = g' = 0`` there. ``nu >= 0`` is
      necessary for optimality; see :meth:`diagnostics`. With a smooth
      control law an odd-order constraint of order 3 or more has no boundary
      arcs, only touch points (Jacobson, Lele & Speyer 1971).
    - ``("singular", u, before, after)``: switching function ``S`` of the
      bang-bang control ``u`` vanishes on an interval, an order-1 singular
      arc (kernels from ``derive(problem, singular=True)``). ``before`` and
      ``after`` are ``"lower"`` or ``"upper"``: the bound ``u`` holds on the
      free arcs on either side. Unknowns: the entry and exit times.
      Conditions: ``S = S' = 0`` at the entry. The singular control keeps
      them at zero along the arc, and ``H`` is continuous at both junctions
      because ``S = 0`` there, so the exit time is fixed by the conditions
      downstream.
    - ``("singular", u, before, after, "joined")``: a singular arc that
      starts where the boundary arc just before it ends, with no free arc
      between (riding a limit, then singular). Unknown: the exit time.
      Conditions: ``S = S' = 0`` at the junction, which replace the
      boundary arc's ``H`` continuity at its exit (``H`` is linear in ``u``
      and ``S = 0``, so it holds already). ``before`` is still the bound
      held on the last free arc before.
    - ``("switch", u)``: a bang-bang switch of a control that has a
      singular arc. Unknown: the switch time. Condition: ``S = 0`` there.
    - ``("enter", c)`` and ``("exit", c)``: a boundary arc given by its two
      junctions, so that arcs of different limits can overlap or nest:
      ``[("enter", a), ("enter", b), ("exit", a), ("exit", b)]`` rides ``a``,
      then ``a`` and ``b`` together, then ``b``. While several limits are
      ridden the segment follows their set's kernels
      (``derive(problem, simultaneous=...)``; ``kernels.boundary_set``). The
      unknowns are each arc's ``(t_in, t_out, pi)``, in the order the arcs
      are entered. ``("boundary", c)`` is ``("enter", c), ("exit", c)``.

    At the junctions of an order-1 limit, when ``H`` is regular (no
    bang-bang controls) and the free side's controls are strictly inside
    their bounds there, the control and the costates are continuous
    (Jacobson, Lele & Speyer 1971). There ``H`` continuity is replaced by
    conditions with simple roots: ``dg/dt = 0`` just before the entry (the
    arrival is tangential) and ``mu = 0`` at the exit, which gives exact
    junction times where ``H`` continuity converges only linearly.
    ``junctions="hamiltonian"`` keeps ``H`` continuity everywhere.

    ``c`` is a constraint index or name, ``u`` a switching-function index or
    the control's name. ``max_nfev`` caps the right-hand-side evaluations
    of each arc's propagation, so unknowns whose trajectory runs into a
    singularity fail fast (0 for no cap). The unknowns are :class:`SingleShooting`'s,
    followed by each arc's in order. The path constraints are not watched on
    the free arcs (their penalties stay off), so a wrong structure shows up
    as a violation on a free arc, reported by :meth:`diagnostics` and in
    ``max_violation``.

    Bounded controls (:class:`~auto_optimal_control.problem.Box`) are
    supported. On the free arcs they follow their usual law: clipped where
    ``H`` is quadratic in them, bang-bang where it is linear, with the
    switches located (and the STM jumped) as in :class:`SingleShooting`. A
    control with a singular arc in the structure is the exception: on every
    free arc it holds the bound the structure gives it, and its switches are
    the ``"switch"`` entries. Its switching function is not watched there,
    since it touches zero at a singular junction (``S = S' = 0``), where
    event location is ill-conditioned; :meth:`diagnostics` reports whether
    its sign agrees with the bound held.

    On a boundary arc the control is the one that rides the limit, and on a
    singular arc the singular control; either must stay within its bounds,
    and how far it leaves them counts toward ``max_violation`` (see
    :meth:`diagnostics`). Unit-vector control sets are not supported.

    :meth:`from_penalty` builds the structure's initial guess from an
    exterior-penalty solution, and :meth:`from_smoothed` the times of
    singular arcs and switches from a smoothed problem (``eps u^2 / 2``
    added to the running cost) whose control approaches the bang-singular
    one as ``eps`` falls. A bang-bang problem with a path constraint has no
    useful penalty solution: there the penalized optimum rides the limit on
    a singular arc. Smooth it instead, solve that with exact arcs and lower
    ``eps`` by :func:`continuation`. The unknowns of the two problems match,
    so the smoothed ``v`` is a starting point for the bang-bang one.
    """

    _SIZES = {"touch": 2, "singular": 2, "singular_joined": 1, "switch": 1}

    #: Junction rows of order-1 arcs from the limit's rate (Lemma J): ``dg/dt = 0``
    #: under the arriving control at an entry and the departing control at an exit.
    rate_junctions_default = True
    junction_rows_default = "lemma J"
    #: Rule R43: an order-2 arc's junctions take Lemma H2's multiplier rows, simple
    #: roots, in place of H continuity (a double root at a tangential junction).
    order2_rows_default = False
    #: Touch points of order-1 limits, at the edge of the holdable set (Lemma L).
    order1_touches_default = False         # Lemma L: degenerate at the corner (see the note)
    #: Past the edge of the holdable set, continue an exit-bound arc on the free law
    #: (rule R9 of docs/notes/structure_certificates.md).
    past_edge_default = False
    #: A segment whose end comes before its start is integrated backward, so the
    #: residual is smooth across an arc's zero width (rule R10; Lemma E, step 1).
    backward_default = True
    #: Where riding backward fails, continue the negative-width arc on the free law
    #: (rule R10b): continuous, so Newton can step back.
    backward_fallback_default = False      # rule R10b: tried, no gain (see the note)
    #: On a boundary arc ridden at run time, stop the step where the riding's held set
    #: changes (an event per control) rather than step across the kink in the flow.
    #: The flow is continuous there, so the STM carries straight through.
    held_events_default = True
    #: Rule R78 (Lemma HE): test the held-set guards at this many points inside each
    #: step, on the interpolant, as well as at its end. A control that reaches its bound
    #: and leaves it within one step has two roots there, which the ends cancel; the
    #: held set then stays fixed and the flow leaves the riding law. 0: the ends only.
    held_interior = 0
    #: Free arcs of integrator chains in closed form, with an exact STM, where the
    #: problem is certified for it (rule R23, Lemma T; ``closed_form.py``).
    closed_free_default = True

    def __init__(self, kernels, params=(), arcs=(), *, x0=None, method="DOP853", rtol=1e-12,
                 atol=1e-12, max_nfev=200000, junctions="auto", open_end=False, nodes=1,
                 order1_touches=None):
        super().__init__(kernels, params, x0=x0, method=method, rtol=rtol, atol=atol,
                         n_interior=0)
        if order1_touches is None:
            order1_touches = MultiArcShooting.order1_touches_default
        self.nodes = int(nodes)
        if self.nodes < 1:
            raise ValueError("nodes must be at least 1")
        if junctions not in ("auto", "hamiltonian"):
            raise ValueError("junctions must be 'auto' or 'hamiltonian'")
        self.junctions = junctions
        self.rate_junctions = MultiArcShooting.rate_junctions_default
        #: R7's rows (for experiments): "lemma J" (rate rows at the corner, multiplier
        #: rows elsewhere), "corner" (rate rows at the corner, the regular rows or H
        #: continuity elsewhere) or "rate" (rate rows at every order-1 junction).
        self.junction_rows = MultiArcShooting.junction_rows_default
        self.order2_rows = MultiArcShooting.order2_rows_default
        self._find_edges = False
        self.past_edge = MultiArcShooting.past_edge_default
        self.backward_segments = MultiArcShooting.backward_default
        self.backward_fallback = MultiArcShooting.backward_fallback_default
        self.held_events = MultiArcShooting.held_events_default
        self.closed_free = MultiArcShooting.closed_free_default
        self._chains = _chains_of(kernels) if self.closed_free else None
        k = kernels
        self.entries = tuple(arcs)
        self.arcs = []
        self.events = []                 # ("in" | "out" | "touch" | "legacy", arc index)
        open_arcs = {}                   # constraint -> index of its arc entered, not yet left
        self._started = set()            # arcs ridden from t0: no entry, no jump
        sides = {}                       # singular control -> [(before, after)] in order
        for item in arcs:
            kind, c, *rest = item
            if kind == "start":
                # The start is on the limit and the motion rides it from t0 (order 1: the
                # state already satisfies the one condition an entry would impose).
                if rest:
                    raise ValueError("a start entry is ('start', constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                c = int(c)
                if not k.EXACT_ARCS[c] or k.CONSTRAINT_ORDERS[c] != 1:
                    raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: only order-1 "
                                     "limits with exact arcs can be ridden from the start")
                self._started.add(len(self.arcs))
                open_arcs[c] = len(self.arcs)
                self.arcs.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
                continue
            if kind in ("enter", "exit"):
                if rest:
                    raise ValueError(f"an {kind} entry is ({kind!r}, constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                c = int(c)
                if kind == "enter":
                    if c in open_arcs:
                        raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is entered twice without an exit")
                    if not k.EXACT_ARCS[c]:
                        why = k.system.path_constraints[c].unsupported
                        raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
                    open_arcs[c] = len(self.arcs)
                    self.events.append(("in", len(self.arcs)))
                    self.arcs.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
                else:
                    if c not in open_arcs:
                        raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is left without being entered")
                    self.events.append(("out", open_arcs.pop(c)))
                continue
            if kind in ("boundary", "touch"):
                if rest:
                    raise ValueError(f"a {kind} entry is ({kind!r}, constraint)")
                if isinstance(c, str):
                    c = list(k.CONSTRAINT_NAMES).index(c)
                if not k.EXACT_ARCS[c]:
                    why = k.system.path_constraints[c].unsupported
                    raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
                q = k.CONSTRAINT_ORDERS[c]
                if kind == "touch" and q < 2 and not (
                        order1_touches and k.system.problem.control_sets and not k.N_SWITCHING):
                    raise ValueError("touch points are for constraints of order 2 or more "
                                     "(or order 1 with bounded controls and no bang-bang)")
                if kind == "boundary":
                    self.events += [("in", len(self.arcs)), ("out", len(self.arcs))]
                else:
                    self.events.append(("touch", len(self.arcs)))
                self.arcs.append((kind, int(c), q))
            elif kind in ("singular", "switch"):
                c = self._switching_index(c)
                joined = kind == "singular" and len(rest) == 3 and rest[2] == "joined"
                if joined:
                    rest = rest[:2]
                    if not self.arcs or self.arcs[-1][0] != "boundary":
                        raise ValueError("a joined singular arc must follow a boundary arc")
                    kind = "singular_joined"
                if kind == "singular_joined" or kind == "singular":
                    if len(rest) != 2 or any(r not in ("lower", "upper") for r in rest):
                        raise ValueError("a singular entry is ('singular', control, before, "
                                         "after), with before and after 'lower' or 'upper', "
                                         "optionally followed by 'joined'")
                    if not k.SINGULAR_ARCS[c]:
                        why = k.system.singular_unsupported[c]
                        raise ValueError(f"no singular arc for switching function {c}: {why}")
                    sides.setdefault(c, []).append(tuple(int(r == "upper") for r in rest))
                elif rest:
                    raise ValueError("a switch entry is ('switch', control)")
                self.events.append(("legacy", len(self.arcs)))
                self.arcs.append((kind, c, tuple(int(r == "upper") for r in rest)))
            else:
                raise ValueError("arc kind must be 'boundary', 'touch', 'singular', 'switch', "
                                 f"'enter' or 'exit', got {kind!r}")
        if open_arcs and not open_end:
            raise ValueError(f"{[k.CONSTRAINT_NAMES[c] for c in open_arcs]} entered but never left")
        # Arcs still ridden at t_f (open_end): their unknowns are (t_in, pi), with no exit.
        self._open = set(open_arcs.values())
        self._legacy = any(e[0] == "legacy" for e in self.events)
        if self._legacy and self._open:
            raise ValueError("arcs open at the end are not supported with singular arcs")
        # Overlapping: an entry or a touch while another limit is ridden.
        nested, depth = False, 0
        for e in self.events:
            if e[0] != "out" and depth > 0:
                nested = True
            depth += 1 if e[0] == "in" else -1 if e[0] == "out" else 0
        if self._legacy and nested:
            raise ValueError("overlapping boundary arcs are not supported with singular arcs")
        self._nested = nested
        # The bound each control with a singular arc holds on the first free
        # arc: walk back from its first singular arc over its switches.
        self.frozen = {}
        for c, pairs in sides.items():
            flag = pairs[0][0]
            for kind, cc, _ in self.arcs:
                if cc == c and kind in ("singular", "singular_joined"):
                    break
                if cc == c and kind == "switch":
                    flag = 1 - flag
            self.frozen[c] = flag
        flags = dict(self.frozen)
        for kind, c, extra in self.arcs:
            if kind == "switch":
                if c not in flags:
                    raise ValueError(f"switch entries are for controls with a singular arc; "
                                     f"switching function {c} has none")
                flags[c] = 1 - flags[c]
            elif kind in ("singular", "singular_joined"):
                if extra[0] != flags[c]:
                    raise ValueError(f"switching function {c}: a singular arc entered from "
                                     f"{'upper' if extra[0] else 'lower'} follows one at "
                                     f"{'upper' if flags[c] else 'lower'}")
                flags[c] = extra[1]
        self.n_base = self.n_unknowns
        self._arc_slices = []
        off = self.n_base
        for i, (kind, c, q) in enumerate(self.arcs):
            if kind == "boundary" and i in self._started:
                size = 0 if i in self._open else 1   # only the exit, if it has one
            else:
                size = (1 if i in self._open else 2) + q if kind == "boundary" else self._SIZES[kind]
            self._arc_slices.append(slice(off, off + size))
            off += size
        self.n_arcs_end = off
        if self.nodes > 1 and self._legacy:
            raise ValueError("nodes > 1 needs a structure of enter, exit and touch entries")
        # Multiple shooting: each stretch between events is cut into `nodes` pieces at
        # fixed fractions of it, so a node moves with the events and cannot cross one.
        self.n_nodes = (self.nodes - 1) * (len(self.events) + 1)
        off += self.n_nodes * 2 * k.N_STATES
        self.n_unknowns = off
        self._filling = None             # a list while with_nodes reads a forward sweep
        self.options = dict(method=method, rtol=rtol, atol=atol)
        self.max_nfev = int(max_nfev)
        #: A cap of its own on a boundary arc's right-hand-side evaluations (None: as
        #: ``max_nfev``). A riding that cannot hold its limits runs away with ever shorter
        #: steps, and only the cap ends it.
        self.boundary_max_nfev = None
        #: The same with the STM (None: as ``boundary_max_nfev``). Integrating the STM is
        #: the dear part, and its steps are those of the motion.
        self.boundary_stm_max_nfev = None
        #: Events whose time row is a tie to the next event instead (rule R39): indices
        #: into :attr:`events`. Two limits that hand over at one instant (one leaves
        #: where the other enters) share their junction; the tied event's own row
        #: (rate, multiplier or H continuity) gives way to ``t_next - t = tie_gap * T``.
        self.tied = set()
        self.tie_gap = 1e-12
        #: Fixed initial states whose derivative the Jacobian also carries, as extra
        #: columns after the unknowns' (the STM has them: no integration). Empty for
        #: a solve, whose Jacobian is square.
        self.start_columns = ()
        #: The parameters' columns in the Jacobian (MultiArcShooting.parameter_jacobian):
        #: dz/dp carried after the unknowns' and the start's columns, from index
        #: ``_param_offset``; off for a solve.
        self.param_columns = False
        self._param_offset = None

    def _switching_index(self, c):
        k = self.kernels
        if isinstance(c, str):
            names = [sw.control.name for sw in k.system.switching_functions]
            if c not in names:
                raise ValueError(f"{c!r} is not a bang-bang control (those are {names})")
            c = names.index(c)
        c = int(c)
        if not 0 <= c < k.N_SWITCHING:
            raise ValueError(f"switching function index {c} out of range ({k.N_SWITCHING})")
        return c

    def __repr__(self):
        k = self.kernels

        def name(kind, c):
            if kind in ("boundary", "touch"):
                return k.CONSTRAINT_NAMES[c]
            return k.system.switching_functions[c].control.name

        arcs = ", ".join(f"{kind.replace('_', ' ')} {name(kind, c)}"
                         for kind, c, _ in self.arcs)
        return (f"<MultiArcShooting {k.module.__name__}: [{arcs}], "
                f"{self.n_unknowns} unknowns, params={self.params.tolist()}>")

    # -- unknowns -----------------------------------------------------------

    def pack_arcs(self, base, arc_values):
        """``v`` from :class:`SingleShooting` unknowns ``base`` and, per arc,
        ``(t_in, t_out, pi)`` for a boundary arc, ``(t_c, nu)`` for a touch,
        ``(t_in, t_out)`` for a singular arc, ``t_out`` for a joined one or
        ``t_s`` for a switch."""
        parts = [np.asarray(base, dtype=float).reshape(-1)[:self.n_base]]
        for i, ((kind, c, q), val) in enumerate(zip(self.arcs, arc_values, strict=True)):
            if kind == "boundary":
                t_in, t_out, pi = val
                pi = np.asarray(pi, dtype=float).reshape(-1)
                if pi.shape != (q,):
                    raise ValueError(f"pi must have {q} entries for an order-{q} constraint")
                # An arc open at the end has no exit time; t_out is ignored.
                if i in self._started:
                    parts.append(np.zeros(0) if i in self._open else np.array([t_out]))
                    continue
                parts.append(np.concatenate([[t_in] if i in self._open else [t_in, t_out], pi]))
            else:
                parts.append(np.asarray(val, dtype=float).reshape(self._SIZES[kind]))
        return np.concatenate(parts)

    def with_nodes(self, v, z_nodes=None):
        """``v`` (from :meth:`pack_arcs`, or with nodes already) with the node unknowns set.

        ``z_nodes`` is ``(n_nodes, 2 n)``, in time order; by default each node
        takes the value a forward sweep from ``v`` reaches there."""
        v = np.asarray(v, dtype=float).reshape(-1)[:self.n_arcs_end]
        full = np.concatenate([v, np.zeros(self.n_nodes * 2 * self.kernels.N_STATES)])
        if not self.n_nodes:
            return full
        if z_nodes is None:
            self._filling = []
            try:
                self._evaluate_events(full, False)
                z_nodes = np.array(self._filling)
            finally:
                self._filling = None
        full[self.n_arcs_end:] = np.asarray(z_nodes, dtype=float).reshape(-1)
        return full

    def nodes_of(self, v):
        """The node values ``(n_nodes, 2 n)`` in ``v``."""
        return np.asarray(v, dtype=float)[self.n_arcs_end:].reshape(self.n_nodes, -1)

    def unpack_arcs(self, v):
        """Per arc, ``(t_in, t_out, pi)``, ``(t_c, nu)``, ``(t_in, t_out)``, or
        ``t_out`` (joined singular) or ``t_s`` (switch)."""
        v = np.asarray(v, dtype=float).reshape(-1)
        out = []
        for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices)):
            w = v[sl]
            if kind == "boundary" and i in self._started:
                out.append((self.t0, np.nan if i in self._open else w[0], np.zeros(self.arcs[i][2])))
            elif kind == "boundary" and i in self._open:
                out.append((w[0], np.nan, w[1:].copy()))
            elif kind == "boundary":
                out.append((w[0], w[1], w[2:].copy()))
            elif kind in ("switch", "singular_joined"):
                out.append(w[0])
            else:
                out.append((w[0], w[1]))
        return out

    # -- the system ---------------------------------------------------------

    def _free_arc(self, t, z, flags):
        """The mode flags at the start of a free arc: from the signs of the
        mode functions, with the controls that have singular arcs at ``flags``."""
        k = self.kernels
        if not k.N_MODES:
            return None
        arc = np.array(k.initial_arc(t, z, self.params), dtype=np.intc)
        for c, flag in flags.items():
            arc[c] = flag
        return arc

    def _free_hamiltonian(self, t, z, flags, grad=True):
        """``(H, dH/dt, dH/dz)`` on a free arc, with the held controls at their bounds.

        ``H`` is linear in a bang-bang control ``u`` with coefficient ``S``,
        so ``H(u_held) = H(u*) + S (u_held - u*)``, and the law ``u*`` and
        the bounds are piecewise constant in ``z``."""
        k, p = self.kernels, self.params
        H = k.hamiltonian(t, z, p)
        Ht, Hz = k.hamiltonian_gradient(t, z, p) if grad else (None, None)
        if not flags:
            return H, Ht, Hz
        S = k.switching(t, z, p)
        St, Sz, _ = k.switching_gradient(t, z, p) if grad else (None, None, None)
        u = k.control(t, z, p)
        lo, hi = k.control_bounds(t, z, p)
        controls = list(k.system.controls)
        for c, flag in flags.items():
            j = controls.index(k.system.switching_functions[c].control)
            du = (hi[j] if flag else lo[j]) - u[j]
            if du:
                H = H + S[c] * du
                if grad:
                    Ht = Ht + St[c] * du
                    Hz = Hz + Sz[c] * du
        return H, Ht, Hz

    #: Rule R60 (Lemma T''): boundary arcs whose limits all bound one chain state each
    #: are integrated in closed form (needs the closed-form free arcs, R23).
    pinned_riding = False

    def _pins_of(self, c):
        """The chains pinned by riding arc ``c`` (Lemma T''), or None if the arc is not
        of that kind or R60 is off."""
        if not self.pinned_riding or self._chains is None or not self._chains.pinned_of:
            return None
        cache = self.__dict__.setdefault("_pins_cache", {})
        if c not in cache:
            of = self._chains.pinned_of
            pins = [of[cc] for cc in self.kernels.arc_constraints(c)]
            cache[c] = None if any(j is None for j in pins) else tuple(sorted(set(pins)))
        return cache[c]

    def _segment(self, kind, c, ta, dta, z, D, tb, dtb, jac, cost=False, flags=None):
        """Propagate a free (``kind is None``), boundary or singular arc; chain ``D = dz/dv``."""
        k, p = self.kernels, self.params
        if tb == ta:
            # Two events at one instant (touches seeded at one sample, as by symmetry):
            # the flow over no time is the identity, and its derivatives in the end
            # times are +-F there, the limit of the positive widths.
            if kind is None:
                F = (self._chains.rhs(z, p) if self._chains is not None and not flags
                     else k.rhs_arc(ta, z, p, self._free_arc(ta, z, flags or {})
                                    if k.N_MODES else None))
            elif kind == "boundary":
                F = k.boundary_rhs(c, ta, z, p)
            else:
                F = k.singular_rhs(c, ta, z, p)
            F = np.asarray(F, dtype=float)
            r = {"t": ta, "z": np.array(z, dtype=float), "stm": np.eye(len(z)) if jac else None,
                 "cost": 0.0 if cost else None, "dz_dt1": F, "nfev": 0, "status": 0,
                 "arc0": self._free_arc(ta, z, flags or {}) if kind is None else None}
            if jac:
                D = D + np.outer(F, dtb - dta)
            return r, D
        if not tb > ta and not (self.backward_segments and tb < ta):
            raise ShootingError(f"arc times out of order: {ta} then {tb}", "negative_width")
        with_p = bool(jac and self.param_columns)
        if with_p and kind not in (None, "boundary"):
            raise ShootingError("no parameter sensitivities on a singular arc", "other")
        tolerance = {"stm_rtol": self.jacobian_rtol} if jac else {}
        if with_p:
            tolerance["param_sensitivity"] = True
        try:
            if kind is None and self._chains is not None and not flags and not with_p:
                r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost)
                Fa = self._chains.rhs(z, p)
            elif kind is None:
                arc = self._free_arc(ta, z, flags)
                r = k.propagate(ta, z, tb, p, stm=jac, cost=cost, constraint_events=False,
                                arc=arc, frozen=sorted(flags), max_nfev=self.max_nfev,
                                **tolerance, **self.options)
                Fa = k.rhs_arc(ta, z, p, r["arc0"] if k.N_MODES else None)
            elif kind == "boundary" and self._pins_of(c) is not None and not with_p:
                # Rule R60 (Lemma T''): every limit ridden bounds one chain state, so the
                # arc is the closed-form free flow with those chains' controls at 0.
                pins = self._pins_of(c)
                r = self._chains.propagate(ta, z, tb, p, stm=jac, cost=cost, pinned=pins)
                Fa = self._chains.rhs(z, p, pins)
            elif kind == "boundary":
                cap = ((self.boundary_stm_max_nfev if jac else None) or self.boundary_max_nfev
                       or self.max_nfev)
                extra = ({"tangent_rtol": self.tangent_rtol}
                         if jac and self.tangent_rtol is not None and not with_p else {})
                if self.held_events and self.held_interior:
                    extra["held_interior"] = int(self.held_interior)
                r = k.propagate_boundary(c, ta, z, tb, p, stm=jac, cost=cost, max_nfev=cap,
                                         held_events=self.held_events,
                                         **tolerance, **extra, **self.options)
                Fa = k.boundary_rhs(c, ta, z, p)
            else:
                r = k.propagate_singular(c, ta, z, tb, p, stm=jac, cost=cost,
                                         max_nfev=self.max_nfev, **self.options)
                Fa = k.singular_rhs(c, ta, z, p)
        except RuntimeError as exc:
            if kind == "boundary" and self._find_edges:
                edge = self._riding_edge(c, ta, z, tb)
                if edge is not None:
                    raise EdgeReached(f"riding failed past {edge} on [{ta}, {tb}]: {exc}",
                                      edge, ta, tb) from exc
            if kind == "boundary" and tb < ta and self.backward_fallback:
                # Rule R10b: a negative-width arc is no answer, so its residual only has
                # to be continuous for Newton to step back. Riding backward is the
                # smooth extension (Lemma E) where riding exists; where it does not,
                # the free law from the same state agrees with it at zero width.
                return self._segment(None, None, ta, dta, z, D, tb, dtb, jac, cost, flags or {})
            failure = {None: "free_failed", "boundary": "riding_failed"}.get(kind, "singular_failed")
            if tb < ta:
                failure += " backward"
            raise ShootingError(f"propagation failed on [{ta}, {tb}]: {exc}", failure) from exc
        if r["status"] != 0:
            raise ShootingError(f"propagation failed with status {r['status']}",
                                {None: "free_failed", "boundary": "riding_failed"}.get(
                                    kind, "singular_failed"))
        if jac:
            Phi = r["stm"]
            D = Phi @ D + np.outer(r["dz_dt1"], dtb) - np.outer(Phi @ Fa, dta)
            if with_p:
                # Lemma RP (and Psi on a free arc): the parameters' own part of the flow.
                D[:, self._param_offset:] += np.asarray(r["dz_dp"], dtype=float)
        return r, D

    def event_times(self, v):
        """The junction times of ``v`` in the order of ``self.events``."""
        v = np.asarray(v, dtype=float)
        out = []
        for ev, i in self.events:
            w = v[self._arc_slices[i]]
            at = (0 if i in self._started else 1) if ev == "out" else 0
            out.append(float(w[at]))
        return out

    def in_order(self, v, tol=0.0):
        """Whether ``v``'s junctions come in the order of the structure (with
        :attr:`backward_segments` the residual is defined either way), up to ``tol``
        of ``T``: junctions closer than that are coincident, in either order."""
        x0, lam0, nu, tf = self.unpack(v)
        times = [self.t0, *self.event_times(v), tf]
        slack = tol * (tf - self.t0)
        return all(b >= a - slack for a, b in zip(times, times[1:]))

    def _arc_id(self, active):
        """The kernels' arc id for the set of constraints ``active`` (None: free)."""
        if not active:
            return None
        if len(active) == 1:
            return next(iter(active))
        return self.kernels.boundary_set(sorted(active))

    def _riding_edge(self, c, ta, z, tb, rounds=30):
        """The last time in ``[ta, tb]`` to which riding ``c`` from ``(ta, z)`` propagates
        (by bisection), or None if it fails at once."""
        k, p = self.kernels, self.params
        z = np.asarray(z, dtype=float)[:2 * k.N_STATES]
        lo, hi = ta, tb
        for _ in range(rounds):
            mid = 0.5 * (lo + hi)
            try:
                k.propagate_boundary(c, ta, z, mid, p, max_nfev=self.boundary_max_nfev or self.max_nfev,
                                     **self.options)
                lo = mid
            except RuntimeError:
                hi = mid
            if hi - lo <= 1e-9 * max(1.0, abs(tb - ta)):
                break
        return lo if lo > ta else None

    def pull_in_exits(self, v, max_rounds=6):
        """``v`` with boundary arcs' exits moved back to where their riding stops being
        feasible, or None if nothing moved or it still does not propagate.

        By Lemma I of ``docs/notes/structure_certificates.md`` an arc lies where its
        limits can be held, so an exit past the edge of that set is no answer's; the
        exit is pulled to just inside the edge, where Lemma J's exit row is valid."""
        v = np.asarray(v, dtype=float).copy()
        moved = False
        self._find_edges = True
        try:
            for _ in range(max_rounds):
                try:
                    self.residual(v)
                    return v if moved else None
                except EdgeReached as e:
                    span = max(1.0, abs(e.tb))
                    hit = None
                    for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices)):
                        if kind != "boundary" or i in self._open:
                            continue
                        at = sl.start if i in self._started else sl.start + 1
                        if abs(v[at] - e.tb) <= 1e-9 * span:
                            hit = at
                            break
                    if hit is None:
                        return None
                    v[hit] = e.t_edge - 1e-6 * (e.t_edge - e.ta)
                    moved = True
                except ShootingError:
                    return None
            return None
        finally:
            self._find_edges = False

    def _rate_row_here(self, kind, q, ride_id, c, t, z):
        """Rule R7: whether a junction of order-1 limit ``c`` takes the rate row
        ``dg/dt = 0`` under the control off the arc. Lemma J makes that row necessary at
        every such junction, but under a free law clipped at a bound it is flat in the
        costates, so Newton cannot use it. It is used where it is needed and well
        posed: where the riding control (of arc ``ride_id``) is at the corner of the box
        for ``c``, every control that moves ``dg/dt`` at a bound (Lemma K). Elsewhere
        the regular rows (``mu = 0``, or ``H`` continuity) are kept."""
        if not (self.rate_junctions and kind == "boundary" and q == 1
                and self.junctions == "auto" and not self.kernels.N_SWITCHING
                and self.kernels.system.problem.control_sets and ride_id is not None):
            return False
        if self.junction_rows == "rate":
            return True
        G = self._control_matrix()
        if G is None:
            return False
        # In C: a = G^T dN_c/dx moves dg/dt; every such control must hold a bound.
        return self.kernels.rate_corner(ride_id, c, t, z, self.params, G)

    def _multiplier_row_here(self, kind, q):
        """Rule R7, off the corner: whether an order-1 junction takes a multiplier row
        (``mu = 0`` at an exit, ``mu = pi`` at an entry) in place of ``H`` continuity.
        Under C2 these hold at every junction where the riding control is not at the
        corner (Lemma J); the caller has already checked for the corner.

        Rule R43: an order-2 arc's junctions take the multiplier rows of Lemma H2,
        ``mu(t_out-) = 0`` at the exit and ``mu(t_in+) = pi_2`` at the entry (``pi_2`` the
        jump's coefficient of the gradient of dg/dt), in place of ``H`` continuity. With
        the control continuous at a junction (Lemma J), ``H`` continuity is quadratic in
        the control's mismatch there, a double root on which Newton converges only
        linearly; the multiplier rows are simple roots."""
        if not (self.rate_junctions and self.junction_rows == "lemma J"
                and kind == "boundary" and self.junctions == "auto"
                and not self.kernels.N_SWITCHING
                and self.kernels.system.problem.control_sets
                and self._control_matrix() is not None):
            return False
        return q == 1 or (q == 2 and self.order2_rows)

    def _control_matrix(self):
        """``df/du``, constant by certificate C1, or None if it is not."""
        if not hasattr(self, "_G"):
            # The symbolic work is done once per kernels, not once per structure tried.
            k = self.kernels
            if not hasattr(k, "_control_matrix_fn"):
                import sympy as sp
                prob = k.system.problem
                G = sp.Matrix(prob.dynamics).jacobian(list(prob.controls))
                if any(e.free_symbols & (set(prob.states) | set(prob.controls)) for e in G):
                    k._control_matrix_fn = None
                else:
                    k._control_matrix_fn = (sp.lambdify(list(k.system.params), G, "numpy"), G.shape)
            if k._control_matrix_fn is None:
                self._G = None
            else:
                fn, shape = k._control_matrix_fn
                self._G = np.ascontiguousarray(np.array(fn(*self.params), dtype=float)
                                               .reshape(shape))
        return self._G

    def _regular_junction(self, kind, q, side, t, z):
        """Whether a boundary arc's junction drops ``H`` continuity: an order-1
        limit when ``H`` is regular (strictly convex, or convex with clipped
        controls: no bang-bang) and the controls on the free side, ``side``,
        are strictly inside their bounds at ``(t, z)``. There the control and
        the costates are continuous (Jacobson, Lele & Speyer 1971): the state
        arrives tangentially, so ``dg/dt = 0`` at the entry, and ``mu``
        vanishes at the exit. Both have simple roots, where ``H`` continuity
        and ``g = 0`` alone have double ones (Newton then converges only
        linearly). A control still at its bound at the junction jumps there
        instead, and ``H`` continuity is kept. ``junctions="hamiltonian"``
        keeps it everywhere."""
        if not (kind == "boundary" and q == 1 and self.junctions == "auto"
                and not self.kernels.N_SWITCHING):
            return False
        k, p = self.kernels, self.params
        if not k.system.problem.control_sets or self.tangent_junctions:
            return True
        return k.interior_controls(side, t, z, p)

    def _rate_of(self, c, arc_id, t, z, flags, grad=True):
        """``(dg_c/dt, its t-derivative, its z-gradient)`` along the free arc
        (``arc_id`` None) or a boundary arc, for a time-invariant limit. Without
        ``grad`` (a residual alone) the derivatives are None."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        if grad:
            _, Nx, Nxx, Nxt = k.tangency_gradient(c, t, z, p)
        else:
            _, Nx = k.tangency_first(c, t, z, p)

        def flow(tt):
            if arc_id is None:
                arc = self._free_arc(tt, z, flags)
                return k.rhs_arc(tt, z, p, arc) if k.N_MODES else k.rhs(tt, z, p)
            return k.boundary_rhs(arc_id, tt, z, p)

        F = flow(t)
        if not grad:
            return float(Nx[0] @ F[:n]), None, None
        if arc_id is None:
            A = (k.jacobian(t, z, p, arc=self._free_arc(t, z, flags)) if k.N_MODES
                 else k.jacobian(t, z, p))
        else:
            A = k.boundary_jacobian(arc_id, t, z, p)
        gx = Nx[0]
        val = float(gx @ F[:n])
        gz = gx @ A[:n]
        gz[:n] += Nxx[0] @ F[:n]
        # The t-derivative at fixed z, exact: N_xt F + N_x F_t, with F_t generated (zero
        # for an autonomous problem, as N_xt is for a time-invariant limit).
        if arc_id is None:
            Ft = k.dfdt(t, z, p, self._free_arc(t, z, flags) if k.N_MODES else None)
        else:
            Ft = k.boundary_dfdt(arc_id, t, z, p)
        gt = float(np.asarray(Nxt, dtype=float)[0] @ F[:n] + gx @ np.asarray(Ft, dtype=float)[:n])
        return val, gt, gz

    def _multiplier_of(self, arc_id, c, t, z, grad=True):
        """``(mu_c, dmu_c/dt, dmu_c/dz)`` of constraint ``c`` on arc ``arc_id``; without
        ``grad`` the derivatives (a riding sensitivity solve) are None."""
        k, p = self.kernels, self.params
        mu = np.atleast_1d(k.boundary_multiplier(arc_id, t, z, p))
        i = list(k.arc_constraints(arc_id)).index(c)
        if not grad:
            return float(mu[i]), None, None
        Mt, Mz = k.boundary_multiplier_gradient(arc_id, t, z, p)
        return float(mu[i]), float(Mt[i]), Mz[i]

    def _rate_p(self, c, arc_id, t, z, flags):
        """``d/dp`` of ``dg_c/dt = N_x F`` at fixed ``(t, z)`` along the free arc (``arc_id``
        None) or a boundary arc: ``N_xp^T F + N_x F_p`` (NP,), from the generated kernels."""
        k, p = self.kernels, self.params
        n = k.N_STATES
        _, Nx = k.tangency_first(c, t, z, p)
        _, Nxp = k.tangency_pgradient(c, t, z, p)
        if arc_id is None:
            arc = self._free_arc(t, z, flags)
            F = k.rhs_arc(t, z, p, arc) if k.N_MODES else k.rhs(t, z, p)
            Fp = k.dfdp(t, z, p, arc)
        else:
            F, Fp = k.boundary_rhs(arc_id, t, z, p), k.boundary_dfdp(arc_id, t, z, p)
        F, Fp = np.asarray(F, dtype=float), np.asarray(Fp, dtype=float)
        return Nxp[0].T @ F[:n] + np.asarray(Nx, dtype=float)[0] @ Fp[:n]

    def _multiplier_p(self, arc_id, c, t, z):
        """``dmu_c/dp`` (NP,) on boundary arc ``arc_id`` at fixed ``(t, z)``."""
        k = self.kernels
        i = list(k.arc_constraints(arc_id)).index(c)
        return k.boundary_multiplier_pgradient(arc_id, t, z, self.params)[i]

    def _hamiltonian_p(self, arc_id, t, z, flags):
        """``dH/dp`` (NP,) at fixed ``(t, z)`` on the free arc (``arc_id`` None) or a boundary
        arc, as :meth:`_set_hamiltonian` writes ``H``."""
        k = self.kernels
        if arc_id is None:
            if flags:
                raise ShootingError("no parameter Jacobian with held bang-bang controls",
                                    "other")
            return k.hamiltonian_pgradient(t, z, self.params)
        return k.hamiltonian_pgradient(t, z, self.params, boundary=arc_id)

    def parameter_jacobian(self, v):
        """``(R(v), dR/dv, dR/dp)``, both exact: the parameters' columns carried through
        the evaluation with the unknowns' (Lemmas RP and PS: ``Psi`` on every segment, the
        jumps' ``N_xp``, each junction row's own parameter gradient, the boundary kernel's
        ``dR/dp``, and the symbolic start, initial and fixed final times). Raises
        :class:`ShootingError` for what it does not cover (singular arcs, switches, held
        bang-bang controls, riding past an edge)."""
        saved = self.param_columns
        self.param_columns = True
        try:
            R, J, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
        finally:
            self.param_columns = saved
            self._param_offset = None
        po = self.n_unknowns + len(self.start_columns)
        return R, J[:, :self.n_unknowns], J[:, po:]

    def _set_hamiltonian(self, arc_id, t, z, flags, grad=True):
        """``(H, dH/dt, dH/dz)`` on the free arc (``arc_id`` None) or a boundary arc;
        without ``grad`` the derivatives are None."""
        k, p = self.kernels, self.params
        if arc_id is None:
            return self._free_hamiltonian(t, z, flags, grad)
        if not grad:
            return k.boundary_hamiltonian(arc_id, t, z, p), None, None
        Ht, Hz = k.hamiltonian_gradient(t, z, p, boundary=arc_id)
        return k.boundary_hamiltonian(arc_id, t, z, p), Ht, Hz

    def _evaluate_events(self, v, jac, record=False):
        """The residual over boundary arcs and touch points that may overlap.

        Between consecutive events the active limits are fixed and the
        segment follows their kernels (free, one limit, or a set ridden at
        once). Entering a limit adds its tangency conditions, the costate
        jump ``-dN/dx^T pi`` and ``H`` continuity; leaving one adds ``H``
        continuity; a touch point adds ``g = g' = 0`` and its jump.
        """
        k, p = self.kernels, self.params
        # With param_columns (and the Jacobian) the parameters' columns come last: dz/dp
        # is carried with dz/dv, each row adds its own dR/dp, and the start, t0 and a fixed
        # tf move with the parameters as their symbolic expressions say.
        with_p = bool(jac and self.param_columns)
        po = self.n_unknowns + len(self.start_columns)
        NPc = k.N_PARAMS if with_p else 0
        n, N = k.N_STATES, po + NPc
        self._param_offset = po if with_p else None
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        m = self.n_free
        D0 = np.zeros((2 * n, N))
        D0[self.free_states, np.arange(m)] = 1.0
        D0[n + np.arange(n), m + np.arange(n)] = 1.0
        # The fixed start states differentiated too (columns after the unknowns).
        D0[list(self.start_columns), self.n_unknowns + np.arange(len(self.start_columns))] = 1.0
        if with_p:
            dx0p, t0p, tfp = k.start_gradients(p)
            fixed = np.setdiff1d(np.arange(n), self.free_states)
            if not self._x0_given:           # a given start does not move with them
                D0[fixed, po:] = dx0p[fixed]

        def pcol(vp):
            """A row's explicit parameter part, as a full gradient row."""
            e = np.zeros(N)
            if with_p:
                e[po:] = vp
            return e

        def unit(j):
            e = np.zeros(N)
            e[j] = 1.0
            return e

        rows, grads, segments = [], [], []
        limit_rows = []                # (index in rows, c): the rows holding g_c (Lemma OF)
        starts = []                    # per segment: dz/dv at its start, dt/dv of its ends
        dt0 = np.zeros(N)
        if with_p:
            dt0[po:] = t0p
        z, D, t, dt = z0, D0, self.t0, dt0
        flags = dict(self.frozen)
        active = {self.arcs[i][1] for i in self._started}
        node_index = [0]

        def stretch(seg, aid, t, dt, z, D, t_end, d_end):
            """From ``(t, z)`` to ``t_end``, through the stretch's nodes."""
            ta, dta = t, dt
            for j in range(1, self.nodes):
                frac = j / self.nodes
                t_j, d_j = ta + frac * (t_end - ta), (1 - frac) * dta + frac * d_end
                D_in = D
                r, D = self._segment(seg, aid, t, dt, z, D, t_j, d_j, jac, record, flags)
                segments.append((seg, aid, t, t_j, z, dict(flags) if aid is None else None, r))
                starts.append((D_in, dt, d_j))
                start = self.n_arcs_end + 2 * n * node_index[0]
                node_index[0] += 1
                if self._filling is not None:
                    self._filling.append(r["z"].copy())
                    z = r["z"]
                else:
                    z_next = v[start:start + 2 * n]
                    rows.extend(r["z"] - z_next)
                    if jac:
                        G = D.copy()
                        G[np.arange(2 * n), start + np.arange(2 * n)] -= 1.0
                        grads.extend(G)
                        D = np.zeros((2 * n, N))
                        D[np.arange(2 * n), start + np.arange(2 * n)] = 1.0
                    else:
                        grads.extend([None] * (2 * n))
                    z = z_next.copy()
                t, dt = t_j, d_j
            D_in = D
            r, D = self._segment(seg, aid, t, dt, z, D, t_end, d_end, jac, record, flags)
            segments.append((seg, aid, t, t_end, z, dict(flags) if aid is None else None, r))
            starts.append((D_in, dt, d_end))
            return r, D

        def event_time(j):
            ev_j, i_j = self.events[j]
            sl_j = self._arc_slices[i_j]
            at_j = (0 if i_j in self._started else 1) if ev_j == "out" else 0
            return v[sl_j][at_j], unit(sl_j.start + at_j)

        def tie_row(j, t_ev, d_ev, back=False):
            # Rule R39: this event and the next (or, ``back``, the one before) are one
            # junction, a hair apart.
            # tie_gap (tf - t0): t0 and a fixed tf move with the parameters.
            tie_p = (pcol(-self.tie_gap * ((0.0 if k.FREE_FINAL_TIME else tfp) - t0p))
                     if with_p else 0.0)
            if back:
                t_prev, d_prev = event_time(j - 1)
                rows.append(t_ev - t_prev - self.tie_gap * (tf - self.t0))
                grads.append(d_ev - d_prev + tie_p if jac else None)
            else:
                t_next, d_next = event_time(j + 1)
                rows.append(t_next - t_ev - self.tie_gap * (tf - self.t0))
                grads.append(d_next - d_ev + tie_p if jac else None)

        # A tie replaces an event's H continuity or rate row, never its multiplier row:
        # that one is the control's continuity at the junction (Lemma J), which a
        # hand-over keeps. When the earlier event's row is a multiplier row, the tie
        # moves to the later event; when both are, the two are not one junction.
        tie_pending = None
        self.tie_rows = []

        for j_ev, (ev, i) in enumerate(self.events):
            kind, c, q = self.arcs[i]
            sl = self._arc_slices[i]
            w = v[sl]
            if ev == "out":
                at = 0 if i in self._started else 1
                t_ev, d_ev = w[at], unit(sl.start + at)
            else:
                t_ev, d_ev = w[0], unit(sl.start)
            tied_here = j_ev in self.tied and j_ev + 1 < len(self.events)
            tied_back = tie_pending == j_ev - 1 and j_ev >= 1
            aid = self._arc_id(active)
            seg = None if aid is None else "boundary"
            try:
                r, D = stretch(seg, aid, t, dt, z, D, t_ev, d_ev)
            except ShootingError:
                # Riding past the edge of the holdable set (Lemma I) has no control. Up
                # to an exit there, R7's row is -margin under the corner control; past
                # it the motion continues on that control's free law (rule R9), so the
                # residual is defined on both sides and crosses zero at the edge.
                if not (self.past_edge and ev == "out" and kind == "boundary" and q == 1
                        and active == {c} and self.nodes == 1):
                    raise
                if with_p:
                    raise ShootingError("no parameter Jacobian past a riding edge", "other")
                t_e = self._riding_edge(c, t, z, t_ev)
                if t_e is None:
                    raise
                zero = np.zeros(N)
                D_in = D
                r1, D = self._segment("boundary", c, t, dt, z, D, t_e, zero, jac, record, flags)
                segments.append(("boundary", c, t, t_e, z, None, r1))
                starts.append((D_in, dt, zero))
                D_in = D
                r, D = self._segment(None, None, t_e, zero, r1["z"], D, t_ev, d_ev, jac, record,
                                     flags)
                segments.append((None, None, t_e, t_ev, r1["z"], dict(flags), r))
                starts.append((D_in, zero, d_ev))
            z = r["z"]
            t, dt = t_ev, d_ev
            if ev == "out":
                after = self._arc_id(active - {c})
                rate_here = self._rate_row_here(kind, q, aid, c, t, z)
                mult_here = not rate_here and (self._regular_junction(kind, q, after, t, z)
                                               or self._multiplier_row_here(kind, q))
                if (tied_here or tied_back) and mult_here:
                    tied_here, tie_pending = False, (j_ev if tied_here else None)
                    tied_back = False
                if tied_here or tied_back:
                    tie_row(j_ev, t, dt, back=tied_back)
                    self.tie_rows.append(("out", "rate" if rate_here else "H"))
                elif rate_here:
                    # The departure is tangential: under the control that follows the
                    # exit, dg/dt = 0 (Lemma J). At the edge of the holdable set, with
                    # the riding control at the box's corner, it holds with mu_c > 0,
                    # where mu_c = 0 cannot (Lemma K).
                    val, gt, gz = self._rate_of(c, after, t, z, flags, grad=jac)
                    rows.append(val)
                    grads.append(gt * d_ev + gz @ D
                                 + (pcol(self._rate_p(c, after, t, z, flags)) if with_p else 0.0)
                                 if jac else None)
                elif mult_here:
                    # mu_c vanishes at the exit of an order-1 limit: when H is regular,
                    # and, under C2, at every exit off the corner, where a control that
                    # moves dg/dt is interior on the arc and continuity of the control
                    # forces mu_c a_k = 0 (Lemma J). A simple root, where H continuity
                    # has a double one.
                    val, Mt, Mz = self._multiplier_of(aid, c, t, z, grad=jac)
                    rows.append(val)
                    grads.append(Mt * d_ev + Mz @ D
                                 + (pcol(self._multiplier_p(aid, c, t, z)) if with_p else 0.0)
                                 if jac else None)
                else:
                    H1, H1t, H1z = self._set_hamiltonian(aid, t, z, flags, grad=jac)
                    H2, H2t, H2z = self._set_hamiltonian(after, t, z, flags, grad=jac)
                    rows.append(H1 - H2)
                    grads.append((H1t - H2t) * d_ev + (H1z - H2z) @ D
                                 + (pcol(self._hamiltonian_p(aid, t, z, flags)
                                         - self._hamiltonian_p(after, t, z, flags))
                                    if with_p else 0.0) if jac else None)
                active.discard(c)
                continue
            Nv = k.tangency(c, t, z, p)
            if jac:
                Nt, Nx, Nxx, Nxt = k.tangency_gradient(c, t, z, p)
            else:
                Nt, Nx = k.tangency_first(c, t, z, p)
            if with_p:
                Np_, Nxp_ = k.tangency_pgradient(c, t, z, p)
            for r_ in range(1 if kind == "touch" and q == 1 else 2 if kind == "touch" else q):
                if r_ == 0:
                    limit_rows.append((len(rows), c))
                rows.append(Nv[r_])
                grads.append(Nt[r_] * d_ev + Nx[r_] @ D[:n] + (pcol(Np_[r_]) if with_p else 0.0)
                             if jac else None)
            if kind == "touch" and q == 1:
                # An order-1 touch (Lemma L): at the edge, with the control at the corner on
                # both sides, the one-sided rates are both -margin, so dg/dt = 0 under the
                # arriving control.
                val, gt, gz = self._rate_of(c, aid, t, z, flags, grad=jac)
                rows.append(val)
                grads.append(gt * d_ev + gz @ D
                             + (pcol(self._rate_p(c, aid, t, z, flags)) if with_p else 0.0)
                             if jac else None)
            used = slice(0, 1) if kind == "touch" else slice(0, q)
            mult = w[1:2] if kind == "touch" else w[len(w) - q:]
            mult_cols = ([sl.start + 1] if kind == "touch"
                         else list(range(sl.stop - q, sl.stop)))
            zp = z.copy()
            zp[n:] -= Nx[used].T @ mult
            Dp = None
            if jac:
                Dp = D.copy()
                for r_, mu in enumerate(mult):
                    Dp[n:] -= mu * (Nxx[r_] @ D[:n] + np.outer(Nxt[r_], d_ev))
                    if with_p:
                        Dp[n:, po:] -= mu * Nxp_[r_]
                Dp[n:, mult_cols] -= Nx[used].T
            if kind == "boundary":
                after = self._arc_id(active | {c})
                rate_here = (self._rate_row_here(kind, q, after, c, t, zp)
                             or self._regular_junction(kind, q, aid, t, z))
                mult_here = not rate_here and self._multiplier_row_here(kind, q)
                if (tied_here or tied_back) and mult_here:
                    tied_here, tie_pending = False, (j_ev if tied_here else None)
                    tied_back = False
                if tied_here or tied_back:
                    tie_row(j_ev, t, dt, back=tied_back)
                    self.tie_rows.append(("in", "rate" if rate_here else "H"))
                elif rate_here:
                    # The arrival is tangential: g peaks there along the arc
                    # before, so dg/dt = 0 (a simple root in t_in, where g = 0
                    # alone has a double one).
                    val, gt, gz = self._rate_of(c, aid, t, z, flags, grad=jac)
                    rows.append(val)
                    grads.append(gt * d_ev + gz @ D
                                 + (pcol(self._rate_p(c, aid, t, z, flags)) if with_p else 0.0)
                                 if jac else None)
                elif mult_here:
                    # Off the corner, under C2, the entry carries mu_c(t_in+) = pi: a
                    # control that moves dg/dt is interior on the arc, and continuity of
                    # the control at the junction forces (mu_c - pi) a_k = 0 (Lemma J).
                    # Order 1: pi; order 2 (R43, Lemma H2): pi_2, the second coefficient.
                    val, Mt, Mz = self._multiplier_of(after, c, t, zp, grad=jac)
                    rows.append(val - float(mult[q - 1]))
                    if jac:
                        g_ = Mt * d_ev + Mz @ Dp
                        if with_p:
                            g_ = g_ + pcol(self._multiplier_p(after, c, t, zp))
                        g_[mult_cols[q - 1]] -= 1.0
                        grads.append(g_)
                    else:
                        grads.append(None)
                else:
                    # H continuous at the entry: H(before, z-) = H(after, z+).
                    H1, H1t, H1z = self._set_hamiltonian(aid, t, z, flags, grad=jac)
                    H2, H2t, H2z = self._set_hamiltonian(after, t, zp, flags, grad=jac)
                    rows.append(H1 - H2)
                    grads.append((H1t - H2t) * d_ev + H1z @ D - H2z @ Dp
                                 + (pcol(self._hamiltonian_p(aid, t, z, flags)
                                         - self._hamiltonian_p(after, t, zp, flags))
                                    if with_p else 0.0) if jac else None)
                active.add(c)
            z = zp
            if jac:
                D = Dp
        d_tf = unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(N)
        if with_p and not k.FREE_FINAL_TIME:
            d_tf[po:] = tfp                # a fixed final time that the parameters move
        # The last segment: free, or the limits still ridden at t_f (open_end).
        aid = self._arc_id(active)
        seg = None if aid is None else "boundary"
        r, D = stretch(seg, aid, t, dt, z, D, tf, d_tf)
        zf = r["z"]
        base_rows = k.residual(z0, zf, nu, tf, p)[self._rows]
        fix = None
        if aid is not None and k.FREE_FINAL_TIME:
            # H(t_f) is the last residual row, written at the free law: on an arc
            # it is H at the riding control.
            Hf, Hft, Hfz = self._set_hamiltonian(None, tf, zf, flags, grad=jac)
            Hb, Hbt, Hbz = self._set_hamiltonian(aid, tf, zf, flags, grad=jac)
            base_rows[-1] += Hb - Hf
            fix = (Hbt - Hft, Hbz - Hfz) if jac else None
        R = np.concatenate([base_rows, rows])
        self.limit_rows = [(len(base_rows) + i, c_) for i, c_ in limit_rows]
        #: Per segment of the last evaluation, ``(dz/dv at its start, dt/dv of its start,
        #: dt/dv of its end)`` (``dz/dv`` is None without the Jacobian): an integration
        #: from there to any time inside it gives ``dz/dv`` at that time.
        self.segment_starts = starts
        if not jac:
            if not record and self._filling is None:
                # The checks sample the extremal at the iterate Newton stopped at, whose
                # residual was the last evaluated: they reuse its segments.
                self._last_segments = (self.memo_key(v), segments)
            return R, None, segments
        Jb = k.residual_jacobian(z0, zf, nu, tf, p)
        Jbase = Jb["z0"][self._rows] @ D0 + Jb["zf"][self._rows] @ D
        if k.N_MULTIPLIERS:
            Jbase[:, m + n:m + n + k.N_MULTIPLIERS] += Jb["nu"][self._rows]
        if k.FREE_FINAL_TIME:
            Jbase += np.outer(Jb["tf"][self._rows], d_tf)
        if fix is not None:
            Jbase[-1] += fix[0] * d_tf + fix[1] @ D
        if with_p:
            # The boundary kernel's own dR/dp; its z0 and zf parts are in D0 and D.
            Jbase[:, po:] += Jb["p"][self._rows]
            if fix is not None:
                Jbase[-1] += pcol(self._hamiltonian_p(aid, tf, zf, flags)
                                  - self._hamiltonian_p(None, tf, zf, flags))
        J = np.vstack([Jbase] + [g[None, :] for g in grads]) if grads else Jbase
        return R, J, segments

    def _evaluate(self, v, jac, record=False):
        self._check_deadline()
        if not self._legacy:
            return self._evaluate_events(v, jac, record)
        if jac and self.param_columns:
            raise ShootingError("no parameter Jacobian for switches or singular arcs", "other")
        k, p = self.kernels, self.params
        n, N = k.N_STATES, self.n_unknowns + len(self.start_columns)
        x0, lam0, nu, tf = self.unpack(v)
        z0 = np.concatenate([x0, lam0])
        m = self.n_free
        D0 = np.zeros((2 * n, N))
        D0[self.free_states, np.arange(m)] = 1.0
        D0[n + np.arange(n), m + np.arange(n)] = 1.0
        # The fixed start states differentiated too (columns after the unknowns).
        D0[list(self.start_columns), self.n_unknowns + np.arange(len(self.start_columns))] = 1.0

        def unit(j):
            e = np.zeros(N)
            e[j] = 1.0
            return e

        # segments: (kind, c, t_start, t_end, z_start, frozen flags, propagation)
        rows, grads, segments = [], [], []
        limit_rows = []
        z, D, t, dt = z0, D0, self.t0, np.zeros(N)
        flags = dict(self.frozen)
        arcs = list(zip(self.arcs, self._arc_slices))
        for i_arc, ((kind, c, q), sl) in enumerate(arcs):
            w = v[sl]
            if kind == "singular_joined":
                # Starts at the boundary arc's exit (t, dt, z, D as it left them).
                Nv, Nt, Nz = k.singular_junction(c, t, z, p)
                for i in range(2):
                    rows.append(Nv[i])
                    grads.append(Nt[i] * dt + Nz[i] @ D if jac else None)
                t_out, d_out = w[0], unit(sl.start)
                r, D = self._segment("singular", c, t, dt, z, D, t_out, d_out, jac, record)
                segments.append(("singular", c, t, t_out, z, None, r))
                z = r["z"]
                flags[c] = q[1]
                t, dt = t_out, d_out
                continue
            t_in, d_in = w[0], unit(sl.start)
            r, D = self._segment(None, None, t, dt, z, D, t_in, d_in, jac, record, flags)
            segments.append((None, None, t, t_in, z, dict(flags), r))
            z = r["z"]
            if kind == "switch":
                # z is continuous; the jump in F enters D through dz/dt_s on
                # both sides, since t_s is an unknown.
                St, Sz, _ = k.switching_gradient(t_in, z, p)
                rows.append(k.switching(t_in, z, p)[c])
                grads.append(St[c] * d_in + Sz[c] @ D if jac else None)
                flags[c] = 1 - flags[c]
                t, dt = t_in, d_in
                continue
            if kind == "singular":
                Nv, Nt, Nz = k.singular_junction(c, t_in, z, p)
                for i in range(2):
                    rows.append(Nv[i])
                    grads.append(Nt[i] * d_in + Nz[i] @ D if jac else None)
                t_out, d_out = w[1], unit(sl.start + 1)
                r, D = self._segment("singular", c, t_in, d_in, z, D, t_out, d_out, jac, record)
                segments.append(("singular", c, t_in, t_out, z, None, r))
                z = r["z"]
                flags[c] = q[1]
                t, dt = t_out, d_out
                continue
            Nv = k.tangency(c, t_in, z, p)
            Nt, Nx, Nxx, Nxt = k.tangency_gradient(c, t_in, z, p)
            if kind == "touch" and q == 1:
                raise ShootingError("an order-1 touch needs the event evaluator", "other")
            for i in range(2 if kind == "touch" else q):
                if i == 0:
                    limit_rows.append((len(rows), c))
                rows.append(Nv[i])
                grads.append(Nt[i] * d_in + Nx[i] @ D[:n] if jac else None)
            # The costate jump at the entry (or the touch).
            used = slice(0, 1) if kind == "touch" else slice(0, q)
            mult = w[1:2] if kind == "touch" else w[2:]
            mult_cols = [sl.start + 1] if kind == "touch" else list(range(sl.start + 2, sl.stop))
            zp = z.copy()
            zp[n:] -= Nx[used].T @ mult
            if jac:
                Dp = D.copy()
                for i, mu in enumerate(mult):
                    Dp[n:] -= mu * (Nxx[i] @ D[:n] + np.outer(Nxt[i], d_in))
                Dp[n:, mult_cols] -= Nx[used].T
            if kind == "touch":
                z, t, dt = zp, t_in, d_in
                if jac:
                    D = Dp
                continue
            # H continuous at the entry: H(u*, z-) = H(u_b, z+).
            Hf, Hf_t, Hf_z = self._free_hamiltonian(t_in, z, flags)
            Hb_t, Hb_z = k.hamiltonian_gradient(t_in, zp, p, boundary=c)
            rows.append(Hf - k.boundary_hamiltonian(c, t_in, zp, p))
            grads.append((Hf_t - Hb_t) * d_in + Hf_z @ D - Hb_z @ Dp if jac else None)
            t_out, d_out = w[1], unit(sl.start + 1)
            r, D = self._segment("boundary", c, t_in, d_in, zp, Dp if jac else None, t_out,
                                 d_out, jac, record)
            segments.append(("boundary", c, t_in, t_out, zp, None, r))
            z = r["z"]
            t, dt = t_out, d_out
            if i_arc + 1 < len(arcs) and arcs[i_arc + 1][0][0] == "singular_joined":
                continue                 # S = S' = 0 there make H continuous
            # H continuous at the exit; the costates are continuous there.
            Hb_t, Hb_z = k.hamiltonian_gradient(t_out, z, p, boundary=c)
            Hf, Hf_t, Hf_z = self._free_hamiltonian(t_out, z, flags)
            rows.append(k.boundary_hamiltonian(c, t_out, z, p) - Hf)
            grads.append((Hb_t - Hf_t) * d_out + (Hb_z - Hf_z) @ D if jac else None)
        d_tf = unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(N)
        r, D = self._segment(None, None, t, dt, z, D, tf, d_tf, jac, record, flags)
        segments.append((None, None, t, tf, z, dict(flags), r))
        zf = r["z"]

        R = np.concatenate([k.residual(z0, zf, nu, tf, p)[self._rows], rows])
        self.limit_rows = [(len(self._rows) + i, c_) for i, c_ in limit_rows]
        if not jac:
            return R, None, segments
        Jb = k.residual_jacobian(z0, zf, nu, tf, p)
        Jbase = Jb["z0"][self._rows] @ D0 + Jb["zf"][self._rows] @ D
        if k.N_MULTIPLIERS:
            Jbase[:, m + n:m + n + k.N_MULTIPLIERS] += Jb["nu"][self._rows]
        if k.FREE_FINAL_TIME:
            Jbase += np.outer(Jb["tf"][self._rows], d_tf)
        J = np.vstack([Jbase] + [g[None, :] for g in grads]) if grads else Jbase
        return R, J, segments

    def residual(self, v):
        return self._evaluate(np.asarray(v, dtype=float), jac=False)[0]

    def residual_jacobian(self, v):
        R, J, _ = self._evaluate(np.asarray(v, dtype=float), jac=True)
        return R, J

    __call__ = residual_jacobian

    def guess_multipliers(self, *args, **kwargs):
        raise NotImplementedError("use MultiArcShooting.from_penalty or from_smoothed for a "
                                  "starting point")

    def solve_damped(self, guess, tol=1e-10, max_steps=80, max_seconds=np.inf):
        """Levenberg-Marquardt with the exact Jacobian and scaled columns: for node problems.

        A step counts only if it lowers ``||R||``; a step that fails to propagate
        or puts events out of order raises the damping instead. With hundreds of
        unknowns this is what keeps a guess with large defects from diverging,
        where ``"hybr"``'s Broyden updates do not. Returns a ``ShootingSolution``."""
        v = np.asarray(guess, dtype=float).copy()
        failures = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)
        damping, steps = 1e-6, 0
        try:
            R, J = self.residual_jacobian(v)
            err = float(np.linalg.norm(R))
        except failures:
            R, J, err, max_steps = None, None, float("inf"), 0
        if not np.isfinite(err):
            max_steps = 0
        deadline = time.perf_counter() + max_seconds
        for steps in range(max_steps):
            if err < tol or time.perf_counter() > deadline:
                break
            scale = np.maximum(np.linalg.norm(J, axis=0), 1e-12)
            A = J / scale
            # The minimum-norm Gauss-Newton step first: it converges fast even when the
            # rows are redundant (an arc riding into an end state on its limit).
            try:
                dv = np.linalg.lstsq(A, -R, rcond=1e-8)[0] / scale
                Rt = self.residual(v + dv)
                trial = float(np.linalg.norm(Rt))
            except failures:
                trial = float("inf")
            if np.isfinite(trial) and trial < 0.5 * err:
                v = v + dv
                R, J = self.residual_jacobian(v)
                err = float(np.linalg.norm(R))
                continue
            moved = False
            for _ in range(24):
                aug = np.vstack([A, np.sqrt(damping) * np.eye(A.shape[1])])
                dv = np.linalg.lstsq(aug, np.concatenate([-R, np.zeros(A.shape[1])]), rcond=None)[0] / scale
                try:
                    Rt = self.residual(v + dv)
                    trial = float(np.linalg.norm(Rt))
                except failures:
                    damping *= 10
                    continue
                if np.isfinite(trial) and trial < err:
                    v, moved = v + dv, True
                    damping = max(damping / 10, 1e-14)
                    break
                damping *= 10
            if not moved:
                break
            R, J = self.residual_jacobian(v)
            err = float(np.linalg.norm(R))
        x0, lam0, nu, tf = self.unpack(v)
        violation = 0.0
        if err < tol:
            try:
                violation = self._max_violation(v)
            except failures:
                err = violation = float("inf")
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=err, success=err < tol, nfev=steps, result=None,
                                max_violation=violation)

    def solve(self, guess, method=None, tol=1e-10, options=None):
        """As :meth:`SingleShooting.solve`. ``method`` defaults to ``"hybr"``,
        or ``"lm"`` with bang-bang controls: there the control jumps at a
        junction, ``H`` continuity reads ``|S| = 0`` (a kink at the root) and
        the Broyden updates of ``"hybr"`` stall on it, while ``"lm"`` takes the
        exact Jacobian at every step. If MINPACK stops close to but short of
        ``tol`` (within 1e-3), plain Newton steps with the exact Jacobian finish
        the solve; with bang-bang controls the Jacobian carries the sign of
        ``S``, so each is Newton's step on the smooth ``S``."""
        if method is None:
            method = "lm" if self.kernels.N_SWITCHING else "hybr"
        sol = super().solve(guess, method=method, tol=tol, options=options)
        if sol.success or not np.isfinite(sol.residual_norm) or sol.residual_norm > 1e-3:
            return sol
        v, best, steps = sol.v, sol.residual_norm, 0
        for steps in range(1, 21):
            try:
                R, J = self.residual_jacobian(v)
                w = v - np.linalg.lstsq(J, R, rcond=None)[0]
                err = float(np.linalg.norm(self.residual(w)))
            except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                self._failed(exc)
                break
            if not err < best:
                break
            v, best = w, err
            if best < tol:
                break
        if best >= sol.residual_norm:
            return sol
        x0, lam0, nu, tf = self.unpack(v)
        violation = 0.0
        if best < tol:
            try:
                violation = self._max_violation(v)
            except (ShootingError, RuntimeError, ValueError):
                best = violation = float("inf")
        return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=self.t0, tf=tf,
                                residual_norm=best, success=best < tol,
                                nfev=sol.nfev + 2 * steps, result=sol.result,
                                max_violation=violation)

    # -- results ------------------------------------------------------------

    def cost(self, v):
        """The running cost integrated over every arc."""
        _, _, segs = self._evaluate(np.asarray(v, dtype=float), jac=False, record=True)
        return float(sum(r["cost"] for *_, r in segs))

    def memo_key(self, v, *extra):
        """What an evaluation at ``v`` depends on: ``v``, the parameters, the
        instance's scalar settings and the class switches (``*_default``)."""
        own = tuple(sorted((k, val) for k, val in vars(self).items()
                           if not k.startswith("_memo") and isinstance(val, (bool, int, float, str))))
        switches = tuple(sorted((k, val) for k, val in vars(type(self)).items()
                                if k.endswith("_default")))
        return (np.asarray(v, dtype=float).tobytes(), np.asarray(self.params, dtype=float).tobytes(),
                own, switches) + extra

    def memoized(self, name, key, compute, size=4):
        """``compute()``, or its value from a recent call with the same ``key``. Arrays
        in the value are made read-only, so a caller cannot change it for the next."""
        store = self.__dict__.setdefault("_memo_" + name, {})
        if key in store:
            return store[key]
        out = compute()
        for val in (out.values() if isinstance(out, dict) else
                    [x for item in out for x in (item if isinstance(item, tuple) else (item,))]):
            if isinstance(val, np.ndarray):
                val.setflags(write=False)
        if len(store) >= size:
            store.pop(next(iter(store)))
        store[key] = out
        return out

    def trajectory(self, v, n_points=401):
        """The extremal at ``v``, sampled on every arc (see :meth:`_trajectory`).
        Recent results are reused for the same ``v``, parameters and settings."""
        out = self.memoized("trajectory", self.memo_key(v, n_points),
                            lambda: self._trajectory(v, n_points))
        return dict(out)

    def _trajectory(self, v, n_points=401):
        """The extremal at ``v``, sampled on every arc.

        Returns a dict with ``t``, ``z``, ``u``, ``g`` (every path constraint),
        ``arc`` (on boundary arcs the kernels' arc id: the constraint, or
        ``N_CONSTRAINTS + k`` for set ``k`` of limits ridden at once; else -1),
        ``active`` (len, NC): which limits are ridden at each sample,
        ``singular`` (the switching function on singular arcs, else -1) and
        ``held`` (len, NSW): on free arcs, the bound (1 upper, 0 lower) each
        control with a singular arc holds, else -1. Plus ``junctions`` (the
        arc boundaries).
        """
        from fast_numerical_integration.integrators import solve_ivp

        k, p = self.kernels, self.params
        v = np.asarray(v, dtype=float)
        last = self.__dict__.get("_last_segments")
        if last is not None and not self._legacy and last[0] == self.memo_key(v):
            segs = last[1]
        else:
            _, _, segs = self._evaluate(v, jac=False)
        span = segs[-1][3] - self.t0
        T, Z, U, A, Sg, Hd = [], [], [], [], [], []
        for kind, c, ta, tb, za, flags, _ in segs:
            npts = max(int(n_points * (tb - ta) / span), 2)
            te = np.linspace(ta, tb, npts)
            held = np.full(k.N_SWITCHING, -1)
            pins = self._pins_of(c) if kind == "boundary" else None
            if (kind is None and self._chains is not None and not flags) or pins is not None:
                # R23 / R60 (Lemmas T, T''): the closed form at the samples.
                ts = te
                zs, us = self._chains.sample(ta, za, te, p, pinned=pins or ())
            elif kind is None:
                # Bang-bang switches are located as in propagate.
                sol = k.trajectory(ta, za, tb, p, t_eval=te, constraint_events=False,
                                   arc=self._free_arc(ta, za, flags), frozen=sorted(flags),
                                   **self.options)
                ts, zs, us = sol["t"], sol["z"], sol["u"]
                for cc, flag in flags.items():
                    held[cc] = flag
                # The law at a frozen control's S may disagree with the bound held.
                if flags:
                    us = np.array(us, dtype=float)
                    for cc, flag in flags.items():
                        sw = k.system.switching_functions[cc]
                        j = list(k.system.controls).index(sw.control)
                        lo, hi = k.control_bounds_batch(ts, zs, p)
                        us[:, j] = hi[:, j] if flag else lo[:, j]
            else:
                Dyn = k.BoundaryDynamics if kind == "boundary" else k.SingularDynamics
                ctl = k.boundary_control if kind == "boundary" else k.singular_control
                opts = dict(method=self.options["method"], rtol=self.options["rtol"],
                            atol=self.options["atol"])
                # A boundary arc's samples in one compiled call (the same steps).
                sampler = ((lambda te: k.sample_boundary(c, ta, tb, za, te, p, **opts))
                           if kind == "boundary" else None)
                ts, zs = sample_segment(Dyn(c, p), ta, tb, za, npts, sampler=sampler, **opts)
                us = (k.boundary_control_batch(c, ts, zs, p) if kind == "boundary"
                      else [ctl(c, ti, zi, p) for ti, zi in zip(ts, zs)])
            npt = len(ts)
            T.append(np.asarray(ts, dtype=float).reshape(npt))
            Z.append(np.asarray(zs, dtype=float).reshape(npt, -1))
            U.append(np.asarray(us, dtype=float).reshape(npt, -1) if np.size(us)
                     else np.zeros((npt, 0)))
            A.append(np.full(npt, c if kind == "boundary" else -1))
            Sg.append(np.full(npt, c if kind == "singular" else -1))
            Hd.append(np.broadcast_to(held, (npt, len(held))))
        T, Z, U = np.concatenate(T), np.concatenate(Z), np.concatenate(U)
        G = k.constraint_batch(T, Z, p).reshape(len(T), -1)
        A = np.concatenate(A)
        Sg, Hd = np.concatenate(Sg), np.concatenate(Hd)
        active = np.zeros((len(T), k.N_CONSTRAINTS), dtype=bool)
        for aid in set(A.tolist()) - {-1}:
            active[np.ix_(A == aid, list(k.arc_constraints(aid)))] = True
        return {"t": T, "z": Z, "u": U.reshape(len(T), -1), "g": G,
                "arc": A, "active": active, "singular": Sg,
                "held": Hd.reshape(len(T), k.N_SWITCHING),
                "junctions": np.array([s[2] for s in segs[1:]])}

    def constraint_violation(self, v, n_points=2001):
        """Per path constraint, the largest ``max(0, g)`` off its boundary
        arcs, or the largest bound violation of its boundary control on them."""
        tr = self.trajectory(v, n_points)
        return self._violations(tr)[0]

    def _max_violation(self, v, n_points=2001):
        tr = self.trajectory(v, n_points)
        per_constraint, _ = self._violations(tr)
        worst = [float(np.max(per_constraint, initial=0.0))]
        worst += self._singular_bound_violation(tr)
        return max(worst)

    def _bound_violation(self, tr, on):
        k, p = self.kernels, self.params
        idx = np.flatnonzero(on)
        if not len(idx):
            return 0.0
        lo, hi = k.control_bounds_batch(tr["t"][idx], tr["z"][idx], p)
        u = tr["u"][idx]
        return max(float(np.max(np.maximum(lo - u, u - hi), initial=0.0)), 0.0)

    def _singular_bound_violation(self, tr):
        return [self._bound_violation(tr, tr["singular"] == c)
                for kind, c, _ in self.arcs if kind.startswith("singular")]

    def _violations(self, tr):
        """Per constraint, the largest ``max(0, g)`` where it is not ridden (free
        arcs and other limits' arcs), raised to the bound violation of the
        controls where it is; and per boundary arc that bound violation."""
        k = self.kernels
        out = np.zeros(k.N_CONSTRAINTS)
        for c in range(k.N_CONSTRAINTS):
            off = ~tr["active"][:, c]
            if off.any():
                out[c] = max(float(tr["g"][off, c].max()), 0.0)
        bound = []
        for kind, c, _ in self.arcs:
            if kind != "boundary":
                continue
            worst = self._bound_violation(tr, tr["active"][:, c])
            bound.append(worst)
            out[c] = max(out[c], worst)
        return out, bound

    def diagnostics(self, v, n_points=401):
        """Checks of a solution beyond the residual.

        Returns a dict with ``free_arc_violation`` (per constraint, wherever it
        is not ridden: free arcs and other limits' arcs), ``touch_nu``
        (should be >= 0), ``boundary_pi``, and per boundary arc the range of
        its multiplier ``mu`` (should be >= 0) and of its controls along the
        arc, and ``boundary_bound_violation``: how far those controls leave
        their bounds (0 when they stay inside).

        For singular arcs: per arc the range of the singular control
        (``singular_u``), how far it leaves its bounds
        (``singular_bound_violation``, 0 inside), and the range of the
        Legendre-Clebsch coefficient ``-dS''/du`` (``singular_legendre``,
        should be >= 0). ``held_sign_violation`` is, per switching function
        with a singular arc, the largest ``S`` where the free arcs hold the
        upper bound or ``-S`` where they hold the lower one (should be <= 0:
        the bound held is the one the law would pick).
        """
        k, p = self.kernels, self.params
        tr = self.trajectory(v, n_points)
        arcs = self.unpack_arcs(v)
        free = np.zeros(k.N_CONSTRAINTS)
        for c in range(k.N_CONSTRAINTS):
            off = ~tr["active"][:, c]
            if off.any():
                free[c] = max(float(tr["g"][off, c].max()), 0.0)
        _, bound = self._violations(tr)
        out = {"free_arc_violation": free,
               "boundary_bound_violation": bound,
               "touch_nu": [a[1] for (kind, *_), a in zip(self.arcs, arcs) if kind == "touch"],
               "boundary_pi": [a[2] for (kind, *_), a in zip(self.arcs, arcs)
                               if kind == "boundary"],
               "boundary_mu": [], "boundary_mu_rise": [], "boundary_u": [],
               "singular_u": [], "singular_legendre": [],
               "singular_bound_violation": self._singular_bound_violation(tr),
               "held_sign_violation": {}}
        for kind, c, _ in self.arcs:
            if kind == "boundary":
                on = tr["active"][:, c]
                mu = []
                for ti, zi, aid in zip(tr["t"][on], tr["z"][on], tr["arc"][on]):
                    m_ = k.boundary_multiplier(aid, ti, zi, p)
                    mu.append(m_ if aid < k.N_CONSTRAINTS
                              else m_[list(k.arc_constraints(aid)).index(c)])
                out["boundary_mu"].append((min(mu), max(mu)))
                # mu(t) = int_t^{t_out} eta with eta >= 0 (order 1): it may not rise along an
                # arc. The largest rise within each stretch of riding c (several arcs of c are
                # separate stretches).
                idx = np.flatnonzero(on)
                rise = 0.0
                for run in np.split(np.arange(len(mu)), np.flatnonzero(np.diff(idx) > 1) + 1):
                    m_run = np.asarray(mu, dtype=float)[run]
                    if len(m_run):
                        rise = max(rise, float(np.max(m_run - np.minimum.accumulate(m_run))))
                out["boundary_mu_rise"].append(rise)
                out["boundary_u"].append((tr["u"][on].min(axis=0), tr["u"][on].max(axis=0)))
            elif kind.startswith("singular"):
                on = tr["singular"] == c
                lc = [k.singular_legendre(c, ti, zi, p)
                      for ti, zi in zip(tr["t"][on], tr["z"][on])]
                out["singular_legendre"].append((min(lc), max(lc)))
                out["singular_u"].append((tr["u"][on].min(axis=0), tr["u"][on].max(axis=0)))
        for c in self.frozen:
            on = np.flatnonzero(tr["held"][:, c] >= 0)
            worst = -np.inf
            for i in on:
                S = k.switching(tr["t"][i], tr["z"][i], p)[c]
                worst = max(worst, S if tr["held"][i, c] == 1 else -S)
            out["held_sign_violation"][c] = float(worst)
        return out

    # -- starting points ----------------------------------------------------

    @classmethod
    def from_penalty(cls, kernels, params, arcs, solution, penalty_params, **options):
        """A :class:`MultiArcShooting` and an initial guess, from a penalty solution.

        ``solution`` solves :class:`SingleShooting` at ``penalty_params`` (the
        same problem with a large penalty weight). Its crossings of ``g = 0``
        give the junction times: a boundary arc runs from the first to the
        last crossing of its violated interval (the penalty solution may dip
        back below the limit in between), and a touch sits at its middle. The
        costates come from ``solution``. The entry jump ``pi`` is fitted to
        the costates: integrating the boundary arc back from the penalty
        state at the exit gives ``lambda`` just after the entry, and the jump
        from the penalty ``lambda`` just before it is fitted to
        ``-dN/dx^T pi``. Only boundary arcs and touches are supported.

        Returns ``(shooting, v0)``.
        """
        shoot = cls(kernels, params, arcs, **options)
        if any(kind.startswith("singular") or kind == "switch" for kind, _, _ in shoot.arcs):
            raise ValueError("from_penalty supports boundary arcs and touches; for singular "
                             "arcs use from_smoothed")
        k = kernels
        z0 = solution.z0
        r = k.propagate(solution.t0, z0, solution.tf, penalty_params, **{
            key: val for key, val in options.items() if key in ("method", "rtol", "atol")})
        times, index = r["constraint_times"], r["constraint_index"]
        n = k.N_STATES

        def state_at(t):
            return k.propagate(solution.t0, z0, t, penalty_params)["z"]

        # Per constraint, the violated intervals [entry, exit] of the penalty
        # solution, grouped into as many arcs as the structure has for it: a
        # penalized boundary arc can dip back below the limit, so separate
        # arcs at the longest feasible gaps.
        spans = {}
        for c in {c for _, c, _ in shoot.arcs}:
            mine = times[index == c]
            n_arcs = sum(1 for _, cc, _ in shoot.arcs if cc == c)
            if len(mine) < 2 * n_arcs or len(mine) % 2:
                raise ValueError(f"the penalty solution crosses {k.CONSTRAINT_NAMES[c]!r} "
                                 f"{len(mine)} times; the structure needs {n_arcs} violated "
                                 "intervals")
            entries, exits = mine[0::2], mine[1::2]
            gaps = entries[1:] - exits[:-1]
            cuts = np.sort(np.argsort(gaps)[::-1][:n_arcs - 1])
            bounds = np.concatenate([[-1], cuts, [len(entries) - 1]])
            spans[c] = [(entries[bounds[i] + 1], exits[bounds[i + 1]]) for i in range(n_arcs)]
        used = {c: 0 for c in spans}

        values = []
        for kind, c, q in shoot.arcs:
            a, b = spans[c][used[c]]
            used[c] += 1
            if kind == "touch":
                tc = 0.5 * (a + b)
                _, Nx, _, _ = k.tangency_gradient(c, tc, state_at(tc), params)
                jump = state_at(a)[n:] - state_at(b)[n:]
                nu = np.linalg.lstsq(Nx[:1].T, jump, rcond=None)[0][0]
                values.append((tc, nu))
                continue
            za = state_at(a)
            back = k.propagate_boundary(c, b, state_at(b), a, params)["z"]
            _, Nx, _, _ = k.tangency_gradient(c, a, za, params)
            pi = np.linalg.lstsq(Nx.T, za[n:] - back[n:], rcond=None)[0]
            values.append((a, b, pi))
        return shoot, shoot.pack_arcs(solution.v, values)

    @classmethod
    def from_smoothed(cls, kernels, params, arcs, base, t, u, *, margin=0.02, **options):
        """A :class:`MultiArcShooting` and an initial guess, from a smoothed control history.

        ``t`` and ``u`` (len, NU) sample the control of a smoothed version of
        the problem: ``eps u^2 / 2`` added to the running cost, with the same
        states, bounds and boundary conditions, so its control is clipped
        rather than bang-bang. ``base`` is its solution's
        :class:`SingleShooting` unknowns (``ShootingSolution.v``); the
        unknowns of the two problems match.

        Per control with a singular arc, each sample is at its upper bound,
        at its lower bound (within ``margin`` of the range) or between. The
        longest stretches between bounds, as many as the structure has
        singular arcs of that control, give their entry and exit times. The
        switches are where the control crosses mid-range outside them.
        Only singular arcs and switches are supported.

        Returns ``(shooting, v0)``.
        """
        shoot = cls(kernels, params, arcs, **options)
        if any(kind in ("boundary", "touch") for kind, _, _ in shoot.arcs):
            raise ValueError("from_smoothed supports singular arcs and switches; for boundary "
                             "arcs use from_penalty")
        k = kernels
        t = np.asarray(t, dtype=float).reshape(-1)
        u = np.asarray(u, dtype=float).reshape(len(t), -1)
        x = np.zeros(k.N_Z)
        found = {}
        for c in shoot.frozen:
            sw = k.system.switching_functions[c]
            j = list(k.system.controls).index(sw.control)
            lo, hi = k.control_bounds(t[0], x, shoot.params)
            lo, hi = lo[j], hi[j]
            between = (u[:, j] > lo + margin * (hi - lo)) & (u[:, j] < hi - margin * (hi - lo))
            # Runs of samples between the bounds: [start, stop) index pairs.
            edges = np.flatnonzero(np.diff(np.concatenate([[0], between.astype(int), [0]])))
            runs = list(zip(edges[0::2], edges[1::2]))
            n_sing = sum(1 for kind, cc, _ in shoot.arcs if kind == "singular" and cc == c)
            if len(runs) < n_sing:
                raise ValueError(f"the smoothed control {sw.control} leaves its bounds "
                                 f"{len(runs)} times; the structure has {n_sing} singular arcs")
            longest = sorted(sorted(runs, key=lambda r: t[r[1] - 1] - t[r[0]])[::-1][:n_sing])
            singular = [(t[max(a - 1, 0)], t[min(b, len(t) - 1)]) for a, b in longest]
            mid = 0.5 * (lo + hi)
            side = u[:, j] > mid
            crossings = []
            for i in np.flatnonzero(side[1:] != side[:-1]):
                if any(t[a] <= t[i] <= t[b - 1] for a, b in longest):
                    continue
                s = (mid - u[i, j]) / (u[i + 1, j] - u[i, j])
                crossings.append(t[i] + s * (t[i + 1] - t[i]))
            found[c] = (singular, crossings)
        values = []
        used = {c: [0, 0] for c in found}
        for kind, c, _ in shoot.arcs:
            singular, crossings = found[c]
            if kind == "singular":
                values.append(singular[used[c][0]])
                used[c][0] += 1
            else:
                if used[c][1] >= len(crossings):
                    name = k.system.switching_functions[c].control
                    raise ValueError(f"the smoothed control {name} has {len(crossings)} "
                                     "switches outside its singular arcs; the structure "
                                     "needs more")
                values.append(crossings[used[c][1]])
                used[c][1] += 1
        return shoot, shoot.pack_arcs(base, values)


def parameter_continuation(kernels, params, name, values, v0, *, shooting_options=None,
                           solve_options=None, **continuation_options):
    """:func:`continuation` in one runtime parameter, such as a penalty weight.

    Builds a :class:`SingleShooting` at ``params`` with parameter ``name``
    (or index) set to each value in turn, solving from the previous solution.
    ``v0`` must solve the system at ``params`` as given. Returns the list of
    ``(value, ShootingSolution)``.
    """
    params = np.asarray(params, dtype=float).reshape(-1).copy()
    i = list(kernels.param_names).index(name) if isinstance(name, str) else int(name)
    shooting_options = dict(shooting_options or {})
    solve_options = dict(solve_options or {})

    def solve_at(value, guess):
        p = params.copy()
        p[i] = value
        return SingleShooting(kernels, p, **shooting_options).solve(guess, **solve_options)

    return continuation(solve_at, params[i], values, v0, **continuation_options)


def continuation(solve_at, start, values, v0, *, min_step=1e-7, shrink=0.5, max_solves=2000):
    """Natural-parameter continuation from a solution ``v0`` at ``start``.

    ``solve_at(value, guess)`` returns a :class:`ShootingSolution` (or any
    object with ``v`` and ``success``) and is called for each target in
    ``values``, warm-started from the last solution. When it fails, a target
    partway (``shrink``) from the last solved value is inserted. Raises
    ``RuntimeError`` when that step falls below ``min_step`` (relative), or
    after ``max_solves`` calls (a path that creeps forward in ever smaller
    steps is stalled too). Returns the list of ``(value, solution)``; the last entry is at
    ``values[-1]``.
    """
    path = []
    v, current = np.asarray(v0, dtype=float), start
    targets = list(values)
    i = solves = 0
    while i < len(targets):
        target = targets[i]
        if solves >= max_solves:
            raise RuntimeError(f"continuation stalled at {current} after {solves} solves")
        solves += 1
        sol = solve_at(target, v)
        if sol.success:
            path.append((target, sol))
            v, current = sol.v, target
            i += 1
            continue
        mid = current + shrink * (target - current)
        if abs(mid - current) < min_step * max(1.0, abs(current)):
            raise RuntimeError(f"continuation stalled at {current} "
                               f"(residual {getattr(sol, 'residual_norm', float('nan')):.2e})")
        targets.insert(i, mid)
    return path
