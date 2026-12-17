"""NumPy callables for a :class:`~auto_optimal_control.pontryagin.PontryaginSystem`.

This is a reference implementation built with :func:`sympy.lambdify`: a quick
way to evaluate and integrate the necessary conditions with
fast-numerical-integration's ``solve_ivp``, and the oracle the generated C
kernels will be tested against. It runs in Python, so the integrator holds the
GIL.

Every function takes the augmented state ``z = [x, lambda]`` and the parameter
vector ``p``, in the orders of ``system.z`` and ``system.params``.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from hybrid_variational_compiler import Outlined
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.system import PontryaginSystem


def _vector(fn: Callable[..., ArrayLike]) -> Callable[..., NDArray[np.float64]]:
    def wrapped(*args: float | NDArray[np.float64] | Sequence[float]) -> NDArray[np.float64]:
        return np.array(fn(*args), dtype=np.float64).reshape(-1)
    return wrapped


class NumericSystem:
    """Lambdified necessary conditions."""

    def __init__(self, system: "PontryaginSystem") -> None:
        if any(c.expr.has(Outlined) for c in system.path_constraints):
            raise ValueError("NumericSystem is a reference for small problems; these path "
                             "constraints are on a tape (derive(..., outline_above=None) "
                             "keeps them symbolic)")
        self.system = system
        t, z, p = system.time, list(system.z), list(system.params)
        bc = system.boundary
        args = (t, z, p)

        def lam(exprs: Iterable[sp.Expr]) -> Callable[..., NDArray[np.float64]]:
            return _vector(sp.lambdify(args, list(exprs), modules="numpy"))

        self._rhs = lam(system.dynamics)
        self._control = lam(system.control_law[u] for u in system.controls)
        self._switching = lam(sw.expr for sw in system.switching_functions)
        self._hamiltonian = sp.lambdify(args, system.hamiltonian, modules="numpy")
        self._cost_rate = sp.lambdify(args, system.running_cost, modules="numpy")

        tf_free = system.problem.free_final_time
        tf = bc.tf if tf_free else sp.Dummy("t_f")
        bc_args = (list(bc.x0 + bc.lam0), list(bc.xf + bc.lamf), list(bc.nu), tf, p)
        self._residual = _vector(sp.lambdify(bc_args, list(bc.residuals), modules="numpy"))
        self._t0 = sp.lambdify([p], bc.t0, modules="numpy")
        self._tf = None if tf_free else sp.lambdify([p], bc.tf, modules="numpy")

    @property
    def n(self) -> int:
        """Number of states (``z`` has ``2 n`` entries)."""
        return len(self.system.states)

    def rhs(
        self, t: float, z: NDArray[np.float64], p: ArrayLike = (),
    ) -> NDArray[np.float64]:
        """The derivative ``z' = F(t, z, p)``.

        Parameters
        ----------
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        NDArray[np.float64]
            ``z'``.
        """
        return self._rhs(t, z, p)

    def control(
        self, t: float, z: ArrayLike, p: ArrayLike = (),
    ) -> NDArray[np.float64]:
        """Optimal control ``u*(t, z, p)``, in the order of ``system.controls``.

        Parameters
        ----------
        t : float
            Time.
        z : ArrayLike
            States and costates.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        NDArray[np.float64]
            The controls.
        """
        return self._control(t, z, p)

    def switching(
        self, t: float, z: NDArray[np.float64], p: ArrayLike = (),
    ) -> NDArray[np.float64]:
        """Switching-function values, in the order of ``system.switching_functions``.

        Parameters
        ----------
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        NDArray[np.float64]
            One value per switching function.
        """
        return self._switching(t, z, p)

    def hamiltonian(self, t: float, z: NDArray[np.float64], p: ArrayLike = ()) -> float:
        """The Hamiltonian at the optimal control.

        Parameters
        ----------
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        float
            Its value.
        """
        return float(self._hamiltonian(t, z, p))

    def cost_rate(self, t: float, z: NDArray[np.float64], p: ArrayLike = ()) -> float:
        """Running cost ``L`` at ``u*``.

        Parameters
        ----------
        t : float
            Time.
        z : NDArray[np.float64]
            States and costates.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        float
            Its value.
        """
        return float(self._cost_rate(t, z, p))

    def residual(
        self,
        z0: NDArray[np.float64],
        zf: NDArray[np.float64],
        nu: NDArray[np.float64] | Sequence[int] = (),
        tf: float = np.nan,
        p: ArrayLike = (),
    ) -> NDArray[np.float64]:
        """Boundary-condition residuals; ``tf`` is used only when the final time is free.

        Parameters
        ----------
        z0 : NDArray[np.float64]
            States and costates at the initial time.
        zf : NDArray[np.float64]
            States and costates at the final time.
        nu : NDArray[np.float64] | Sequence[int], default ()
            Multipliers of the terminal constraints.
        tf : float, default np.nan
            Final time.
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        NDArray[np.float64]
            The residuals, zero at a solution.
        """
        return self._residual(z0, zf, nu, tf, p)

    def initial_time(self, p: ArrayLike = ()) -> float:
        """The initial time.

        Parameters
        ----------
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        float
            Its value.
        """
        return float(self._t0(p))

    def final_time(self, p: ArrayLike = ()) -> float | None:
        """The fixed final time, or ``None`` when it is free.

        Parameters
        ----------
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        float | None
            Its value.
        """
        return None if self._tf is None else float(self._tf(p))

    def ode(self, p: ArrayLike = ()) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
        """``fun(t, z)`` for ``solve_ivp``, with the parameters bound.

        Parameters
        ----------
        p : ArrayLike, default ()
            Parameter values.

        Returns
        -------
        Callable[[float, NDArray[np.float64]], NDArray[np.float64]]
            The right-hand side.
        """
        pa = np.asarray(p, dtype=np.float64)
        rhs = self._rhs
        return lambda t, z: rhs(t, z, pa)

    def switching_events(
        self, p: ArrayLike = (), terminal: bool = False, direction: float = 0.0,
    ) -> "list[SwitchingEvent]":
        """One scipy-style event callable per switching function.

        Parameters
        ----------
        p : ArrayLike, default ()
            Parameter values.
        terminal : bool, default False
            Stop the integration at a switch.
        direction : float, default 0.0
            Which zero crossings count (0: both).

        Returns
        -------
        list[SwitchingEvent]
            The events.
        """
        pa = np.asarray(p, dtype=np.float64)
        return [SwitchingEvent(self._switching, k, pa, terminal, direction)
                for k in range(len(self.system.switching_functions))]


class SwitchingEvent:
    """A scipy-style event: switching function ``k`` at ``(t, z)``, with the ``terminal``
    and ``direction`` that ``solve_ivp`` reads off an event."""

    def __init__(
        self,
        switching: Callable[[float, NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        k: int,
        p: NDArray[np.float64],
        terminal: bool,
        direction: float,
    ) -> None:
        self._switching, self._k, self._p = switching, k, p
        self.terminal, self.direction = terminal, direction

    def __call__(self, t: float, z: NDArray[np.float64]) -> float:
        """The switching function's value."""
        return float(self._switching(t, z, self._p)[self._k])
