"""The compiled kernels of one problem, as Python sees them."""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from fast_numerical_integration.integrators import EventFunction
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.kernels import sampled, start
from auto_optimal_control.kernels.kernel_types import (
    ArcDynamicsType,
    ArcEventType,
    BatchPropagation,
    DynamicsType,
    EventType,
    Floats,
    FreePropagationResult,
    HeldDynamicsType,
    PropagationResult,
    ResidualJacobian,
)
from auto_optimal_control.kernels.lambdified import Evaluate

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.kernels.lambdified import OfParams
    from auto_optimal_control.symbolic.system import PontryaginSystem


class Kernels:
    """Compiled kernels of one :class:`~auto_optimal_control.pontryagin.PontryaginSystem`.

    The generated module's functions are available as attributes (``rhs``,
    ``rhs_arc``, ``jacobian``, ``dfdp``, ``control``, ``hamiltonian``,
    ``cost_rate``, ``switching``, ``switching_gradient``, ``constraint``,
    ``modes``, ``constraint_rate``, ``initial_arc``, ``residual``,
    ``residual_jacobian``, ``stm_jump``, ``propagate``, ``propagate_batch``,
    for exact boundary arcs ``propagate_boundary``, ``boundary_rhs``,
    ``boundary_jacobian``, ``boundary_control``, ``boundary_multiplier``,
    ``boundary_hamiltonian``, ``hamiltonian_gradient``, ``tangency``,
    ``tangency_gradient``, and for singular arcs ``propagate_singular``,
    ``singular_rhs``, ``singular_jacobian``, ``singular_control``,
    ``singular_hamiltonian``, ``singular_legendre``, ``singular_junction``)
    and so are its FNI types (``Dynamics``, ``ArcDynamics``,
    ``BoundaryDynamics``, ``SingularDynamics``, ``Switching``,
    ``Constraint``, ``ConstraintRate``). All of them take ``z = [x, lambda]`` and
    the parameter vector in the orders of ``system.z`` and ``system.params``.
    """

    if TYPE_CHECKING:
        # The generated module's names (``kernels/wrapper``), found by __getattr__.
        N_STATES: int
        N_Z: int
        N_PARAMS: int
        N_CONTROLS: int
        N_SWITCHING: int
        N_CONSTRAINTS: int
        N_MODES: int
        N_KINKS: int
        N_MULTIPLIERS: int
        N_RESIDUALS: int
        N_PHI: int
        N_STM: int
        N_STM_PARAMS: int
        CONSTRAINT_NAMES: tuple[str, ...]
        CONSTRAINT_ORDERS: tuple[int, ...]
        EXACT_ARCS: tuple[bool, ...]
        SINGULAR_ARCS: tuple[bool, ...]
        BOUNDARY_SETS: tuple[tuple[int, ...], ...]
        PARAM_NAMES: tuple[str, ...]
        FREE_FINAL_TIME: bool
        STM_IS_SPARSE: bool
        STATUS_VIOLATED: int
        PHI_ENTRIES: NDArray[np.intc]
        Dynamics: DynamicsType
        ArcDynamics: ArcDynamicsType
        BoundaryDynamics: HeldDynamicsType
        SingularDynamics: HeldDynamicsType
        Switching: EventType
        Constraint: EventType
        ConstraintRate: ArcEventType
        Kink: ArcEventType

        def rhs(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``z' = F(t, z, p)`` at the optimal control."""
            ...
        def rhs_arc(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """``z'`` on an arc, each mode as the flags ``arc`` say."""
            ...
        def dfdt(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """``dF/dt`` at fixed ``z`` on an arc, shape (NZ,)."""
            ...
        def jacobian(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """``dF/dz`` on an arc, shape (NZ, NZ)."""
            ...
        def dfdp(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """``dF/dp`` on an arc, shape (NZ, NP)."""
            ...
        def control_gradient(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``du*/dz`` of the free control law, shape (NU, NZ)."""
            ...
        def constraint_acceleration(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[float, Floats]:
            """``d2g_c/dt2`` along the free flow, and its gradient in ``z``."""
            ...
        def control(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The optimal control ``u*(t, z, p)``."""
            ...
        def control_bounds(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> tuple[Floats, Floats]:
            """The controls' lower and upper bounds."""
            ...
        def hamiltonian(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float:
            """The Hamiltonian at the optimal control."""
            ...
        def cost_rate(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float:
            """The running cost ``L`` at the optimal control."""
            ...
        def switching(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The switching functions' values."""
            ...
        def switching_gradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats]:
            """The switching functions' derivatives ``dS/dt``, ``dS/dz`` and ``dS/dp``."""
            ...
        def constraint(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The path constraints' values ``g``."""
            ...
        def constraint_rate(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """``dg/dt`` on an arc."""
            ...
        def kinks(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats:
            """The kinks' guards on an arc."""
            ...
        def modes(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The mode functions' values: the switching functions, then ``-g`` per path constraint."""
            ...
        def initial_arc(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> NDArray[np.intc]:
            """The flags of the arc at ``(t, z)``: 1 where a mode function is negative."""
            ...
        def residual(
            self, z0: ArrayLike, zf: ArrayLike, nu: ArrayLike | None = None, tf: float = np.nan,
            params: ArrayLike | None = None,
        ) -> Floats:
            """The boundary conditions' residual."""
            ...
        def residual_jacobian(
            self, z0: ArrayLike, zf: ArrayLike, nu: ArrayLike | None = None, tf: float = np.nan,
            params: ArrayLike | None = None,
        ) -> ResidualJacobian:
            """The boundary conditions' derivatives, by argument."""
            ...
        def stm_jump(
            self, k: int, t: float, y: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
            param_sensitivity: bool = False,
        ) -> Floats:
            """The state and its transition matrix just after mode ``k`` switches."""
            ...
        def propagate(
            self, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *, stm: bool = False,
            param_sensitivity: bool = False, cost: bool = False, arc: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
            first_step: float | None = None, max_step: float = np.inf, max_switches: int = 10000,
            terminate: bool | str | int | Sequence[str | int] = False, n_interior: int = 4,
            constraint_events: bool = True, frozen: Sequence[int] = (), max_nfev: int = 0,
            stm_rtol: float | None = None, sparse_stm: bool = True,
        ) -> FreePropagationResult:
            """Integrate the free flow from ``t0`` to ``t1``, arc by arc."""
            ...
        def propagate_batch(
            self, t0: ArrayLike, z0: ArrayLike, t1: ArrayLike, params: ArrayLike | None = None, *,
            stm: bool = False, param_sensitivity: bool = False, cost: bool = False, arc: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
            first_step: float | None = None, max_step: float = np.inf, max_switches: int = 64, n_threads: int = 1,
            terminate: bool | str | int | Sequence[str | int] = False, n_interior: int = 4,
        ) -> BatchPropagation:
            """Integrate many free flows at once, over threads."""
            ...
        def arc_constraints(self, c: int) -> tuple[int, ...]:
            """The limits boundary arc ``c`` rides."""
            ...
        def boundary_set(self, constraints: Sequence[int | str]) -> int:
            """The id of the boundary arc that rides these limits at once."""
            ...
        def sample_boundary(
            self, c: int, ta: float, tb: float, za: ArrayLike, t_eval: ArrayLike, params: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
        ) -> tuple[Floats, Floats]:
            """A boundary arc's states and controls at ``t_eval``."""
            ...
        def boundary_rhs(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``z'`` riding boundary arc ``c``."""
            ...
        def boundary_jacobian(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``dF/dz`` riding boundary arc ``c``."""
            ...
        def boundary_dfdt(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``dF/dt`` at fixed ``z``, riding boundary arc ``c``."""
            ...
        def boundary_dfdp(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``dF/dp`` riding boundary arc ``c``."""
            ...
        def boundary_control(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The control that rides boundary arc ``c``."""
            ...
        def boundary_multiplier(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> float | Floats:
            """The multiplier ``mu`` of each limit boundary arc ``c`` rides."""
            ...
        def constraint_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The path constraints at many samples."""
            ...
        def control_bounds_batch(
            self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]:
            """The controls' bounds at many samples."""
            ...
        def control_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The optimal control at many samples."""
            ...
        def hamiltonian_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The Hamiltonian at many samples."""
            ...
        def boundary_control_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats:
            """The riding control at many samples."""
            ...
        def boundary_multiplier_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats:
            """The riding multipliers at many samples."""
            ...
        def boundary_multiplier_rate_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats:
            """The riding multipliers' rates at many samples."""
            ...
        def boundary_multiplier_gradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]:
            """The riding multipliers' derivatives ``dmu/dt`` and ``dmu/dz``."""
            ...
        def hamiltonian_gradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, boundary: int | None = None,
        ) -> tuple[float, Floats]:
            """``dH/dt`` and ``dH/dz``, free or riding arc ``boundary``."""
            ...
        def boundary_hamiltonian(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float:
            """The Hamiltonian riding boundary arc ``c``."""
            ...
        def tangency(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """A limit's tangency conditions ``N = (g, ..., g^(q-1))``."""
            ...
        def tangency_gradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats, Floats]:
            """The tangency conditions' first and second derivatives in ``t`` and ``x``."""
            ...
        def tangency_pgradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]:
            """The tangency conditions' derivatives in the parameters."""
            ...
        def hamiltonian_pgradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, boundary: int | None = None,
        ) -> Floats:
            """``dH/dp``, free or riding arc ``boundary``."""
            ...
        def boundary_multiplier_pgradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats:
            """The riding multipliers' derivatives in the parameters."""
            ...
        def tangency_first(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]:
            """The tangency conditions' first derivatives ``dN/dt`` and ``dN/dx``."""
            ...
        def rate_corner(self, ride: int, c: int, t: float, z: ArrayLike, params: ArrayLike, g: Floats) -> bool:
            """Whether arc ``ride``'s control holds a bound in every control that moves ``dg_c/dt``."""
            ...
        def interior_controls(
            self, side: int | None, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> bool:
            """Whether the control is strictly inside its bounds."""
            ...
        def propagate_boundary(
            self, c: int, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *,
            stm: bool = False, cost: bool = False, method: "MethodName" = "DOP853", rtol: float = 1e-10,
            atol: float = 1e-12, first_step: float | None = None, max_step: float = np.inf, max_nfev: int = 0,
            stm_rtol: float | None = None, held_events: bool = False, max_held_resets: int = 64,
            tangent_rtol: float | None = None, tangent_depth: int = 4, tangent_order: int = 6,
            held_interior: int = 0, param_sensitivity: bool = False,
        ) -> PropagationResult:
            """Integrate boundary arc ``c`` from ``t0`` to ``t1``."""
            ...
        def singular_rhs(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``z'`` on the singular arc of switching function ``k``."""
            ...
        def singular_jacobian(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """``dF/dz`` on a singular arc."""
            ...
        def singular_control(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats:
            """The control on a singular arc."""
            ...
        def singular_hamiltonian(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float:
            """The Hamiltonian on a singular arc."""
            ...
        def singular_legendre(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float:
            """A singular arc's Legendre-Clebsch coefficient, positive where it is optimal."""
            ...
        def singular_junction(
            self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats]:
            """The junction conditions ``(S, S')`` and their derivatives."""
            ...
        def propagate_singular(
            self, k: int, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *,
            stm: bool = False, cost: bool = False, method: "MethodName" = "DOP853", rtol: float = 1e-10,
            atol: float = 1e-12, first_step: float | None = None, max_step: float = np.inf, max_nfev: int = 0,
        ) -> PropagationResult:
            """Integrate the singular arc of switching function ``k``."""
            ...

    def __init__(
        self, system: "PontryaginSystem", module: ModuleType, prefix: str, header: str, source: str, path: Path,
    ) -> None:
        self.system = system
        self.module = module
        self.prefix = prefix
        self.header = header
        self.source = source
        self.path = path
        self._initial_state_fn: Evaluate | None = None
        self._start_gradients_fn: Evaluate | None = None

    @cached_property
    def constant_control_matrix(self) -> "tuple[OfParams, tuple[int, int]] | None":
        """The control matrix ``G = df/du`` as a function of the parameters, and its shape,
        when it is free of the states and controls (certificate C1), else None."""
        prob = self.system.problem
        g = sp.Matrix(prob.dynamics).jacobian(list(prob.controls))
        if any(e.free_symbols & (set(prob.states) | set(prob.controls)) for e in g):
            return None
        return sp.lambdify(list(self.system.params), g, "numpy"), g.shape

    def __getattr__(self, attr: str) -> object:
        # ``module`` itself is missing only from an object never initialised (one made
        # with ``__new__``); looking it up here would recurse.
        if attr.startswith("_") or attr == "module":
            raise AttributeError(attr)
        # Found once, then an instance attribute: a solve looks these up millions of
        # times, and the module's names do not change.
        value = getattr(self.module, attr)
        self.__dict__[attr] = value
        return value

    def __repr__(self) -> str:
        return f"<Kernels {self.module.__name__} at {self.path}>"

    @property
    def param_names(self) -> tuple[str, ...]:
        """The parameters' names."""
        return self.PARAM_NAMES

    def write_c(self, directory: Path) -> tuple[Path, Path]:
        """Write the plain-C kernels (``<prefix>kernels.h`` / ``.c``) to ``directory``.

        Parameters
        ----------
        directory : Path
            Where the files are written.

        Returns
        -------
        tuple[Path, Path]
            The header's and the source's paths.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = self.prefix + "kernels"
        source = self.source.replace(f'#include "{self.module.__name__}_kernels.h"',
                                     f'#include "{stem}.h"')
        (directory / f"{stem}.h").write_text(self.header)
        (directory / f"{stem}.c").write_text(source)
        return directory / f"{stem}.h", directory / f"{stem}.c"

    # -- where the arcs start, and the samples of one --
    initial_state = start.initial_state
    start_gradients = start.start_gradients
    z0 = start.full_start

    def switching_events(
        self, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> list[EventFunction]:
        """One native FNI event per switching function.

        Parameters
        ----------
        params : ArrayLike | None, default None
            Parameter values.
        terminal : bool, default False
            Stop the integration at the event.
        direction : float, default 0.0
            Which zero crossings count (0: both).

        Returns
        -------
        list[EventFunction]
            The events.
        """
        return [self.Switching(k, params, terminal, direction) for k in range(self.N_SWITCHING)]

    def constraint_events(
        self, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> list[EventFunction]:
        """One native FNI event per path constraint (value ``g``).

        Parameters
        ----------
        params : ArrayLike | None, default None
            Parameter values.
        terminal : bool, default False
            Stop the integration at the event.
        direction : float, default 0.0
            Which zero crossings count (0: both).

        Returns
        -------
        list[EventFunction]
            The events.
        """
        return [self.Constraint(c, params, terminal, direction) for c in range(self.N_CONSTRAINTS)]

    trajectory = sampled.trajectory
