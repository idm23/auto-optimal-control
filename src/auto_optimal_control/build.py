"""Compile the generated C kernels into an importable module, with a cache.

:func:`build_kernels` prints a :class:`~auto_optimal_control.pontryagin.PontryaginSystem`
as C (:mod:`auto_optimal_control.codegen`) and adds a Cython wrapper that plugs
the kernels into fast-numerical-integration's GIL-free C API. It compiles both
and returns :class:`Kernels`.

Builds are cached by a hash of the generated code and of the toolchain
(Python, Cython, FNI's ``.pxd``). The first build of a problem takes a few
seconds; later calls, in this process or another, load the cached module.
The cache lives in ``$AUTO_OPTIMAL_CONTROL_CACHE``, or else
``$XDG_CACHE_HOME/auto-optimal-control`` (``~/.cache/auto-optimal-control``).

A C compiler is required, as for any Cython extension.
"""

import hashlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import fast_numerical_integration
import numpy as np
import sympy as sp
from fast_numerical_integration.integrators import EventFunction, solve_hybrid
from fast_numerical_integration.results import DenseSolveSuccess
from hybrid_variational_compiler import Outlined
from hybrid_variational_compiler.rewrite import Rewriter, RewriteSettings, available
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.codegen import c_identifier, generate_c
from auto_optimal_control.expressions import substitute
from auto_optimal_control.kernel_types import (
    AnyPropagation,
    ArcDynamicsType,
    ArcEventType,
    ArcFailure,
    BatchPropagation,
    DynamicsType,
    EventType,
    Floats,
    FreePropagationResult,
    HeldDynamicsType,
    PropagationResult,
    ResidualJacobian,
)

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodName

    from auto_optimal_control.pontryagin import PontryaginSystem

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("wrapper_template.pyx")

_SETUP = '''\
import os

from concurrent.futures import ThreadPoolExecutor

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

MOD = {mod!r}
FNI_INCLUDE = {fni_include!r}
# As in fast-numerical-integration: no FMA contraction, so results do not
# depend on the compiler's choice to fuse multiply-adds. The kernels are the hot code. The
# wrapper is mostly argument handling, megabytes of it, and takes far longer to optimize than
# the kernels of a small problem; -O1 solves as fast as -O3, where -O0 does not. No debug info:
# Python's own flags would ask for it.
if os.name == "nt":
    KERNELS, WRAPPER = ["/O2", "/fp:precise"], ["/O1", "/fp:precise"]
else:
    KERNELS = ["-O3", "-g0", "-ffp-contract=off"]
    WRAPPER = ["-O1", "-g0", "-ffp-contract=off"]


class Build(build_ext):
    """The kernels with their own flags, alongside the wrapper."""

    def build_extension(self, ext):
        compiler, link = self.compiler, self.compiler.link_shared_object
        with ThreadPoolExecutor(1) as pool:
            kernels = pool.submit(compiler.compile, [MOD + "_kernels.c"],
                                  output_dir=self.build_temp, extra_postargs=KERNELS)
            compiler.link_shared_object = lambda objects, *args, **kwargs: link(
                [*objects, *kernels.result()], *args, **kwargs)
            super().build_extension(ext)


ext = Extension(MOD, [MOD + ".pyx"], extra_compile_args=WRAPPER)
setup(
    name=MOD,
    ext_modules=cythonize([ext], include_path=[FNI_INCLUDE], quiet=True,
                          compiler_directives={{"language_level": 3}}),
    cmdclass={{"build_ext": Build}},
    script_args=["build_ext", "--inplace"],
)
'''


class _OfParams(Protocol):
    """A lambdified expression of the parameters' values."""

    def __call__(self, *values: float) -> ArrayLike: ...


class _Evaluate(Protocol):
    """Expressions' values at the parameters' values (:func:`_lambdify`)."""

    def __call__(self, *values: float) -> NDArray[np.float64]: ...


def _lambdify(params: Sequence[sp.Symbol], exprs: Sequence[sp.Expr]) -> _Evaluate:
    """``sp.lambdify(params, exprs)``, or, when the expressions use graph steps
    (:class:`Outlined`, as a mean start's do), their evaluation on that graph, the last
    parameters' values remembered. Either gives the values as one array."""
    graphs = {node.graph for e in exprs for node in e.atoms(Outlined)}
    if not graphs:
        lambdified = sp.lambdify(params, list(exprs), modules="numpy")

        def numeric(*values: float) -> NDArray[np.float64]:
            return np.array(lambdified(*values), dtype=float).reshape(len(exprs))
        return numeric
    if len(graphs) > 1:
        raise ValueError("the initial state's graph steps belong to more than one graph")
    (graph,) = graphs
    ids = [graph.from_sympy(e) for e in exprs]
    names = [str(q) for q in params]
    memo: dict[tuple[float, ...], NDArray[np.float64]] = {}

    def on_graph(*values: float) -> NDArray[np.float64]:
        key = tuple(float(v) for v in values)
        if key not in memo:
            memo.clear()
            memo[key] = np.array(graph.evaluate(ids, dict(zip(names, key, strict=True))), dtype=float)
        return memo[key].copy()
    return on_graph


class BuildError(RuntimeError):
    """The generated kernels failed to compile; the message holds the build log."""


def cache_root() -> Path:
    env = os.environ.get("AUTO_OPTIMAL_CONTROL_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "auto-optimal-control"


def _fni_include() -> str:
    return str(Path(fast_numerical_integration.__file__).parent.parent)


def _encode_sets(pmp: "PontryaginSystem") -> bytes:
    """The sets of limits ridden at once as one bytes literal: each set's constraint
    indices, the sets separated by 255. A tuple of tuples written out in the module's
    source costs the C compiler memory in proportion to its length (a six-joint arm
    with rate limits has about 94,000 sets); a bytes constant costs nearly nothing."""
    if len(pmp.path_constraints) >= 255:
        raise ValueError("at most 254 path constraints: sets of limits are encoded in bytes")
    return b"\xff".join(bytes(idx) for idx, _ in pmp.boundary_sets)


def _render_wrapper(pmp: "PontryaginSystem", prefix: str, header_name: str, macros: Mapping[str, int]) -> str:
    params = tuple(s.name for s in pmp.params)
    values = {
        "name!r": repr(pmp.problem.name),
        "header": header_name,
        "P": prefix,
        "param_names": repr(params),
        "constraint_names": repr(tuple(c.name for c in pmp.path_constraints)),
        "constraint_orders": repr(tuple(c.order for c in pmp.path_constraints)),
        "exact_arcs": repr(tuple(c.boundary is not None for c in pmp.path_constraints)),
        "singular_arcs": repr(tuple(a is not None for a in pmp.singular_arcs)),
        "boundary_sets": repr(_encode_sets(pmp)),
        "NC1": str(max(macros["NC"], 1)),
        "NM1": str(max(macros["NM"], 1)),
        "NK1": str(max(macros["NK"], 1)),
        "NH1": str(max(macros["NH"], 1)),
        "free_tf": repr(bool(macros["FREE_TF"])),
        "NP1": str(max(macros["NP"], 1)),
        "NSW1": str(max(macros["NSW"], 1)),
        "NNU1": str(max(macros["NNU"], 1)),
    }
    values.update({k: str(v) for k, v in macros.items()})
    text = _TEMPLATE.read_text()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _fingerprint(*texts: str) -> str:
    h = hashlib.sha256()
    pxd = Path(fast_numerical_integration.__file__).with_name("integrators.pxd")
    for part in (*texts, pxd.read_text(), importlib.metadata.version("Cython"), sys.version, platform.machine(),
                 platform.system()):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _find_extension(directory: str | Path, mod: str) -> str | None:
    hits = [*sorted(Path(directory).glob(mod + "*.so")), *sorted(Path(directory).glob(mod + "*.pyd"))]
    return str(hits[0]) if hits else None


def _compile(directory: str, mod: str, files: Mapping[str, str], verbose: bool) -> None:
    for fname, text in files.items():
        Path(directory, fname).write_text(text)
    proc = subprocess.run([sys.executable, "setup.py"], cwd=directory, capture_output=True,
                          text=True)
    if verbose:
        logger.info('%s\n%s', proc.stdout, proc.stderr)
    if proc.returncode != 0 or _find_extension(directory, mod) is None:
        log = (proc.stdout + "\n" + proc.stderr)[-8000:]
        raise BuildError(f"building {mod} failed in {directory}:\n{log}")


def _load(mod: str, path: str) -> ModuleType:
    if mod in sys.modules:
        return sys.modules[mod]
    spec = importlib.util.spec_from_file_location(mod, path)
    if spec is None or spec.loader is None:
        raise BuildError(f"{path} is not a loadable extension module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[mod] = module
    return module


#: The rewrites the kernels' C gets by default
#: (:class:`hybrid_variational_compiler.rewrite.RewriteSettings`).
DEFAULT_REWRITE = RewriteSettings()


def build_kernels(
    pmp: "PontryaginSystem",
    name: str | None = None,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    verbose: bool = False,
    rewrite: RewriteSettings | None = DEFAULT_REWRITE,
) -> "Kernels":
    """Generate, compile (or load from the cache) and return the kernels of ``pmp``.

    With ``rewrite`` (None: off) the graph steps are printed by the cheaper programs
    equality saturation finds (:mod:`hybrid_variational_compiler.rewrite`; nothing is
    rewritten where egglog is not installed). That takes minutes on a large problem,
    so the cache is keyed on the plain C and the settings, and the rewrites run only
    when the kernels are compiled.
    """
    ident = c_identifier(name or pmp.problem.name)
    prefix, header, source, macros = generate_c(pmp, ident)
    probe = "aoc_" + ident
    wrapper = _render_wrapper(pmp, prefix, probe + "_kernels.h", macros)
    key = _fingerprint(header, source, wrapper, _SETUP, "" if rewrite is None else rewrite.fingerprint())
    mod = f"aoc_{ident}_{key[:16]}"
    header_name = mod + "_kernels.h"
    wrapper = wrapper.replace(probe + "_kernels.h", header_name)

    root = Path(cache_dir) if cache_dir is not None else cache_root()
    root.mkdir(parents=True, exist_ok=True)
    final = root / mod
    path = None if force else _find_extension(final, mod)
    if path is not None and (final / f"{mod}_kernels.c").exists():
        source = (final / f"{mod}_kernels.c").read_text()       # the C that was compiled
    if path is None and rewrite is not None and available():
        rewritten = generate_c(pmp, ident, Rewriter(rewrite))
        if rewritten[0] != prefix or rewritten[1] != header or rewritten[3] != macros:
            raise RuntimeError("rewriting changed the kernels' interface, not only their bodies")
        source = rewritten[2]
    source = source.replace("{header}", header_name)
    if path is None:
        if force and final.exists():
            shutil.rmtree(final)
        tmp = tempfile.mkdtemp(prefix=mod + ".", dir=root)
        try:
            _compile(tmp, mod, {
                mod + ".pyx": wrapper,
                header_name: header,
                mod + "_kernels.c": source,
                "setup.py": _SETUP.format(mod=mod, fni_include=_fni_include()),
            }, verbose)
            try:
                Path(tmp).rename(final)
            except OSError:              # another process finished first
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        path = _find_extension(final, mod)
        if path is None:
            raise BuildError(f"{mod} was built, but no extension module was found in {final}")
    module = _load(mod, path)
    return Kernels(pmp, module, prefix, header, source, Path(path))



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
    """The running cost summed over propagations made with ``cost=True``. Raises
    ValueError on a failed propagation, which has none."""
    total = 0.0
    for r in records:
        if isinstance(r, ArcFailure):
            raise ValueError(f"a failed propagation carries no running cost ({r.reason.name})")
        cost = r.cost
        if cost is None:
            raise ValueError("a propagation made without cost=True carries no running cost")
        total += cost
    return total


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

    #: The control matrix ``G = df/du`` as a function of the parameters, and its shape,
    #: when it is free of the states and controls (else None). Set on first use, by
    #: :meth:`~auto_optimal_control.shooting.MultiArcShooting._control_matrix`.
    _control_matrix_fn: "tuple[_OfParams, tuple[int, int]] | None"

    if TYPE_CHECKING:
        # The generated module's names (wrapper_template.pyx), found by __getattr__.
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

        def rhs(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def rhs_arc(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def dfdt(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def jacobian(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def dfdp(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def control_gradient(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def constraint_acceleration(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[float, Floats]: ...
        def control(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def control_bounds(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> tuple[Floats, Floats]: ...
        def hamiltonian(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float: ...
        def cost_rate(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float: ...
        def switching(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def switching_gradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats]: ...
        def constraint(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def constraint_rate(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def kinks(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
        ) -> Floats: ...
        def modes(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def initial_arc(self, t: float, z: ArrayLike, params: ArrayLike | None = None) -> NDArray[np.intc]: ...
        def residual(
            self, z0: ArrayLike, zf: ArrayLike, nu: ArrayLike | None = None, tf: float = np.nan,
            params: ArrayLike | None = None,
        ) -> Floats: ...
        def residual_jacobian(
            self, z0: ArrayLike, zf: ArrayLike, nu: ArrayLike | None = None, tf: float = np.nan,
            params: ArrayLike | None = None,
        ) -> ResidualJacobian: ...
        def stm_jump(
            self, k: int, t: float, y: ArrayLike, params: ArrayLike | None = None, arc: ArrayLike | None = None,
            param_sensitivity: bool = False,
        ) -> Floats: ...
        def propagate(
            self, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *, stm: bool = False,
            param_sensitivity: bool = False, cost: bool = False, arc: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
            first_step: float | None = None, max_step: float = np.inf, max_switches: int = 10000,
            terminate: bool | str | int | Sequence[str | int] = False, n_interior: int = 4,
            constraint_events: bool = True, frozen: Sequence[int] = (), max_nfev: int = 0,
            stm_rtol: float | None = None, sparse_stm: bool = True,
        ) -> FreePropagationResult: ...
        def propagate_batch(
            self, t0: ArrayLike, z0: ArrayLike, t1: ArrayLike, params: ArrayLike | None = None, *,
            stm: bool = False, param_sensitivity: bool = False, cost: bool = False, arc: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
            first_step: float | None = None, max_step: float = np.inf, max_switches: int = 64, n_threads: int = 1,
            terminate: bool | str | int | Sequence[str | int] = False, n_interior: int = 4,
        ) -> BatchPropagation: ...
        def arc_constraints(self, c: int) -> tuple[int, ...]: ...
        def boundary_set(self, constraints: Sequence[int | str]) -> int: ...
        def sample_boundary(
            self, c: int, ta: float, tb: float, za: ArrayLike, t_eval: ArrayLike, params: ArrayLike | None = None,
            method: "MethodName" = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
        ) -> tuple[Floats, Floats]: ...
        def boundary_rhs(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_jacobian(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_dfdt(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_dfdp(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_control(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_multiplier(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> float | Floats: ...
        def constraint_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def control_bounds_batch(
            self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]: ...
        def control_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def hamiltonian_batch(self, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def boundary_control_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats: ...
        def boundary_multiplier_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats: ...
        def boundary_multiplier_rate_batch(
            self, c: int, t: ArrayLike, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats: ...
        def boundary_multiplier_gradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]: ...
        def hamiltonian_gradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, boundary: int | None = None,
        ) -> tuple[float, Floats]: ...
        def boundary_hamiltonian(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float: ...
        def tangency(self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def tangency_gradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats, Floats]: ...
        def tangency_pgradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]: ...
        def hamiltonian_pgradient(
            self, t: float, z: ArrayLike, params: ArrayLike | None = None, boundary: int | None = None,
        ) -> Floats: ...
        def boundary_multiplier_pgradient(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> Floats: ...
        def tangency_first(
            self, c: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats]: ...
        def rate_corner(self, ride: int, c: int, t: float, z: ArrayLike, params: ArrayLike, g: Floats) -> bool: ...
        def interior_controls(
            self, side: int | None, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> bool: ...
        def propagate_boundary(
            self, c: int, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *,
            stm: bool = False, cost: bool = False, method: "MethodName" = "DOP853", rtol: float = 1e-10,
            atol: float = 1e-12, first_step: float | None = None, max_step: float = np.inf, max_nfev: int = 0,
            stm_rtol: float | None = None, held_events: bool = False, max_held_resets: int = 64,
            tangent_rtol: float | None = None, tangent_depth: int = 4, tangent_order: int = 6,
            held_interior: int = 0, param_sensitivity: bool = False,
        ) -> PropagationResult: ...
        def singular_rhs(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def singular_jacobian(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def singular_control(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> Floats: ...
        def singular_hamiltonian(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float: ...
        def singular_legendre(self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None) -> float: ...
        def singular_junction(
            self, k: int, t: float, z: ArrayLike, params: ArrayLike | None = None,
        ) -> tuple[Floats, Floats, Floats]: ...
        def propagate_singular(
            self, k: int, t0: float, z0: ArrayLike, t1: float, params: ArrayLike | None = None, *,
            stm: bool = False, cost: bool = False, method: "MethodName" = "DOP853", rtol: float = 1e-10,
            atol: float = 1e-12, first_step: float | None = None, max_step: float = np.inf, max_nfev: int = 0,
        ) -> PropagationResult: ...

    def __init__(
        self, system: "PontryaginSystem", module: ModuleType, prefix: str, header: str, source: str, path: Path,
    ) -> None:
        self.system = system
        self.module = module
        self.prefix = prefix
        self.header = header
        self.source = source
        self.path = path
        self._initial_state_fn: _Evaluate | None = None
        self._start_gradients_fn: _Evaluate | None = None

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
        return self.PARAM_NAMES

    def write_c(self, directory: Path) -> tuple[Path, Path]:
        """Write the plain-C kernels (``<prefix>kernels.h`` / ``.c``) to ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = self.prefix + "kernels"
        source = self.source.replace(f'#include "{self.module.__name__}_kernels.h"',
                                     f'#include "{stem}.h"')
        (directory / f"{stem}.h").write_text(self.header)
        (directory / f"{stem}.c").write_text(source)
        return directory / f"{stem}.h", directory / f"{stem}.c"

    def initial_state(self, params: ArrayLike = ()) -> NDArray[np.float64]:
        """The fixed initial state, with NaN for free components."""
        # A solve asks often (every shooting built), and subs is slow even on a symbol,
        # so the expressions are compiled once, on first use.
        if self._initial_state_fn is None:
            problem = self.system.problem
            exprs = [substitute(sp.sympify(problem.initial_state[s]), {problem.time: problem.initial_time})
                     if s in problem.initial_state else sp.nan for s in self.system.states]
            self._initial_state_fn = _lambdify(list(self.system.params), exprs)
        values = np.asarray(params, dtype=float).reshape(-1)
        return self._initial_state_fn(*values)

    def start_gradients(
        self, params: ArrayLike = (),
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(dx0/dp (n, NP), dt0/dp (NP,), dtf/dp (NP,))``: how the fixed initial state and
        the initial and (fixed) final times move with the parameters, from the symbolic
        expressions (zero rows for free initial states; ``dtf/dp`` zero for a free final
        time)."""
        if self._start_gradients_fn is None:
            problem = self.system.problem
            ps = list(self.system.params)
            t0 = sp.sympify(problem.initial_time)
            rows = [substitute(sp.sympify(problem.initial_state[s]), {problem.time: t0})
                    if s in problem.initial_state else sp.Integer(0) for s in self.system.states]
            tf = sp.Integer(0) if self.FREE_FINAL_TIME else sp.sympify(problem.final_time)
            # dx0/dp row by row, then dt0/dp and dtf/dp: one array, split below
            exprs = [*(sp.diff(e, q) for e in rows for q in ps), *(sp.diff(t0, q) for q in ps),
                     *(sp.diff(tf, q) for q in ps)]
            self._start_gradients_fn = _lambdify(ps, exprs)
        n, np_ = len(self.system.states), len(self.system.params)
        values = np.asarray(params, dtype=float).reshape(-1)
        out = self._start_gradients_fn(*values) if np_ else np.zeros(0)
        return (out[:n * np_].reshape(n, np_), out[n * np_:(n + 1) * np_].copy(), out[(n + 1) * np_:].copy())

    def z0(
        self, lam0: NDArray[np.float64], params: Sequence[float] = (), x0: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """``[x0, lam0]``; ``x0`` defaults to the problem's fixed initial state."""
        x = self.initial_state(params) if x0 is None else np.asarray(x0, dtype=float)
        lam = np.asarray(lam0, dtype=float)
        if np.isnan(x).any():
            raise ValueError("x0 has free components; pass x0 explicitly")
        if x.shape != lam.shape:
            raise ValueError(f"x0 and lam0 must both have {len(self.system.states)} entries")
        return np.concatenate([x, lam])

    def switching_events(
        self, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> list[EventFunction]:
        """One native FNI event per switching function."""
        return [self.Switching(k, params, terminal, direction) for k in range(self.N_SWITCHING)]

    def constraint_events(
        self, params: ArrayLike | None = None, terminal: bool = False, direction: float = 0.0,
    ) -> list[EventFunction]:
        """One native FNI event per path constraint (value ``g``)."""
        return [self.Constraint(c, params, terminal, direction) for c in range(self.N_CONSTRAINTS)]

    def trajectory(
        self,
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

        Integrates like :func:`propagate`, as one FNI hybrid integration
        (``solve_hybrid`` on :class:`ArcDynamics`, with each mode function a
        guard whose reset map flips the arc). Then it samples the piecewise
        dense output at ``t_eval`` (default: ``n_points`` evenly spaced
        times). With ``terminate`` (as in :func:`propagate`) the integration
        stops at a violation and only the times reached are sampled.
        ``n_interior``, ``constraint_events`` and ``frozen`` are as in
        :func:`propagate`.

        Returns a dict with ``t``, ``z`` (len, NZ), ``u`` (len, NU), ``H``
        (len,), ``g`` (len, NC), ``switch_times``, ``switch_index``,
        ``constraint_times``, ``constraint_index`` and ``status`` (-4 if it
        stopped at a violation).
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
