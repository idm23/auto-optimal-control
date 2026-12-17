"""Stand-ins for a shooting and its structure: what the route's rules read, without a solve."""

import types
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control.arcs.layout import arc_layout
from auto_optimal_control.arcs.structure import NO_ARCS, ArcStructure
from auto_optimal_control.route import arc_values
from auto_optimal_control.route.log import Log
from auto_optimal_control.route.pipeline import default_pipelines
from auto_optimal_control.route.settings import Settings
from auto_optimal_control.route.solve import Solve
from auto_optimal_control.shooting import ArcTrajectory, MultiArcShooting, ShootingSolution, Tolerances

if TYPE_CHECKING:
    from auto_optimal_control.route.family import ProblemFamily

#: An unknowns vector for methods whose stubs never read it.
UNKNOWNS = np.zeros(0)


def structure_of(arcs: Sequence[tuple[str, int, int]], events: Sequence[tuple[str, int]]) -> ArcStructure:
    """The structure with these arcs and events, none of them at an end of the motion."""
    return ArcStructure(list(arcs), [()] * len(arcs), list(events), set(), set(), in_sequence=False, nested=False,
                        frozen={})


def bare_shooting(structure: ArcStructure = NO_ARCS) -> MultiArcShooting:
    """A multi-arc shooting with nothing built but its structure: the stubs around it answer for it."""
    shoot = MultiArcShooting.__new__(MultiArcShooting)
    shoot.t0 = 0.0
    shoot.layout = arc_layout(structure, n_base=0, n_states=1)
    return shoot


def solution(success: bool, residual_norm: float) -> ShootingSolution:
    """A solution that only reports whether it converged, and how closely."""
    z = np.zeros(0)
    return ShootingSolution(v=z, x0=z, lam0=z, nu=z, t0=0.0, tf=1.0, residual_norm=residual_norm,
                            success=success, nfev=0)


def sampled(
    t: NDArray[np.float64], z: NDArray[np.float64], arc: NDArray[np.int64] | None = None,
    active: NDArray[np.bool_] | None = None, u: NDArray[np.float64] | None = None,
) -> ArcTrajectory:
    """A stub trajectory with the samples a rule reads (the rest empty)."""
    n = len(t)
    return ArcTrajectory(t=t, z=z, u=np.zeros((n, 0)) if u is None else u, g=np.zeros((n, 0)),
                         arc=np.full(n, -1) if arc is None else arc,
                         active=np.zeros((n, 0), bool) if active is None else active,
                         singular=np.full(n, -1), held=np.zeros((n, 0), int), junctions=np.zeros(0))


def stub_solver(
    names: Sequence[str] = (), orders: Sequence[int] = (), kernels: object = None, **settings: bool | float | None,
) -> Solve:
    """A solve of a problem that only has limits (their names and orders), or the stand-in
    ``kernels``: nothing is derived or compiled. ``settings`` are changes to the defaults."""
    n = max(len(names), len(orders))
    kr = kernels or types.SimpleNamespace(
        CONSTRAINT_NAMES=tuple(names) or tuple(f"g{c}" for c in range(n)), CONSTRAINT_ORDERS=tuple(orders) or (1,) * n)
    family = cast("ProblemFamily", types.SimpleNamespace(kr=kr, nc=n, exact_kernels=kr, exact_params=np.asarray))
    return Solve(family=family, settings=replace(Settings(), **settings), options=Tolerances(rtol=1e-12, atol=1e-12),
                 params=np.zeros(0), pipelines=default_pipelines(), log=Log(False))


def stub_structure(
    monkeypatch: pytest.MonkeyPatch, arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64] | None]],
    orders: Sequence[int],
    duration: float = 2.0,
    names: Sequence[str] = (),
) -> tuple[Solve, MultiArcShooting]:
    """A solve and a stand-in multi-arc shooting whose structure is ``(arcs, values)``."""
    monkeypatch.setattr(arc_values, "arcs_of", lambda shoot, v: (list(arcs), list(values)))
    shoot = bare_shooting()
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, duration))
    shoot.in_order = lambda v, tol=0.0: True
    return stub_solver(names, orders), shoot
