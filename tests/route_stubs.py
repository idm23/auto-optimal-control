"""Stand-ins for a shooting and its structure: what the route's rules read, without a solve."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray

from auto_optimal_control.homotopy import Homotopy
from auto_optimal_control.route.diagnostics import Diagnostics
from auto_optimal_control.shooting import ArcTrajectory, MultiArcShooting, ShootingSolution

if TYPE_CHECKING:
    pass

#: An unknowns vector for methods whose stubs never read it.
UNKNOWNS = np.zeros(0)


def bare_shooting() -> MultiArcShooting:
    """A multi-arc shooting with nothing built: the stubs around it answer for it."""
    return MultiArcShooting.__new__(MultiArcShooting)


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


def stub_structure(
    monkeypatch: pytest.MonkeyPatch, arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64] | None]],
    orders: Sequence[int],
    duration: float = 2.0,
) -> "tuple[Homotopy, MultiArcShooting]":
    """A Homotopy and a stand-in multi-arc shooting whose structure is ``(arcs, values)``."""
    import types

    import numpy as np

    from auto_optimal_control.homotopy import MultiArcShooting

    h = Homotopy.__new__(Homotopy)
    monkeypatch.setattr(h, "kr", types.SimpleNamespace(CONSTRAINT_ORDERS=np.asarray(orders)), raising=False)
    h.diagnostics = Diagnostics()
    monkeypatch.setattr(h, "_arcs_of", lambda shoot, v: (list(arcs), list(values)))
    shoot = MultiArcShooting.__new__(MultiArcShooting)
    shoot.t0 = 0.0
    monkeypatch.setattr(shoot, "unpack", lambda v: (None, None, None, duration))
    shoot.in_order = lambda v, tol=0.0: True
    return h, shoot
