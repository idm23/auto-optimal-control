"""Tapes, the run-time riding kernels, and a six-joint arm."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray

from auto_optimal_control.robot import GRAVITY, SIX_JOINT_LINKS, joint_torques, link_frames
from auto_optimal_control.symbolic.expressions import substitute

if TYPE_CHECKING:
    from auto_optimal_control.robot import Link

# -- the torques ------------------------------------------------------------------

def _numeric(point: sp.Matrix, subs: Mapping[sp.Symbol, float]) -> list[float]:
    """A symbolic point's coordinates at ``subs``."""
    out = []
    for v in point:
        assert isinstance(v, sp.Expr)
        out.append(float(substitute(v, subs)))
    return out


def _energy(
    links: "tuple[Link, Link, Link, Link, Link, Link]",
    q: NDArray[np.float64],
    w: NDArray[np.float64],
    gravity: sp.Expr,
) -> float:
    """Kinetic plus potential energy, from the frames alone (no Newton-Euler)."""
    def com_and_axes(angles: NDArray[np.float64]) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        return [(r, p + r @ np.array(link.com, dtype=float))
                for link, (r, p) in zip(links, link_frames(links, angles), strict=True)]

    h = 1e-6
    here = com_and_axes(q)
    ahead, behind = com_and_axes(q + h * w), com_and_axes(q - h * w)
    e = 0.0
    for link, (r, c), (ra, ca), (rb, cb) in zip(links, here, ahead, behind, strict=True):
        v = (ca - cb) / (2 * h)
        s = (ra - rb) / (2 * h) @ r.T          # the skew matrix of the angular rate
        omega = r.T @ np.array([s[2, 1], s[0, 2], s[1, 0]])
        e += 0.5 * float(link.mass) * v @ v
        e += 0.5 * omega @ (np.array(link.inertia, dtype=float) * omega)
        e += float(link.mass) * float(gravity) * c[2]
    return float(e)


def test_torques_do_the_work_the_energy_gains() -> None:
    """The torques' work equals the gain in energy."""
    # sum tau_i w_i = dE/dt, with E from the frames: a check independent of the recursion.
    n = 6
    q, w, a = (sp.symbols(f"{s}1:{n + 1}", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, GRAVITY), "numpy")
    rng = np.random.default_rng(3)
    for _ in range(5):
        q_mat, w_mat, a_mat = rng.uniform(-2, 2, (3, n))
        h = 1e-4
        rate = (_energy(SIX_JOINT_LINKS, q_mat + h * w_mat + h ** 2 / 2 * a_mat, w_mat + h * a_mat, GRAVITY)
                - _energy(SIX_JOINT_LINKS, q_mat - h * w_mat + h ** 2 / 2 * a_mat, w_mat - h * a_mat,
                          GRAVITY)) / (2 * h)
        power = float(np.dot(np.array(f(q_mat, w_mat, a_mat), dtype=float), w_mat))
        assert power == pytest.approx(rate, rel=1e-5, abs=1e-5)


def test_mass_matrix_is_symmetric_positive_definite() -> None:
    """The mass matrix is symmetric and positive definite."""
    n = 6
    q, w, a = (sp.symbols(f"{s}1:{n + 1}", real=True) for s in "qwa")
    f = sp.lambdify((q, w, a), joint_torques(SIX_JOINT_LINKS, q, w, a, 0), "numpy")
    q_mat = np.random.default_rng(1).uniform(-2, 2, n)
    m = np.column_stack([np.array(f(q_mat, np.zeros(n), e), dtype=float) for e in np.eye(n)])
    assert np.max(np.abs(m - m.T)) < 1e-13
    assert np.min(np.linalg.eigvalsh(m)) > 0


def test_a_twist_must_be_a_quarter_turn() -> None:
    """A link whose twist is not a multiple of a quarter turn is refused."""
    bad = [SIX_JOINT_LINKS[0].__class__(0, 0, sp.pi / 3, 1, (0, 0, 0), (1, 1, 1))]
    with pytest.raises(ValueError, match="multiple of pi / 2"):
        joint_torques(bad, [sp.Symbol("q")], [sp.Symbol("w")], [sp.Symbol("a")])


# -- obstacles ------------------------------------------------------------------


@pytest.mark.parametrize("kind, obs", [("sphere", [0.3, -0.2, 0.4, 0.1]),
                                       ("box", [-0.2, 0.35, 0.1, 0.02, 0.15, 0.12, 0.7])])
def test_obstacle_limits_match_their_numeric_values(kind: str, obs: Sequence[float]) -> None:
    """``obstacle_limits`` (SymPy, compiled into the problem) and ``obstacle_values``
    (NumPy, used by the case generator and the census page) give the same ``g``, and the
    body points agree with ``link_frames``."""
    from auto_optimal_control.robot import (
        SIX_JOINT_BODY,
        body_points,
        body_points_numeric,
        obstacle_limits,
        obstacle_values,
    )

    q = sp.symbols("q1:7", real=True)
    constraints, params = obstacle_limits(SIX_JOINT_LINKS, q, kind)
    assert [c.name for c in constraints] == [f"obs_{n}" for n, *_ in SIX_JOINT_BODY]
    rng = np.random.default_rng(3)
    for qv in rng.uniform(-2, 2, (3, 6)):
        subs = dict(zip(q, qv, strict=True)) | dict(zip(params, obs, strict=True))
        g = [float(substitute(c.expr, subs)) for c in constraints]
        assert obstacle_values(SIX_JOINT_LINKS, qv, kind, obs)[0] == pytest.approx(g, rel=1e-10, abs=1e-12)
        sym = np.array([_numeric(p, subs) for _, p, _ in body_points(SIX_JOINT_LINKS, q)])
        assert body_points_numeric(SIX_JOINT_LINKS, qv) == pytest.approx(sym, abs=1e-12)


def test_obstacle_g_is_zero_on_the_inflated_surface() -> None:
    """A body point of radius ``r`` at distance ``R + r`` from a sphere's centre, or on a
    box's face pushed out by ``r``, has ``g = 0``; deeper in, ``g > 0``."""
    from auto_optimal_control.robot import SIX_JOINT_BODY, body_points_numeric, obstacle_values

    q = np.array([0.3, -0.5, 0.8, 0.1, -0.4, 0.2])
    p = body_points_numeric(SIX_JOINT_LINKS, q)
    r = float(SIX_JOINT_BODY[-1][-1])
    tool = p[-1]
    radius = 0.1
    c = tool + np.array([0, 0, radius + r])
    assert obstacle_values(SIX_JOINT_LINKS, q, "sphere", [*c, radius])[0, -1] == pytest.approx(0, abs=1e-12)
    a, b, cc = 0.02, 0.15, 0.12
    c = tool + np.array([a + r, 0, 0])               # yaw 0: the tool on the face x = -a - r
    g = obstacle_values(SIX_JOINT_LINKS, q, "box", [*c, a, b, cc, 0.0])[0, -1]
    assert g == pytest.approx(0, abs=1e-12)
    assert obstacle_values(SIX_JOINT_LINKS, q, "box", [*(c - [0.01, 0, 0]), a, b, cc, 0.0])[0, -1] > 0
