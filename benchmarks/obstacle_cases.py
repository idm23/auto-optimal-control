"""Census cases with an obstacle: the rest answers, with something in their way.

    python benchmarks/obstacle_cases.py [--cache DIR] [--out benchmarks/obstacle_cases.json]
        [--bases rest0 rest1 ...] [--set name=value ...] [--rule R2=on ...]

Each case is a census ``rest`` case, its torque limits as there, with one obstacle the
elbow, forearm, wrist and tool must clear (:func:`~auto_optimal_control.robot.obstacle_limits`).
An obstacle limit depends on the angles alone, so with jerk control it has order 3, like
a joint's angle limit, and with a smooth control law it is touched, never ridden. Unlike
an angle limit it couples every joint, through the arm's kinematics, and the obstacle may
stand squarely in the way, so the answer must move to the other side of it. The cases
come in three rungs, each harder than the last:

- ``ograze<i>``: a sphere (radius 8 cm) that the rest answer's tool path clips: it
  passes a fifth of the way into the inflated sphere (``g = 0.2``) at the middle of the
  path. A small correction, like the position cases.
- ``oblock<i>``: a sphere (10 cm) centred near the middle of the tool path, a quarter of
  its inflated radius to one side (``g`` about 0.94 there): the answer must go around it.
- ``owall<i>``: a thin upright box (4 cm by 30 cm by 24 cm, a superquadric of exponent
  ``BOX_POWER``) across the tool path at its middle, turned to face it, and set off
  along its width and height so the path crosses it off-centre: the answer must go over
  it or around a side.

The middle of the path is where half its length is behind the tool. Each obstacle is
placed off that point along the horizontal normal of the path; when a placement would
put a body point of the start or goal pose within the obstacle (``g > -0.2``), the
other side and then points at 40%, 60%, 30% and 70% of the path are tried, and a base
with no clear placement gets no case of that rung. The answers set the obstacles only
and seed nothing; the cases are frozen in the JSON file, so the census does not drift
with the solver.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.homotopy import HomotopySuccess

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_census

from auto_optimal_control.robot import SIX_JOINT_BODY, SIX_JOINT_LINKS, body_points_numeric, obstacle_values

logger = logging.getLogger(__name__)

RADII = np.array([float(r) for *_, r in SIX_JOINT_BODY])
TOOL = [n for n, *_ in SIX_JOINT_BODY].index("tool")
GRAZE_R, GRAZE_G = 0.08, 0.2
BLOCK_R, BLOCK_SIDE = 0.10, 0.25
WALL = (0.02, 0.15, 0.12)          # half-extents: thickness, width, height
WALL_SIDE, WALL_DOWN = 0.35, 0.3   # the crossing's offset, as fractions of the inflated extents
CLEAR = -0.2                       # every body point of both end poses is at g below this
FRACTIONS = (0.5, 0.4, 0.6, 0.3, 0.7)


def tool_frame(
    p: NDArray[np.float64], s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The tool point at fraction ``s`` of the path's length, the path's unit tangent
    there and a unit horizontal normal.

    Parameters
    ----------
    p : NDArray[np.float64]
        The tool path's points, a row each.
    s : float
        Fraction of the path's length.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The point, the tangent and the normal.
    """
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    k = int(np.clip(np.searchsorted(arc, s * arc[-1]), 1, len(p) - 2))
    tangent = p[k + 1] - p[k - 1]
    tangent /= np.linalg.norm(tangent)
    normal = np.cross(tangent, [0, 0, 1.0])
    normal = normal / np.linalg.norm(normal) if np.linalg.norm(normal) > 1e-6 else np.array([1.0, 0, 0])
    return p[k], tangent, normal


def place(kind: str, p_mat: NDArray[np.float64], s: float, side: int) -> list[float]:
    """The obstacle's params for rung ``kind`` at fraction ``s`` of the tool path, on
    side ``side`` (+1 or -1) of it.

    Parameters
    ----------
    kind : str
        The obstacle's kind.
    p_mat : NDArray[np.float64]
        The tool path's points, a row each.
    s : float
        Fraction of the path's length.
    side : int
        +1 or -1.

    Returns
    -------
    list[float]
        The obstacle's parameters.
    """
    p, tangent, normal = tool_frame(p_mat, s)
    rt = RADII[TOOL]
    if kind == "ograze":
        dist = (GRAZE_R + rt) * np.sqrt(1 - GRAZE_G)
        return [*(float(x) for x in p + side * dist * normal), GRAZE_R]
    if kind == "oblock":
        return [*(float(x) for x in p + side * BLOCK_SIDE * (BLOCK_R + rt) * normal), BLOCK_R]
    a, b, c = WALL
    th = np.array([tangent[0], tangent[1], 0.0])
    th = th / np.linalg.norm(th) if np.linalg.norm(th) > 1e-6 else np.array([1.0, 0, 0])
    yaw = float(np.arctan2(th[1], th[0]))
    across = np.array([-th[1], th[0], 0.0])             # the box's width axis
    centre = p + side * WALL_SIDE * (b + rt) * across - WALL_DOWN * (c + rt) * np.array([0, 0, 1.0])
    return [*(float(x) for x in centre), a, b, c, yaw]


def obstacle_kind(name: str) -> str:
    """The kind of obstacle in a case, from its name.

    Parameters
    ----------
    name : str
        The case's name.

    Returns
    -------
    str
        ``"sphere"`` or ``"box"``.
    """
    return "sphere" if name.startswith(("ograze", "oblock")) else "box"


def choose(kind: str, q_mat: NDArray[np.float64]) -> tuple[list[float], NDArray[np.float64]] | None:
    """The first placement of an obstacle that both end poses are clear of.

    Parameters
    ----------
    kind : str
        The obstacle's kind.
    q_mat : NDArray[np.float64]
        The joint angles of the answer without the obstacle, a row per sample.

    Returns
    -------
    tuple[list[float], NDArray[np.float64]] | None
        The obstacle's parameters and the limits' values along that answer, or ``None``.
    """
    p = np.array([body_points_numeric(SIX_JOINT_LINKS, q)[TOOL] for q in q_mat])
    shape = obstacle_kind(kind)
    for s in FRACTIONS:
        for side in (1, -1):
            obs = place(kind, p, s, side)
            g = obstacle_values(SIX_JOINT_LINKS, q_mat, shape, obs)
            if g[0].max() < CLEAR and g[-1].max() < CLEAR and g.max() > 0:
                return obs, g
    return None


def main(argv: Sequence[str] | None = None) -> None:
    """Write the obstacle cases.

    Parameters
    ----------
    argv : Sequence[str] | None, default None
        Command-line arguments (default: the process's).
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).with_name("obstacle_cases.json")))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--bases", nargs="*", default=[f"rest{i}" for i in range(15)])
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--parallel-routes", action="store_true")
    ap.add_argument("--set", action="append")
    ap.add_argument("--rule", action="append")
    args = ap.parse_args(argv)
    arm_census.setup(argparse.Namespace(cache=args.cache, seconds=args.seconds,
                                        cap=args.cap, solves=0, snapshots=None,
                                        parallel_routes=args.parallel_routes, set=args.set,
                                        rule=args.rule, export=None))
    cases = {}
    for base in args.bases:
        p = arm_census.params(base)
        r = arm_census.arm().solve(p, arm_census.BOX, arm_census.TS)
        if not isinstance(r, HomotopySuccess):
            logger.info(f"{base}: not solved, no obstacle case ({r.message[:60]})")
            continue
        assert isinstance(r, HomotopySuccess), r.message
        q = np.asarray(r.shooting.trajectory(r.solution.v, n_points=4001).z)[:, :6]
        for kind in ("ograze", "oblock", "owall"):
            found = choose(kind, q)
            name = kind + base[4:]
            if found is None:
                logger.info(f"{name}: no placement clears the end poses")
                continue
            obs, g = found
            assert isinstance(r, HomotopySuccess), r.message
            cases[name] = {"base": base, "obstacle": obstacle_kind(kind),
                           "tf_base": float(r.solution.tf), "g_base": float(g.max()),
                           "params": [*p, *map(float, obs)]}
            logger.info(f"{name}: {obstacle_kind(kind)} at {np.round(obs[:3], 3).tolist()}, "
                        f"the rest answer reaches g = {g.max():.3f}")
        Path(args.out).write_text(json.dumps(cases, indent=1) + "\n")
    logger.info(f"wrote {len(cases)} cases to {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
