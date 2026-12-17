"""Export census cases for the animated census page (``docs/_static/census``).

Each case becomes one JSON file in the export directory:

- its name, family, setting and outcome;
- for a solved case, the motion: times, joint angles, every link's origin in
  the base frame, and the joint torques;
- for an unsolved one, the start and end poses only.

``manifest.json`` lists every case file in the directory, so a case exported
later (a new census, a new family of cases) shows up on the page with no change
to the page itself.
"""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NotRequired, TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.homotopy import HomotopyResult, HomotopySuccess
from auto_optimal_control.robot import (
    BOX_POWER,
    SIX_JOINT_BODY,
    SIX_JOINT_LINKS,
    body_points_numeric,
    link_frames,
    obstacle_values,
)
from auto_optimal_control.route.diagnostics import DiagnosticsRecord, Json

N_SAMPLES = 160

#: The joint torques at sampled states: ``torques(Q, W, A)``, each ``(N, 6)``.
Torques: TypeAlias = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]


#: The limits a solution holds (``rate_cases.classify``): by order, the order-1 and
#: order-2 pairs held at one instant, and whether such a pair is on one joint or two.
Orders = TypedDict("Orders", {
    "1": list[str], "2": list[str], "3": list[str], "together": list[list[str]],
    "same joint": bool, "other joints": bool,
})


class ArmRow(TypedDict):
    """An arm census row: the outcome, and for a rate, position or obstacle case the
    orders of the limits the answer holds (``rate_cases.classify``)."""

    name: str
    exact: bool
    sec: float
    tf: float | None
    msg: str
    diagnostics: DiagnosticsRecord
    orders: NotRequired[Orders]


def _points(q: NDArray[np.float64]) -> list[list[float]]:
    """The base and every link's origin at joint angles ``q``: a list of [x, y, z]."""
    return [[0.0, 0.0, 0.0]] + [p.tolist() for _, p in link_frames(SIX_JOINT_LINKS, q)]


def _round(a: ArrayLike, digits: int = 4) -> list[Json]:
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def _describe(name: str) -> dict[str, Json]:
    m = re.fullmatch(r"([a-z]+?)(\d+)(?:@(\d+))?", name)
    family, index, pct = (m.group(1), int(m.group(2)), m.group(3)) if m else (name, 0, None)
    return {"family": family, "index": index, "setting": f"{pct}%" if pct else None}


def export_case(
    out_dir: str | Path, name: str, params: ArrayLike, row: ArmRow, result: HomotopyResult | None = None,
    torques: Torques | None = None, rates: bool | None = None, positions: Sequence[int] | bool | None = None,
    obstacle: str | None = None,
) -> None:
    """Write a case's data for the census page, ``<out_dir>/<name>.json``.

    Parameters
    ----------
    out_dir : str | Path
        Where the file is written.
    name : str
        The case's name.
    params : ArrayLike
        The case's parameter vector: both ends, the jerk and torque limits, then its rate or position limits.
    row : ArmRow
        The census row.
    result : HomotopyResult | None, default None
        The solve's result, when exact.
    torques : Torques | None, default None
        The joint torques along sampled angles, rates and accelerations.
    rates : bool | None, default None
        Whether the case has rate limits (default: from its name).
    positions : Sequence[int] | bool | None, default None
        The joints with position limits, or whether all have them (default: from its name).
    obstacle : str | None, default None
        The obstacle's kind.
    """
    p = np.asarray(params, dtype=float)
    q0, qf, jerk, tau = p[:6], p[6:12], p[12:18], p[18:24]
    if rates is None:
        rates = len(p) == 30
    rate_limits = p[24:30] if rates else None
    off = 30 if rate_limits is not None else 24
    pos = None
    if positions is not None and positions is not False:
        pos = (p[off:off + 6], p[off + 6:off + 12])
    data: dict[str, Json] = {
            "name": name, **_describe(name), "solved": row["exact"],
            "seconds": row["sec"], "tf": row["tf"], "message": row["msg"],
            "jerk_limits": _round(jerk), "torque_limits": _round(tau),
            "start": _round(_points(q0)), "goal": _round(_points(qf))}
    if rate_limits is not None:
        data["rate_limits"] = _round(rate_limits)
    if pos is not None:
        joints = list(range(6)) if positions is True or positions is None or positions is False \
            else list(positions)
        data["position_limits"] = {"min": _round(pos[0]), "max": _round(pos[1]), "joints": joints}
    obs = None
    if obstacle is not None:
        obs = p[-4:] if obstacle == "sphere" else p[-7:]
        data["obstacle"] = {"kind": obstacle, "params": _round(obs, 5), "power": BOX_POWER,
                            "radii": [float(r) for *_, r in SIX_JOINT_BODY],
                            "body": [n for n, *_ in SIX_JOINT_BODY]}
        data["start_body"] = _round(body_points_numeric(SIX_JOINT_LINKS, q0))
        data["goal_body"] = _round(body_points_numeric(SIX_JOINT_LINKS, qf))
    if rate_limits is not None or pos is not None or obs is not None:
        orders = row.get("orders")
        data["orders"] = None if orders is None else {
            "1": orders["1"], "2": orders["2"], "3": orders["3"], "together": orders["together"],
            "same joint": orders["same joint"], "other joints": orders["other joints"]}
    if isinstance(result, HomotopySuccess) and row["exact"]:
        tr = result.shooting.trajectory(result.solution.v, n_points=N_SAMPLES)
        z = np.asarray(tr.z, dtype=float)
        q_mat, w, a = z[:, :6], z[:, 6:12], z[:, 12:18]
        data["t"] = _round(tr.t, 5)
        data["q"] = _round(q_mat)
        data["points"] = [_round(_points(q)) for q in q_mat]
        if torques is not None:
            data["tau"] = _round(torques(q_mat, w, a))
        if rate_limits is not None:
            data["w"] = _round(w)
        if obs is not None and obstacle is not None:
            data["body_points"] = [_round(body_points_numeric(SIX_JOINT_LINKS, q)) for q in q_mat]
            data["clearance"] = _round(obstacle_values(SIX_JOINT_LINKS, q_mat, obstacle, obs))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{name}.json.tmp"
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(out / f"{name}.json")


def write_manifest(out_dir: str | Path) -> int:
    """List every case file in ``out_dir`` in ``manifest.json``; returns how many.

    Parameters
    ----------
    out_dir : str | Path
        The directory.

    Returns
    -------
    int
        The number of files.
    """
    out = Path(out_dir)
    cases: list[dict[str, Json]] = []
    for f in sorted(out.glob("*.json")):
        if f.name == "manifest.json":
            continue
        d = json.loads(f.read_text())
        cases.append({"file": f.name, "name": d["name"], "family": d["family"],
                      "index": d["index"], "setting": d["setting"], "solved": d["solved"],
                      "seconds": d["seconds"], "tf": d["tf"], "rates": "rate_limits" in d,
                      "positions": "position_limits" in d,
                      "obstacle": d.get("obstacle", {}).get("kind")})
    (out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1))
    return len(cases)
