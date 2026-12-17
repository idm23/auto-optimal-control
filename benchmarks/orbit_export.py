"""Export orbit census cases for the census page (``docs/_static/orbit_census``).

Each case becomes one JSON file in the export directory:

- its name, family, setting and outcome, the thrust, and the start and target orbits
  (their elements, and each orbit drawn as a closed curve);
- for a solved case, the transfer: times, the position (in Earth radii, in the
  equatorial frame), the thrust direction there, the throttle, and the elements
  ``a, e, i`` and the mass along the way.

``manifest.json`` lists every case file in the directory, as the arm census does.
"""

import json
import re
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
from analytical_astro_prop import EARTH, CanonicalUnits
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.homotopy import HomotopyResult, HomotopySuccess
from auto_optimal_control.route.diagnostics import DiagnosticsRecord, Json

#: A census case (``orbit_census.case``): its family, J2, objective, thrust ``T`` and
#: exhaust speed ``c``, parameters, the start and target orbits ``(a, e, i)``, the final
#: time's estimate and the search boxes (``final_time`` None at a fixed final time);
#: minimum fuel adds its minimum time, the factor on it and the mass that leaves.
OrbitCase = TypedDict("OrbitCase", {
    "family": str, "j2": bool, "objective": str, "T": float, "c": float, "setting": str,
    "from": list[float], "to": list[float], "params": list[float], "xf": list[float],
    "tf_estimate": float, "costates": tuple[list[float], list[float]],
    "final_time": tuple[float, float] | None,
    "tf_min": NotRequired[float], "tf_factor": NotRequired[float], "mass_min_time": NotRequired[float],
})


class CensusRow(TypedDict):
    """A census row (``OUT.jsonl``): the outcome, and for an exact case the transfer."""

    name: str
    exact: bool
    sec: float
    tf: float | None
    msg: str
    diagnostics: DiagnosticsRecord
    tf_estimate: NotRequired[float]
    revolutions: NotRequired[float]
    mass_final: NotRequired[float]
    end_error: NotRequired[float]
    days: NotRequired[float]
    objective: NotRequired[float]
    switches: NotRequired[int]
    mass_min_time: NotRequired[float]
    sweep_sec: NotRequired[float]
    objective_before: NotRequired[float | None]


UNITS = CanonicalUnits.of(EARTH)
N_PER_REV = 72          # position samples per revolution
N_MAX = 9000            # position samples at most
N_ELEMENTS = 400        # element samples
N_ORBIT = 180           # points on the start and target orbits


def _round(a: ArrayLike, digits: int = 4) -> list[Json]:
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def _describe(name: str) -> dict[str, str | int]:
    m = re.fullmatch(r"([a-z]+?)(\d+)", name)
    return {"family": m.group(1), "index": int(m.group(2))} if m else {"family": name, "index": 0}


def frames(
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The equinoctial frame and the radial and transverse directions at each sample.

    Parameters
    ----------
    z : NDArray[np.float64]
        Equinoctial elements, a row per sample.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The unit vectors ``f_hat``, ``g_hat``, ``w_hat``, ``i_r`` and ``i_t``, a row per sample.
    """
    h, k, ell = z[:, 3], z[:, 4], z[:, 5]
    s2 = 1 + h ** 2 + k ** 2
    fh = np.stack([(1 + h ** 2 - k ** 2), 2 * h * k, -2 * k], 1) / s2[:, None]
    gh = np.stack([2 * h * k, (1 - h ** 2 + k ** 2), 2 * h], 1) / s2[:, None]
    wh = np.stack([2 * k, -2 * h, (1 - h ** 2 - k ** 2)], 1) / s2[:, None]
    c, s = np.cos(ell)[:, None], np.sin(ell)[:, None]
    return fh, gh, wh, c * fh + s * gh, -s * fh + c * gh


def positions(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """The position at each row of ``z`` (in units of ``p``).

    Parameters
    ----------
    z : NDArray[np.float64]
        Equinoctial elements, a row per sample.

    Returns
    -------
    NDArray[np.float64]
        The positions, a row per sample.
    """
    p, f, g, ell = z[:, 0], z[:, 1], z[:, 2], z[:, 5]
    _, _, _, ir, _ = frames(z)
    return (p / (1 + f * np.cos(ell) + g * np.sin(ell)))[:, None] * ir


def keplerian(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``a, e, i`` at each row of ``z``.

    Parameters
    ----------
    z : NDArray[np.float64]
        Equinoctial elements, a row per sample.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ``a``, ``e`` and ``i``.
    """
    p, f, g, h, k = z[:, 0], z[:, 1], z[:, 2], z[:, 3], z[:, 4]
    e = np.hypot(f, g)
    return p / (1 - e ** 2), e, 2 * np.arctan(np.hypot(h, k))


def orbit_curve(elements5: NDArray[np.float64]) -> NDArray[np.float64]:
    """The closed orbit of ``(p, f, g, h, k)``, as ``N_ORBIT`` points.

    Parameters
    ----------
    elements5 : NDArray[np.float64]
        The elements ``p, f, g, h, k``.

    Returns
    -------
    NDArray[np.float64]
        The points, a row each.
    """
    ell = np.linspace(0, 2 * np.pi, N_ORBIT + 1)
    z = np.column_stack([np.tile(np.asarray(elements5, dtype=float), (len(ell), 1)), ell])
    return positions(z)


def export_case(
    out_dir: str | Path, name: str, case: OrbitCase, row: CensusRow, result: HomotopyResult | None = None,
) -> None:
    """Write a case's data for the census page, ``<out_dir>/<name>.json``.

    Parameters
    ----------
    out_dir : str | Path
        Where the file is written.
    name : str
        The case's name.
    case : OrbitCase
        The census case.
    row : CensusRow
        The census row.
    result : HomotopyResult | None, default None
        The solve's result, when exact.
    """
    p = np.asarray(case["params"], dtype=float)
    x0, xf = p[3:9], p[9:14]
    # The family is the case's, J2 or not (``jraise3`` is a ``raise`` case).
    data: dict[str, Json] = {
            "name": name, **_describe(name), "family": case["family"], "setting": case["setting"],
            "solved": row["exact"], "seconds": row["sec"], "tf": row["tf"],
            "message": row["msg"], "j2": case["j2"], "objective": case["objective"],
            "thrust": case["T"], "exhaust": case["c"],
            "thrust_mm_s2": case["T"] * UNITS.acceleration * 1e6,
            "isp_s": case["c"] * UNITS.speed * 1e3 / 9.80665,
            "time_unit_s": UNITS.time, "length_unit_km": UNITS.length,
            "from": dict(zip("aei", case["from"], strict=True)), "to": dict(zip("aei", case["to"], strict=True)),
            "start_orbit": _round(orbit_curve(x0[:5])), "target_orbit": _round(orbit_curve(xf))}
    if case["objective"] == "fuel":
        data["tf_fixed"] = float(p[-1])
        if "tf_min" in case:
            data["tf_min"] = case["tf_min"]
        if "tf_factor" in case:
            data["tf_factor"] = case["tf_factor"]
        if "mass_min_time" in case:
            data["mass_min_time"] = case["mass_min_time"]
        data["switches"] = row.get("switches")
    if isinstance(result, HomotopySuccess) and row["exact"]:
        tr = result.shooting.trajectory(result.solution.v, n_points=2)
        revs = abs(float(tr.z[-1][5] - tr.z[0][5])) / (2 * np.pi)
        n = int(min(N_MAX, max(400, N_PER_REV * revs)))
        tr = result.shooting.trajectory(result.solution.v, n_points=n)
        z, u = np.asarray(tr.z, dtype=float), np.asarray(tr.u, dtype=float)
        _, _, wh, ir, it = frames(z)
        thrust = u[:, :1] * ir + u[:, 1:2] * it + u[:, 2:3] * wh
        data.update(t=_round(tr.t, 4), r=_round(positions(z)), u=_round(thrust, 3),
                    revolutions=revs, mass_final=float(z[-1, 6]))
        if u.shape[1] > 3:
            data["throttle"] = _round(u[:, 3], 3)
        step = max(1, n // N_ELEMENTS)
        a, e, i = keplerian(z[::step])
        us = u[::step]
        elements: dict[str, Json] = {"t": _round(tr.t[::step], 4), "a": _round(a, 5), "e": _round(e, 5),
                            "i": _round(np.degrees(i), 4), "m": _round(z[::step, 6], 5),
                            # the steering: in the orbit's plane from the transverse
                            # direction towards the radial, and out of the plane
                            "alpha": _round(np.degrees(np.arctan2(us[:, 0], us[:, 1])), 2),
                            "beta": _round(np.degrees(np.arcsin(np.clip(us[:, 2], -1, 1))), 2)}
        if u.shape[1] > 3:
            elements["throttle"] = _round(us[:, 3], 3)
        data["elements"] = elements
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
        cases.append({k: d.get(k) for k in ("name", "family", "index", "setting", "solved",
                                             "seconds", "tf", "j2", "objective", "thrust",
                                             "revolutions", "mass_final")} | {"file": f.name})
    (out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1))
    return len(cases)
