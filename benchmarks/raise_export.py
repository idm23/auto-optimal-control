"""The data of the raise's page: the plan's path and each force set's replay."""

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from analytical_astro_prop import EARTH, keplerian_to_equinoctial
from analytical_astro_prop.elements import equinoctial_to_cartesian
from numpy.typing import NDArray
from raise_model import (
    AREA,
    CD,
    CR,
    EPOCH,
    FROM,
    FUEL_FACTOR,
    INCLINATION,
    LABELS,
    MASS,
    TO,
    UNITS,
    R,
    Schedule,
    T,
    aefgi,
)

from auto_optimal_control.route.diagnostics import Json

if TYPE_CHECKING:
    from raise_model import RaiseRow

# ------------------------------------------------------------------ the page's data


def _smooth(
    t: NDArray[np.float64], y: NDArray[np.float64], period: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """``y`` averaged over a window of one ``period`` (a number, or one per sample)
    about each sample (shorter at the ends): the elements without their terms of once
    and twice a revolution."""
    c = np.concatenate([[0.0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))])
    lo = np.clip(t - period / 2, t[0], t[-1])
    hi = np.clip(t + period / 2, t[0], t[-1])
    return (np.interp(hi, t, c) - np.interp(lo, t, c)) / np.maximum(hi - lo, 1e-9)


def _rtn(ref: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The radial, transverse and normal unit vectors at each reference state."""
    r, v = ref[:, :3], ref[:, 3:]
    ir = r / np.linalg.norm(r, axis=1)[:, None]
    n = np.cross(r, v)
    i_n = n / np.linalg.norm(n, axis=1)[:, None]
    return ir, np.cross(i_n, ir), i_n


def _orbit(a: float, i: float, raan: float, n: int = 181) -> list[list[float]]:
    """A circular orbit's polyline (Earth radii)."""
    out: list[list[float]] = []
    for nu in np.linspace(0, 2 * np.pi, n):
        r, _ = equinoctial_to_cartesian(keplerian_to_equinoctial(a, 0.0, i, raan, 0.0, nu), 1.0)
        out.append([round(float(c), 5) for c in r])
    return out


def export(
    path: Path, objective: str, row: "RaiseRow", sched: Schedule, times: NDArray[np.float64],
    states: dict[str, NDArray[np.float64]], frame: str,
) -> None:
    """The page's data for ``objective``: the J2 plan's path and steering, each force
    set's offset from it (radial, along-track, cross-track) and its revolution-averaged
    elements against the plan's, over the transfer.

    Parameters
    ----------
    path : Path
        Where the file is written.
    objective : str
        ``"time"`` or ``"fuel"``.
    row : RaiseRow
        The raise's results.
    sched : Schedule
        The plan's thrust schedule.
    times : NDArray[np.float64]
        The samples' times, in seconds.
    states : dict[str, NDArray[np.float64]]
        Each force set's states at those times.
    frame : str
        ``"pole"`` or ``"gcrf"``.
    """
    ref = states["j2"]
    ir, it, i_n = _rtn(ref)
    t = np.asarray(times)
    period = 2 * math.pi * math.sqrt(((R + FROM + TO) / 2) ** 3 / EARTH.mu)
    acc = sched(t).T                                     # RTN, km/s^2
    amax = T * UNITS.acceleration
    u_in = acc[:, :1] * ir + acc[:, 1:2] * it + acc[:, 2:3] * i_n
    mag = np.linalg.norm(u_in, axis=1)
    u_in = u_in / np.maximum(mag, 1e-30)[:, None]
    el = {k: np.array([aefgi(s[:3], s[3:]) for s in st]) for k, st in states.items()}
    # the window: the local period, from the plan's semi-major axis averaged once (the
    # period grows 3% over the raise, and a window off by that lets J2's terms of
    # twice a revolution, kilometres in a, through)
    a_mean = _smooth(t, el["j2"][:, 0], period) * R
    local = 2 * np.pi * np.sqrt(_smooth(t, el["j2"][:, 0], 2 * np.pi * np.sqrt(a_mean ** 3 / EARTH.mu)) ** 3
                                * R ** 3 / EARTH.mu)
    sm = {k: np.array([_smooth(t, e[:, j], local) for j in range(4)]).T for k, e in el.items()}

    def r3(a: NDArray[np.float64], d: int = 3) -> list[float]:
        return [round(float(x), d) for x in a]
    series: dict[str, dict[str, Json]] = {}
    for k, st in states.items():
        d = st[:, :3] - ref[:, :3]
        e_k = np.hypot(sm[k][:, 1], sm[k][:, 2])
        e_0 = np.hypot(sm["j2"][:, 1], sm["j2"][:, 2])
        series[k] = {"radial_km": r3(np.sum(d * ir, axis=1), 4), "along_km": r3(np.sum(d * it, axis=1), 4),
                     "cross_km": r3(np.sum(d * i_n, axis=1), 4),
                     "da_m": r3((sm[k][:, 0] - sm["j2"][:, 0]) * R * 1e3, 2),
                     "di_mdeg": r3(np.degrees(sm[k][:, 3] - sm["j2"][:, 3]) * 1e3, 3),
                     "de_1e6": r3((e_k - e_0) * 1e6, 2)}
    i = math.radians(INCLINATION)
    raan_end = math.radians(row["aoc_end"]["raan_deg"])
    data: dict[str, Json] = {
        "objective": objective, "label": "minimum time" if objective == "time" else "minimum fuel",
        "epoch_utc": "{:04d}-{:02d}-{:02d} 00:00".format(*EPOCH), "frame": frame, "from_km": FROM, "to_km": TO,
        "inclination_deg": INCLINATION,
        "thrust_mN_per_kg": T * UNITS.acceleration * 1e6, "isp_s": 3000,
        "spacecraft": {"mass_kg": MASS, "area_m2": AREA, "cd": CD, "cr": CR},
        "tf_days": row["tf_days"], "revolutions": row["revolutions"], "solve_sec": row["solve_sec"],
        "averaged": row.get("averaged"),
        "propellant_pct": 100 * (1 - row["mass_final"]), "switches": row["switches"],
        "tf_factor": FUEL_FACTOR if objective == "fuel" else None,
        "labels": LABELS,
        "t_days": r3(t / 86400, 5),
        "r": [r3(p / R, 5) for p in ref[:, :3]],
        "u": [r3(q, 3) for q in u_in], "throttle": r3(mag / amax, 3),
        "start_orbit": _orbit((R + FROM) / R, i, 0.0), "target_orbit": _orbit((R + TO) / R, i, raan_end),
        "series": series,
        "final": {k: {"label": LABELS[k], **v["mean_vs_J2"],
                      "osc_a_m": v["a_km"] * 1e3, "osc_i_mdeg": v["i_deg"] * 1e3}
                  for k, v in row["replays"].items()},
        "resolve": row.get("resolve"),   # step 2: re-solved under the full forces (None: not run)
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{objective}.json").write_text(json.dumps(data, separators=(",", ":")))
