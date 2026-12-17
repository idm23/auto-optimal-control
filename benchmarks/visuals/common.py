"""Shared pieces of the benchmark animations: palette, recording, writing."""

import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.text import Text
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.shooting import MultiArcShooting, SingleShooting

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#a3a29c", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # this package / a reference or second case
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281",
        "#0d366b"]                              # sequential blue, light -> dark

#: One frame of an animation: its stage and the index within the stage.
Frame: TypeAlias = tuple[str, int]
#: Draws a frame and returns the artists it changed.
Draw: TypeAlias = Callable[[Frame], Iterable[Artist]]
#: A recorded animation: named arrays, as saved and loaded.
Recorded: TypeAlias = dict[str, NDArray[np.float64]]
#: A root finder's evaluation: the point and the residual's norm there.
Evaluation: TypeAlias = tuple[NDArray[np.float64], float]


def recording(shoot: SingleShooting | MultiArcShooting) -> list[Evaluation]:
    """Keep every point the root finder evaluates on ``shoot`` from now on: the list,
    appended to as the solve goes (a shooting's ``observer``).

    Parameters
    ----------
    shoot : SingleShooting | MultiArcShooting
        The shooting problem.

    Returns
    -------
    list[Evaluation]
        The evaluations, as they come.
    """
    evaluations: list[Evaluation] = []

    def note(v: NDArray[np.float64], res: NDArray[np.float64]) -> None:
        evaluations.append((v.copy(), float(np.linalg.norm(res))))

    shoot.observer = note
    return evaluations


@dataclass
class Problem:
    """What an animation solves: shown on a title card, then as a footer.

    ``formulation`` is a list of ``(label, mathtext)`` rows, ``solved_by``
    the steps in plain words, and ``summary`` the one-line footer.
    """

    name: str
    story: str
    formulation: list[tuple[str, str]]
    solved_by: list[str]
    summary: str
    source: str = ""


def save(data: Mapping[str, ArrayLike], path: str | Path) -> None:
    """``data`` to a compressed ``.npz`` archive, as :func:`numpy.savez_compressed`
    writes one (``.npz`` is appended to a path without it).

    Parameters
    ----------
    data : Mapping[str, ArrayLike]
        The arrays by name.
    path : str | Path
        Where the archive is written.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for key, value in data.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)


def load(path: str | Path) -> Recorded:
    """Read an archive :func:`save` wrote.

    Parameters
    ----------
    path : str | Path
        The archive.

    Returns
    -------
    Recorded
        The arrays by name.
    """
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


def style() -> None:
    """Set the animations' matplotlib style."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})


def header(fig: Figure) -> tuple[Text, Text]:
    """Title and caption text artists at the top of a 16:9 figure.

    Parameters
    ----------
    fig : Figure
        The figure.

    Returns
    -------
    tuple[Text, Text]
        The title and the caption.
    """
    title = fig.text(0.05, 0.94, "", fontsize=17, weight="bold")
    caption = fig.text(0.05, 0.85, "", fontsize=10.5, color=INK2, va="bottom")
    return title, caption


def _with_problem(fig: Figure, draw: Draw, problem: Problem) -> Draw:
    """Wrap ``draw`` so a ``("problem", 0)`` frame shows the title card, and
    add the footer. Everything else on the figure is hidden behind the card."""
    footer = fig.text(0.05, 0.008, "Problem: " + problem.summary, fontsize=9, color=INK2)
    card = [fig.text(0.07, 0.86, problem.name, fontsize=24, weight="bold"),
            fig.text(0.07, 0.80, problem.story, fontsize=12.5, color=INK2, va="top")]
    y = 0.62
    card.append(fig.text(0.07, y + 0.05, "THE PROBLEM", fontsize=10, color=MUTED, weight="bold"))
    for label, math in problem.formulation:
        card.append(fig.text(0.07, y, label, fontsize=12, color=INK2, va="center"))
        card.append(fig.text(0.22, y, math, fontsize=14, va="center"))
        y -= 0.068
    y -= 0.02
    card.append(fig.text(0.07, y, "HOW IT IS SOLVED", fontsize=10, color=MUTED, weight="bold"))
    y -= 0.05
    for i, step in enumerate(problem.solved_by, 1):
        card.append(fig.text(0.07, y, f"{i}.  {step}", fontsize=11.5, color=INK2, va="top"))
        y -= 0.032 * (step.count("\n") + 1) + 0.016
    if problem.source:
        card.append(fig.text(0.07, 0.04, problem.source, fontsize=9, color=MUTED))
    for a in card:
        a.set_visible(False)
    hidden: list[Artist] = []

    def wrapped(frame: Frame) -> Iterable[Artist]:
        if frame[0] == "problem":
            if not hidden:
                for a in [*fig.axes, *(t for t in fig.texts if t not in card)]:
                    if a.get_visible():
                        hidden.append(a)
                        a.set_visible(False)
                for a in card:
                    a.set_visible(True)
            return ()
        if hidden or card[0].get_visible():
            for a in hidden:
                a.set_visible(True)
            hidden.clear()
            for a in card:
                a.set_visible(False)
            footer.set_visible(True)
        return draw(frame)

    return wrapped


def write(
    fig: Figure,
    draw: Draw,
    plan: Sequence[Frame],
    path: str | Path,
    fps: int,
    stills_dir: str | Path | None = None,
    prefix: str = "",
    still_frames: Mapping[str, int] | None = None,
    problem: Problem | None = None,
    card_seconds: float = 6,
) -> Path:
    """Render ``draw(frame)`` over ``plan`` to ``path`` (.mp4 via ffmpeg, .gif via Pillow).

    With ``stills_dir``, first save one PNG per stage (the first element of
    each frame): by default its last frame, or ``still_frames[stage]``.
    ``draw`` must reset its artists when the stage changes. A
    :class:`Problem` opens the animation with a title card for
    ``card_seconds`` (stage ``"problem"``) and stays as a footer.

    Parameters
    ----------
    fig : Figure
        The figure.
    draw : Draw
        Draws one frame.
    plan : Sequence[Frame]
        The frames, in order.
    path : str | Path
        Where the animation is written: ``.mp4`` needs ffmpeg, ``.gif`` Pillow.
    fps : int
        Frames per second.
    stills_dir : str | Path | None, default None
        Where each stage's last frame is saved as a PNG, if given.
    prefix : str, default ''
        Start of the stills' names.
    still_frames : Mapping[str, int] | None, default None
        The frame saved for each stage (default: its last).
    problem : Problem | None, default None
        The problem's text, for a title card and a footer.
    card_seconds : float, default 6
        How long the title card is shown.

    Returns
    -------
    Path
        Where the animation was written.
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation

    if problem is not None:
        draw = _with_problem(fig, draw, problem)
        plan = [("problem", 0)] * int(card_seconds * fps) + list(plan)
        still_frames = {key: j + int(card_seconds * fps)
                        for key, j in (still_frames or {}).items()}
    path = Path(path)
    if stills_dir is not None:
        stills_dir = Path(stills_dir)
        stills_dir.mkdir(parents=True, exist_ok=True)
        ends: dict[str, int] = {}
        for j, frame in enumerate(plan):
            ends[frame[0]] = j
        ends.update(still_frames or {})
        for stage, j in ends.items():
            draw(plan[j])
            fig.savefig(stills_dir / f"{prefix}{stage}.png")
        draw(("__reset__", 0))
    writer = (animation.PillowWriter(fps=fps) if path.suffix == ".gif"
              else animation.FFMpegWriter(fps=fps, bitrate=4000))
    anim = animation.FuncAnimation(fig, draw, frames=plan, blit=False, cache_frame_data=False)
    anim.save(path, writer=writer)
    plt.close(fig)
    return path
