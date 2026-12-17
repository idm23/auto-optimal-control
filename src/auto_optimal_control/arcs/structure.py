"""Reading a structure: the arcs, events and held bounds a list of entries stands for."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ArcEntry
    from auto_optimal_control.kernels.library import Kernels


@dataclass(frozen=True)
class ArcStructure:
    """What the entries of a :class:`~auto_optimal_control.shooting.MultiArcShooting` stand for."""

    #: Per arc ``(kind, limit or switching function, the limit's order)`` (order 0 for
    #: a singular arc or a switch).
    arcs: list[tuple[str, int, int]]
    #: Per arc, a singular arc's bound before and after it, 1 for the upper; empty for the others.
    held_sides: list[tuple[int, ...]]
    #: ``("in" | "out" | "touch" | "legacy", arc index)`` in time order.
    events: list[tuple[str, int]]
    #: Arcs ridden from ``t0``: no entry, no jump.
    started: set[int]
    #: Arcs still ridden at ``t_f``: their unknowns are ``(t_in, pi)``, with no exit.
    open: set[int]
    #: Whether there are singular arcs or switches, whose evaluation takes one arc after another.
    in_sequence: bool
    #: Whether a limit is entered or touched while another is ridden.
    nested: bool
    #: The bound each control with a singular arc holds on the first free arc.
    frozen: dict[int, int]

    @property
    def rides_an_end(self) -> bool:
        """Whether an arc is ridden from ``t0`` or to ``t_f``."""
        return bool(self.started or self.open)

    @property
    def labels(self) -> list[tuple[str, int]]:
        """Each event as ``(kind, limit)``: ``("out", c)``, ``("in", c)``..."""
        return [(ev, self.arcs[i][1]) for ev, i in self.events]


#: The structure of a single shooting: one free arc.
NO_ARCS = ArcStructure([], [], [], set(), set(), in_sequence=False, nested=False, frozen={})


def switching_index(k: "Kernels", c: str | int) -> int:
    """The index of a switching function given by index or by its control's name.

    Parameters
    ----------
    k : Kernels
        The problem's kernels.
    c : str or int
        The control's name, or the index.

    Returns
    -------
    int
        The index.

    Raises
    ------
    ValueError
        If there is no such switching function.
    """
    if isinstance(c, str):
        names = [sw.control.name for sw in k.system.switching_functions]
        if c not in names:
            raise ValueError(f"{c!r} is not a bang-bang control (those are {names})")
        index = names.index(c)
    else:
        index = int(c)
    if not 0 <= index < k.N_SWITCHING:
        raise ValueError(f"switching function index {index} out of range ({k.N_SWITCHING})")
    return index


def read_structure(
    k: "Kernels", arcs: "Sequence[ArcEntry]", *, open_end: bool, order1_touches: bool,
) -> ArcStructure:
    """Read a structure's entries.

    Parameters
    ----------
    k : Kernels
        The problem's kernels.
    arcs : sequence of tuple
        The entries, as :class:`~auto_optimal_control.shooting.MultiArcShooting` takes them.
    open_end : bool
        Whether arcs may be left open, to be ridden to the end.
    order1_touches : bool
        Whether order-1 limits may be touched.

    Returns
    -------
    ArcStructure
        The arcs and events, in order.

    Raises
    ------
    ValueError
        If an entry is malformed, or the kernels have no such arc.
    """
    read: list[tuple[str, int, int]] = []
    held_sides: list[tuple[int, ...]] = []
    events: list[tuple[str, int]] = []
    started: set[int] = set()
    open_arcs: dict[int, int] = {}                   # constraint -> index of its arc entered, not yet left
    sides: dict[int, list[tuple[int, ...]]] = {}                       # singular control -> [(before, after)] in order
    for item in arcs:
        kind, c, *rest = item
        if kind == "start":
            # The start is on the limit and the motion rides it from t0 (order 1: the
            # state already satisfies the one condition an entry would impose).
            if rest:
                raise ValueError("a start entry is ('start', constraint)")
            if isinstance(c, str):
                c = list(k.CONSTRAINT_NAMES).index(c)
            c = int(c)
            if not k.EXACT_ARCS[c] or k.CONSTRAINT_ORDERS[c] != 1:
                raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: only order-1 "
                                 "limits with exact arcs can be ridden from the start")
            started.add(len(read))
            open_arcs[c] = len(read)
            read.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
            held_sides.append(())
            continue
        if kind in ("enter", "exit"):
            if rest:
                raise ValueError(f"an {kind} entry is ({kind!r}, constraint)")
            if isinstance(c, str):
                c = list(k.CONSTRAINT_NAMES).index(c)
            c = int(c)
            if kind == "enter":
                if c in open_arcs:
                    raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is entered twice without an exit")
                if not k.EXACT_ARCS[c]:
                    why = k.system.path_constraints[c].unsupported
                    raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
                open_arcs[c] = len(read)
                events.append(("in", len(read)))
                read.append(("boundary", c, k.CONSTRAINT_ORDERS[c]))
                held_sides.append(())
            else:
                if c not in open_arcs:
                    raise ValueError(f"{k.CONSTRAINT_NAMES[c]!r} is left without being entered")
                events.append(("out", open_arcs.pop(c)))
            continue
        if kind in ("boundary", "touch"):
            if rest:
                raise ValueError(f"a {kind} entry is ({kind!r}, constraint)")
            if isinstance(c, str):
                c = list(k.CONSTRAINT_NAMES).index(c)
            if not k.EXACT_ARCS[c]:
                why = k.system.path_constraints[c].unsupported
                raise ValueError(f"path constraint {k.CONSTRAINT_NAMES[c]!r}: {why}")
            q = k.CONSTRAINT_ORDERS[c]
            if kind == "touch" and q < 2 and not (
                    order1_touches and k.system.problem.control_sets and not k.N_SWITCHING):
                raise ValueError("touch points are for constraints of order 2 or more "
                                 "(or order 1 with bounded controls and no bang-bang)")
            if kind == "boundary":
                events += [("in", len(read)), ("out", len(read))]
            else:
                events.append(("touch", len(read)))
            read.append((kind, int(c), q))
            held_sides.append(())
        elif kind in ("singular", "switch"):
            c = switching_index(k, c)
            joined = kind == "singular" and len(rest) == 3 and rest[2] == "joined"
            if joined:
                rest = rest[:2]
                if not read or read[-1][0] != "boundary":
                    raise ValueError("a joined singular arc must follow a boundary arc")
                kind = "singular_joined"
            if kind == "singular_joined" or kind == "singular":
                if len(rest) != 2 or any(r not in ("lower", "upper") for r in rest):
                    raise ValueError("a singular entry is ('singular', control, before, "
                                     "after), with before and after 'lower' or 'upper', "
                                     "optionally followed by 'joined'")
                if not k.SINGULAR_ARCS[c]:
                    why = k.system.singular_unsupported[c]
                    raise ValueError(f"no singular arc for switching function {c}: {why}")
                sides.setdefault(c, []).append(tuple(int(r == "upper") for r in rest))
            elif rest:
                raise ValueError("a switch entry is ('switch', control)")
            events.append(("legacy", len(read)))
            read.append((kind, c, 0))
            held_sides.append(tuple(int(r == "upper") for r in rest))
        else:
            raise ValueError("arc kind must be 'boundary', 'touch', 'singular', 'switch', "
                             f"'enter' or 'exit', got {kind!r}")
    if open_arcs and not open_end:
        raise ValueError(f"{[k.CONSTRAINT_NAMES[c] for c in open_arcs]} entered but never left")
    still_open = set(open_arcs.values())
    in_sequence = any(e[0] == "legacy" for e in events)
    if in_sequence and still_open:
        raise ValueError("arcs open at the end are not supported with singular arcs")
    # Overlapping: an entry or a touch while another limit is ridden.
    nested, depth = False, 0
    for e in events:
        if e[0] != "out" and depth > 0:
            nested = True
        depth += 1 if e[0] == "in" else -1 if e[0] == "out" else 0
    if in_sequence and nested:
        raise ValueError("overlapping boundary arcs are not supported with singular arcs")
    return ArcStructure(read, held_sides, events, started, still_open, in_sequence, nested,
                     first_bounds(read, held_sides, sides))


def first_bounds(
    arcs: Sequence[tuple[str, int, int]],
    held_sides: Sequence[tuple[int, ...]],
    sides: dict[int, list[tuple[int, ...]]],
) -> dict[int, int]:
    """The bound each control with a singular arc holds on the first free arc.

    It is found by walking back from the control's first singular arc over its switches.

    Parameters
    ----------
    arcs : sequence of tuple
        Per arc ``(kind, limit or switching function, order)``.
    held_sides : sequence of tuple
        Per arc, a singular arc's bound before and after it.
    sides : dict
        Per control with a singular arc, those pairs in order.

    Returns
    -------
    dict
        Per such control, 1 for the upper bound and 0 for the lower.

    Raises
    ------
    ValueError
        If the bounds along the structure do not agree with its switches.
    """
    frozen: dict[int, int] = {}
    for c, pairs in sides.items():
        flag = pairs[0][0]
        for kind, cc, _ in arcs:
            if cc == c and kind in ("singular", "singular_joined"):
                break
            if cc == c and kind == "switch":
                flag = 1 - flag
        frozen[c] = flag
    flags = dict(frozen)
    for (kind, c, _), extra in zip(arcs, held_sides, strict=True):
        if kind == "switch":
            if c not in flags:
                raise ValueError(f"switch entries are for controls with a singular arc; "
                                 f"switching function {c} has none")
            flags[c] = 1 - flags[c]
        elif kind in ("singular", "singular_joined"):
            if extra[0] != flags[c]:
                raise ValueError(f"switching function {c}: a singular arc entered from "
                                 f"{'upper' if extra[0] else 'lower'} follows one at "
                                 f"{'upper' if flags[c] else 'lower'}")
            flags[c] = extra[1]
    return frozen
