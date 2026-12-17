"""The Cython wrapper of one problem's kernels: its template, filled in."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.system import PontryaginSystem

#: The wrapper's source, one topic per file of ``wrapper/``, in the order they are joined.
PARTS = ("declarations", "adapters", "pointwise", "propagation", "boundary_arcs", "batches",
         "boundary_junctions", "boundary_propagation", "singular_arcs")


def _encode_sets(pmp: "PontryaginSystem") -> bytes:
    """The sets of limits ridden at once as one bytes literal: each set's constraint
    indices, the sets separated by 255. A tuple of tuples written out in the module's
    source costs the C compiler memory in proportion to its length (a six-joint arm
    with rate limits has about 94,000 sets); a bytes constant costs nearly nothing."""
    if len(pmp.path_constraints) >= 255:
        raise ValueError("at most 254 path constraints: sets of limits are encoded in bytes")
    return b"\xff".join(bytes(idx) for idx, _ in pmp.boundary_sets)


def render_wrapper(pmp: "PontryaginSystem", prefix: str, header_name: str, macros: Mapping[str, int]) -> str:
    """The wrapper's source for one problem.

    Parameters
    ----------
    pmp : PontryaginSystem
        The system.
    prefix : str
        The C functions' prefix.
    header_name : str
        The generated header's file name.
    macros : mapping
        The kernels' sizes by name (:func:`~auto_optimal_control.codegen.generate_c`).

    Returns
    -------
    str
        The Cython text.
    """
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
    folder = Path(__file__).with_name("wrapper")
    text = "".join((folder / f"{part}.pyx").read_text() for part in PARTS)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text
