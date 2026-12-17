"""Compile the generated C kernels into an importable module, with a cache.

:func:`build_kernels` prints a :class:`~auto_optimal_control.pontryagin.PontryaginSystem`
as C (:mod:`auto_optimal_control.codegen`) and adds a Cython wrapper that plugs
the kernels into fast-numerical-integration's GIL-free C API. It compiles both
and returns :class:`Kernels`.

Builds are cached by a hash of the generated code and of the toolchain
(Python, Cython, FNI's ``.pxd``). The first build of a problem takes a few
seconds; later calls, in this process or another, load the cached module.
The cache lives in ``$AUTO_OPTIMAL_CONTROL_CACHE``, or else
``$XDG_CACHE_HOME/auto-optimal-control`` (``~/.cache/auto-optimal-control``).

A C compiler is required, as for any Cython extension.
"""

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from hybrid_variational_compiler.rewrite import Rewriter, RewriteSettings, available

from auto_optimal_control.codegen import generate_c
from auto_optimal_control.kernels.compiler import (
    SETUP,
    BuildError,
    cache_root,
    compile_extension,
    find_extension,
    fingerprint,
    fni_include,
    load_extension,
)
from auto_optimal_control.kernels.library import Kernels
from auto_optimal_control.kernels.printing import c_identifier
from auto_optimal_control.kernels.sampled import Trajectory, running_cost
from auto_optimal_control.kernels.wrapper_text import render_wrapper

if TYPE_CHECKING:
    from auto_optimal_control.symbolic.system import PontryaginSystem

__all__ = [
    "DEFAULT_REWRITE",
    "BuildError",
    "Kernels",
    "Trajectory",
    "build_kernels",
    "cache_root",
    "running_cost",
]


#: The rewrites the kernels' C gets by default
#: (:class:`hybrid_variational_compiler.rewrite.RewriteSettings`).
DEFAULT_REWRITE = RewriteSettings()


def build_kernels(
    pmp: "PontryaginSystem",
    name: str | None = None,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    verbose: bool = False,
    rewrite: RewriteSettings | None = DEFAULT_REWRITE,
) -> "Kernels":
    """Generate, compile (or load from the cache) and return the kernels of ``pmp``.

    With ``rewrite`` (None: off) the graph steps are printed by the cheaper programs
    equality saturation finds (:mod:`hybrid_variational_compiler.rewrite`; nothing is
    rewritten where egglog is not installed). That takes minutes on a large problem,
    so the cache is keyed on the plain C and the settings, and the rewrites run only
    when the kernels are compiled.

    Parameters
    ----------
    pmp : PontryaginSystem
        The derived system (:func:`~auto_optimal_control.pontryagin.derive`).
    name : str | None, default None
        Name of the module (default: the problem's).
    cache_dir : Path | None, default None
        Where built modules are kept (default: :func:`cache_root`).
    force : bool, default False
        Rebuild even if a cached module exists.
    verbose : bool, default False
        Log the compiler's output.
    rewrite : RewriteSettings | None, default DEFAULT_REWRITE
        Settings of the rewrites, or ``None`` for none.

    Returns
    -------
    Kernels
        The compiled kernels.

    Raises
    ------
    BuildError
        If the compiler fails.
    """
    ident = c_identifier(name or pmp.problem.name)
    prefix, header, source, macros = generate_c(pmp, ident)
    probe = "aoc_" + ident
    wrapper = render_wrapper(pmp, prefix, probe + "_kernels.h", macros)
    key = fingerprint(header, source, wrapper, SETUP, "" if rewrite is None else rewrite.fingerprint())
    mod = f"aoc_{ident}_{key[:16]}"
    header_name = mod + "_kernels.h"
    wrapper = wrapper.replace(probe + "_kernels.h", header_name)

    root = Path(cache_dir) if cache_dir is not None else cache_root()
    root.mkdir(parents=True, exist_ok=True)
    final = root / mod
    path = None if force else find_extension(final, mod)
    if path is not None and (final / f"{mod}_kernels.c").exists():
        source = (final / f"{mod}_kernels.c").read_text()       # the C that was compiled
    if path is None and rewrite is not None and available():
        rewritten = generate_c(pmp, ident, Rewriter(rewrite))
        if rewritten[0] != prefix or rewritten[1] != header or rewritten[3] != macros:
            raise RuntimeError("rewriting changed the kernels' interface, not only their bodies")
        source = rewritten[2]
    source = source.replace("{header}", header_name)
    if path is None:
        if force and final.exists():
            shutil.rmtree(final)
        tmp = tempfile.mkdtemp(prefix=mod + ".", dir=root)
        try:
            compile_extension(tmp, mod, {
                mod + ".pyx": wrapper,
                header_name: header,
                mod + "_kernels.c": source,
                "setup.py": SETUP.format(mod=mod, fni_include=fni_include()),
            }, verbose)
            try:
                Path(tmp).rename(final)
            except OSError:              # another process finished first
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        path = find_extension(final, mod)
        if path is None:
            raise BuildError(f"{mod} was built, but no extension module was found in {final}")
    module = load_extension(mod, path)
    return Kernels(pmp, module, prefix, header, source, Path(path))
