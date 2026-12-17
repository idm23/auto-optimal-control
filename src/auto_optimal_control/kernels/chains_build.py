"""Building the compiled flow of integrator chains (``chains_template.pyx``)."""

import functools
import hashlib
import importlib.metadata
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    pass

_SETUP = """\
from Cython.Build import cythonize
from setuptools import Extension, setup

MOD = {mod!r}
flags = ["/O2", "/fp:precise"] if __import__("os").name == "nt" else ["-O3", "-g0", "-ffp-contract=off"]
setup(name=MOD, script_args=["build_ext", "--inplace"],
      ext_modules=cythonize([Extension(MOD, [MOD + ".pyx"], extra_compile_args=flags)],
                            language_level=3, quiet=True))
"""


class CompiledLaw(Protocol):
    """``Law`` of the compiled flow (``chains_template.pyx``) at one parameter vector."""

    L0: float                 # the running cost's constant term

    def propagate(
        self, tau: float, z0: ArrayLike, stm: bool, cost: bool,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, float, NDArray[np.float64]]:
        """``z``, ``Phi`` (or None), ``int (L(u) - L(0)) dt`` and ``z'`` after ``tau`` from ``z0``."""
        ...
    def rhs(self, z: ArrayLike) -> NDArray[np.float64]:
        """``z' = F(z)``."""
        ...
    def sample(self, taus: ArrayLike, z0: ArrayLike) -> NDArray[np.float64]:
        """The states and costates after each of ``taus``, from ``z0``."""
        ...


@functools.cache
def compiled(cache_dir: Path | None = None) -> ModuleType | None:
    """The compiled flow (``chains_template.pyx``), built once into the kernel cache;
    ``None`` if it cannot be built (the NumPy flow is used then).

    Parameters
    ----------
    cache_dir : Path | None, default None
        Where built modules are kept (default: the kernels' cache).

    Returns
    -------
    ModuleType | None
        The module, or ``None``.
    """
    from auto_optimal_control.kernels import compiler
    try:
        text = Path(__file__).with_name("chains_template.pyx").read_text()
        h = hashlib.sha256()
        for part in (text, _SETUP, importlib.metadata.version("Cython"), sys.version):
            h.update(part.encode())
            h.update(b"\0")
        mod = "aoc_chains_" + h.hexdigest()[:16]
        root = Path(cache_dir) if cache_dir is not None else compiler.cache_root()
        root.mkdir(parents=True, exist_ok=True)
        final = root / mod
        path = compiler.find_extension(final, mod)
        if path is None:
            tmp = tempfile.mkdtemp(prefix=mod + ".", dir=root)
            try:
                compiler.compile_extension(tmp, mod, {mod + ".pyx": text, "setup.py": _SETUP.format(mod=mod)},
                                           False)
                try:
                    Path(tmp).rename(final)
                except OSError:          # another process finished first
                    shutil.rmtree(tmp, ignore_errors=True)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            path = compiler.find_extension(final, mod)
        if path is None:
            return None
        return compiler.load_extension(mod, path)
    except Exception:                    # no compiler: the NumPy flow still works
        return None
