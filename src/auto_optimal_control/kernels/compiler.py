"""Compiling an extension module into the cache, and loading it."""

import hashlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import fast_numerical_integration

logger = logging.getLogger(__name__)


SETUP = '''\
import os

from concurrent.futures import ThreadPoolExecutor

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

MOD = {mod!r}
FNI_INCLUDE = {fni_include!r}
# As in fast-numerical-integration: no FMA contraction, so results do not
# depend on the compiler's choice to fuse multiply-adds. The kernels are the hot code. The
# wrapper is mostly argument handling, megabytes of it, and takes far longer to optimize than
# the kernels of a small problem; -O1 solves as fast as -O3, where -O0 does not. No debug info:
# Python's own flags would ask for it.
if os.name == "nt":
    KERNELS, WRAPPER = ["/O2", "/fp:precise"], ["/O1", "/fp:precise"]
else:
    KERNELS = ["-O3", "-g0", "-ffp-contract=off"]
    WRAPPER = ["-O1", "-g0", "-ffp-contract=off"]


class Build(build_ext):
    """The kernels with their own flags, alongside the wrapper."""

    def build_extension(self, ext):
        compiler, link = self.compiler, self.compiler.link_shared_object
        with ThreadPoolExecutor(1) as pool:
            kernels = pool.submit(compiler.compile, [MOD + "_kernels.c"],
                                  output_dir=self.build_temp, extra_postargs=KERNELS)
            compiler.link_shared_object = lambda objects, *args, **kwargs: link(
                [*objects, *kernels.result()], *args, **kwargs)
            super().build_extension(ext)


ext = Extension(MOD, [MOD + ".pyx"], extra_compile_args=WRAPPER)
setup(
    name=MOD,
    ext_modules=cythonize([ext], include_path=[FNI_INCLUDE], quiet=True,
                          compiler_directives={{"language_level": 3}}),
    cmdclass={{"build_ext": Build}},
    script_args=["build_ext", "--inplace"],
)
'''


class BuildError(RuntimeError):
    """The generated kernels failed to compile; the message holds the build log."""


def cache_root() -> Path:
    """The directory built kernels are kept in (the module docs of :mod:`auto_optimal_control.build`).

    Returns
    -------
    Path
        The directory.
    """
    env = os.environ.get("AUTO_OPTIMAL_CONTROL_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "auto-optimal-control"


def fni_include() -> str:
    """The directory Cython finds ``fast_numerical_integration``'s ``.pxd`` files under.

    Returns
    -------
    str
        The directory.
    """
    return str(Path(fast_numerical_integration.__file__).parent.parent)


def fingerprint(*texts: str) -> str:
    """Hash generated sources with what else a build depends on.

    That is FNI's C interface, the versions of Cython and Python, and the platform.

    Parameters
    ----------
    *texts : str
        The sources.

    Returns
    -------
    str
        The hash.
    """
    h = hashlib.sha256()
    pxd = Path(fast_numerical_integration.__file__).with_name("integrators.pxd")
    for part in (*texts, pxd.read_text(), importlib.metadata.version("Cython"), sys.version, platform.machine(),
                 platform.system()):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def find_extension(directory: str | Path, mod: str) -> str | None:
    """The built extension module in a directory, if there is one.

    Parameters
    ----------
    directory : str | Path
        Where to look.
    mod : str
        The module's name.

    Returns
    -------
    str | None
        Its path, or ``None``.
    """
    hits = [*sorted(Path(directory).glob(mod + "*.so")), *sorted(Path(directory).glob(mod + "*.pyd"))]
    return str(hits[0]) if hits else None


def compile_extension(directory: str, mod: str, files: Mapping[str, str], verbose: bool) -> None:
    """Write a build's files and compile them.

    Parameters
    ----------
    directory : str
        Where they are written.
    mod : str
        The module's name.
    files : Mapping[str, str]
        The text of each file, by name.
    verbose : bool
        Log the compiler's output.

    Raises
    ------
    BuildError
        If the build fails; the message ends with its log.
    """
    for fname, text in files.items():
        Path(directory, fname).write_text(text)
    proc = subprocess.run([sys.executable, "setup.py"], cwd=directory, capture_output=True,
                          text=True)
    if verbose:
        logger.info('%s\n%s', proc.stdout, proc.stderr)
    if proc.returncode != 0 or find_extension(directory, mod) is None:
        log = (proc.stdout + "\n" + proc.stderr)[-8000:]
        raise BuildError(f"building {mod} failed in {directory}:\n{log}")


def load_extension(mod: str, path: str) -> ModuleType:
    """Import an extension module from its file, once per process.

    Parameters
    ----------
    mod : str
        The module's name.
    path : str
        The file.

    Returns
    -------
    ModuleType
        The module.

    Raises
    ------
    BuildError
        If the file is not a loadable extension module.
    """
    if mod in sys.modules:
        return sys.modules[mod]
    spec = importlib.util.spec_from_file_location(mod, path)
    if spec is None or spec.loader is None:
        raise BuildError(f"{path} is not a loadable extension module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[mod] = module
    return module
