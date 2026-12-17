"""Shared fixtures: compiled kernels for every example, built once per session.

The kernels are built into a fresh temporary cache, so the tests always
exercise code generation and compilation from scratch.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from auto_optimal_control import examples
from auto_optimal_control.build import build_kernels
from auto_optimal_control.numeric import NumericSystem
from auto_optimal_control.pontryagin import derive
from auto_optimal_control.robot import SIX_JOINT_LINKS, jerk_controlled_arm

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.config import Config
    from _pytest.config.argparsing import Parser
    from _pytest.python import Function
    from pytest import TempPathFactory

    from auto_optimal_control.build import Kernels
    from auto_optimal_control.pontryagin import PontryaginSystem

# Examples whose singular arcs are derived (exact singular-arc shooting).
SINGULAR = {"singular_regulator", "goddard", "goddard_q"}


def pytest_addoption(parser: "Parser") -> None:
    """Add ``--runslow``, which runs the tests marked slow."""
    parser.addoption("--runslow", action="store_true", default=False,
                     help="run tests marked slow (the literature benchmarks)")


def pytest_collection_modifyitems(config: "Config", items: "Sequence[Function]") -> None:
    """Skip the tests marked slow unless ``--runslow`` is given."""
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow; use --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def kernel_cache(tmp_path_factory: "TempPathFactory") -> "Path":
    """A directory for compiled kernels, shared by the session."""
    return tmp_path_factory.mktemp("aoc-cache")


@pytest.fixture(scope="session")
def compiled(kernel_cache: "Path") -> "dict[str, tuple[PontryaginSystem, NumericSystem, Kernels]]":
    """name -> (PontryaginSystem, NumericSystem, Kernels)."""
    systems = {name: derive(problem, singular=name in SINGULAR)
               for name, problem in examples.all_examples().items()}
    # Each build is a compiler subprocess, so threads build in parallel.
    with ThreadPoolExecutor(len(systems)) as pool:
        kernels = {name: pool.submit(build_kernels, pmp, name, cache_dir=kernel_cache)
                   for name, pmp in systems.items()}
        return {name: (pmp, NumericSystem(pmp), kernels[name].result())
                for name, pmp in systems.items()}


@pytest.fixture(scope="module")
def arm_kernels(kernel_cache: "Path") -> "tuple[PontryaginSystem, Kernels]":
    """The six-joint arm under jerk control, derived and compiled."""
    pmp = derive(jerk_controlled_arm(SIX_JOINT_LINKS, name="six_joint_arm"))
    return pmp, build_kernels(pmp, cache_dir=kernel_cache)
