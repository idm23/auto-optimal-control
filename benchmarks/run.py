"""Run the benchmarks and compare with the literature.

    uv run python benchmarks/run.py                 # all
    uv run python benchmarks/run.py robot_arm earth_mars
    uv run python benchmarks/run.py --markdown benchmarks/RESULTS.md
"""

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problems import ALL, Result

logger = logging.getLogger(__name__)


def table(results: Sequence[Result]) -> str:
    """The results as a Markdown table.

    Parameters
    ----------
    results : Sequence[Result]
        The results.

    Returns
    -------
    str
        The text.
    """
    lines = ["| Benchmark | Quantity | Indirect (this package) | Reference | Rel. diff | Source | Time (s) |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.benchmark} | {r.quantity} | {r.value:.10g} | {r.reference:.10g} | "
                     f"{r.rel_error:.1e} {'ok' if r.ok else 'FAIL'} | {r.source} | {r.seconds:.1f} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmarks and print their table.

    Parameters
    ----------
    argv : Sequence[str] | None, default None
        Command-line arguments (default: the process's).

    Returns
    -------
    int
        The process's exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="benchmarks to run (default: all)")
    parser.add_argument("--cache-dir", default=None, help="kernel build cache")
    parser.add_argument("--markdown", default=None, help="write the results table to this file")
    args = parser.parse_args(argv)
    names = args.names or list(ALL)
    results = []
    for name in names:
        t0 = time.perf_counter()
        rows = ALL[name](cache_dir=args.cache_dir)
        results += rows
        for r in rows:
            logger.info(f"{r.benchmark:16s} {r.quantity:40s} {r.value:.10g}  ref {r.reference:.10g}  "
                        f"rel {r.rel_error:.1e} {'ok' if r.ok else 'FAIL'}  {r.details}")
        logger.info(f"  ({time.perf_counter() - t0:.1f} s)")
    text = table(results)
    logger.info("\n" + text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
