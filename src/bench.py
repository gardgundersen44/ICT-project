"""Quiet construction of YAHPO benchmarks.

Kept in its own module because both ``suite`` and ``parallel`` need it, and
``parallel`` imports from ``suite``. Defining it in either would create an
import cycle.
"""

import contextlib
import io
from typing import Any

from yahpo_gym import BenchmarkSet


def make_bench(scenario: str, **kwargs: Any) -> BenchmarkSet:
    """Create a ``BenchmarkSet`` without YAHPO's citation message.

    The citation is printed to stdout on every construction (once per worker
    process in parallel runs). The references are cited in the report instead.

    Parameters
    ----------
    scenario : str
        YAHPO scenario name, e.g. ``"lcbench"``.
    **kwargs
        Passed on to ``BenchmarkSet``.

    Returns
    -------
    BenchmarkSet
        The constructed benchmark.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return BenchmarkSet(scenario, **kwargs)
