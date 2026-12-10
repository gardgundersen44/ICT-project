"""Exceptions shared across the pipeline.

Kept in its own module so that ``setup_cli``, ``suite`` and ``fidelity`` can
all raise ``SuiteError`` without importing each other (avoids an import cycle).
"""


class SuiteError(ValueError):
    """An invalid suite specification, found while resolving the suite.

    Raised for problems that only show once YAHPO is consulted (level 3 of
    the argument checks): an unknown scenario or instance, a scenario
    without a data folder, an objective not defined for a scenario, a
    chosen fidelity missing from the fidelity space, or a malformed suite
    file. ``run.py`` catches it and exits with code 1 and a one-line message
    instead of a traceback.

    Subclasses ``ValueError`` so callers that already handle ``ValueError``
    keep working.
    """
