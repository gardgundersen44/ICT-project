"""Canonical objective names and their columns in each YAHPO scenario family.

The CLI accepts canonical names (``--objectives accuracy logloss``). Each
scenario family stores the same quantity under its own column name, and
sometimes in the opposite direction. This module maps one to the other and
records whether the column is minimized. The analysis relies on that flag,
so every metric can be compared as a loss.
"""

from dataclasses import dataclass

from src.errors import SuiteError


@dataclass(frozen=True)
class Column:
    """One output column of a YAHPO surrogate.

    Attributes
    ----------
    name : str
        Column name as returned by ``objective_function`` (e.g. ``"val_accuracy"``).
    minimize : bool
        Whether lower values are better. Maximized columns are negated by the
        ``Evaluator`` before they reach an optimizer.
    """

    name: str
    minimize: bool


def family(scenario: str) -> str:
    """Scenario family: the part of the name before the first underscore.

    ``"rbv2_svm"`` gives ``"rbv2"``, and ``"lcbench"`` stays ``"lcbench"``.
    """
    return scenario.split("_")[0]


OBJECTIVES: dict[str, dict[str, Column]] = {
    "accuracy": {
        "lcbench": Column("val_accuracy", minimize=False),
        "nb301": Column("val_accuracy", minimize=False),
        "rbv2": Column("acc", minimize=False),
        "iaml": Column("mmce", minimize=True),  # mmce = 1 - accuracy, hence minimize.
    },
    "logloss": {
        "lcbench": Column("val_cross_entropy", minimize=True),
        "rbv2": Column("logloss", minimize=True),
        "iaml": Column("logloss", minimize=True),
    },
    "bac": {
        "lcbench": Column("val_balanced_accuracy", minimize=False),
        "rbv2": Column("bac", minimize=False),
    },
    "runtime": {
        "lcbench": Column("time", minimize=True),  # Training time up to the evaluated epoch.
        "nb301": Column("runtime", minimize=True),
        "rbv2": Column("timetrain", minimize=True),
        "iaml": Column("timetrain", minimize=True),
    },
    "f1": {
        "rbv2": Column("f1", minimize=False),
        "iaml": Column("f1", minimize=False),
    },
    "auc": {
        "rbv2": Column("auc", minimize=False),
        "iaml": Column("auc", minimize=False),
    },
}
"""Canonical objective -> scenario family -> column in ``yahpo_data``.

A family missing under an objective means that objective is not available
for it. Note for rbv2: the YAHPO authors report that ``f1`` is often NaN for
multi-class tasks (defined for binary tasks only) and ``auc`` is often close
to 1 (source: Syne Tune's ``yahpo.md``).
"""


def resolve_objectives(
    scenario: str, objectives: list[str], y_names: list[str]
) -> tuple[Column, ...]:
    """Map canonical objective names to the scenario's columns.

    Part of the level-3 suite checks: each objective must be defined for the
    scenario's family and its column must exist in the scenario's outputs.

    Parameters
    ----------
    scenario : str
        YAHPO scenario name, e.g. ``"lcbench"``.
    objectives : list of str
        Canonical objective names in the order given on the command line.
    y_names : list of str
        Output columns of the scenario's surrogate.

    Returns
    -------
    tuple of Column
        One column per objective, in the same order.

    Raises
    ------
    SuiteError
        If an objective is not defined for the family, its column is missing
        from ``y_names``, or two objectives map to the same column.
    """
    columns = []
    scenario_family = family(scenario)
    for obj in objectives:
        if scenario_family not in OBJECTIVES[obj]:
            raise SuiteError(f"The objective {obj!r} is not defined for the scenario {scenario!r}.")

        column = OBJECTIVES[obj][scenario_family]
        if column.name not in y_names:
            raise SuiteError(
                f"OBJECTIVES maps {obj!r} to {column.name!r} for family {scenario_family!r}, "
                f"but scenario {scenario!r} has no such column."
            )
        columns.append(column)

    if len({c.name for c in columns}) != len(columns):
        raise SuiteError(f"The objectives {objectives} map to the same column in {scenario!r}.")

    return tuple(columns)
