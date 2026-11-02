from dataclasses import dataclass
from src.errors import SuiteError

@dataclass(frozen=True)
class Column:
    name: str
    minimize: bool

def family(scenario: str) -> str:
    return scenario.split("_")[0]

# Define mappings of canonical metric and family to actual metric name in the given scenario appearing in yahpo_data.

OBJECTIVES: dict[str, dict[str, Column]] = {
    "accuracy": {
        "lcbench": Column("val_accuracy", minimize=False),
        "nb301": Column("val_accuracy", minimize=False),
        "rbv2": Column("acc", minimize=False),
        "iaml": Column("mmce", minimize=True) # mmce = 1 - accuracy, hence minimize.
    },
    "logloss": {
        "lcbench": Column("val_cross_entropy", minimize=True),
        "rbv2": Column("logloss", minimize=True),
        "iaml": Column("logloss", minimize=True)
    },
    "bac": {
        "lcbench": Column("val_balanced_accuracy", minimize=False),
        "rbv2": Column("bac", minimize=False)
    },
    "runtime": {
        "lcbench": Column("time", minimize=True), # training time up to the evaluated epoch.
        "nb301": Column("runtime", minimize=True),
        "rbv2": Column("timetrain", minimize=True),
        "iaml": Column("timetrain", minimize=True)
    },
    "f1": {
        "rbv2": Column("f1", minimize=False),
        "iaml": Column("f1", minimize=False)
    },
    "auc": {
        "rbv2": Column("auc", minimize=False),
        "iaml": Column("auc", minimize=False)
    }
}

def resolve_objectives(scenario: str, objectives: list[str], y_names: list[str]) -> tuple[Column, ...]:
    columns = []
    scenario_family = family(scenario)
    for obj in objectives:
        if scenario_family not in OBJECTIVES[obj]:
            raise SuiteError(f"The objective {obj!r} is not defined for the scenario {scenario!r}.")

        column = OBJECTIVES[obj][scenario_family]
        if column.name not in y_names:
            raise SuiteError(f"OBJECTIVES maps {obj!r} to {column.name!r} for family {scenario_family!r}, but scenario {scenario!r} has no such column.")

        columns.append(column)

    if len({c.name for c in columns}) != len(columns):
       raise SuiteError(f"The objectives {objectives} map to the same column in {scenario!r}.")
    
    return tuple(columns)
