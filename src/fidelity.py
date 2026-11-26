
from src.errors import SuiteError
from src.objectives import family

CHOSEN_FIDELITY: dict[str, str] = {
    "lcbench": "epoch",
    "nb301": "epoch",
    "rbv2": "trainsize",
    "iaml": "trainsize"
} 

def resolve_fidelity(scenario: str, fidelity_names: list[str]) -> str:
    scenario_family = family(scenario)
    if scenario_family not in CHOSEN_FIDELITY:
        raise SuiteError(f"No chosen fidelity defined for scenario {scenario!r}.")

    name = CHOSEN_FIDELITY[scenario_family]
    if name not in fidelity_names:
        raise SuiteError(
            f"CHOSEN_FIDELITY maps family {scenario_family!r} to {name!r}, "
            f"but scenario {scenario!r} has fidelity parameters {fidelity_names}."
        )
    return name