"""The fidelity parameter that multi-fidelity optimizers vary, per scenario family.

Some YAHPO scenarios have more than one fidelity parameter (rbv2:
``trainsize`` and ``repl``). The study varies exactly one per family. Every
other fidelity parameter is fixed at its upper bound by the ``Evaluator``.
"""

from src.errors import SuiteError
from src.objectives import family

CHOSEN_FIDELITY: dict[str, str] = {
    "lcbench": "epoch",
    "nb301": "epoch",
    "rbv2": "trainsize",
    "iaml": "trainsize",
}
"""Scenario family -> the fidelity parameter varied by multi-fidelity optimizers.

``epoch`` for the neural-network families and the training-set fraction
``trainsize`` for the rbv2 and iaml families. rbv2's ``repl`` (number of
resampling replications) is fixed at its upper bound of 10.
"""


def resolve_fidelity(scenario: str, fidelity_names: list[str]) -> str:
    """Return the chosen fidelity parameter of ``scenario``.

    Part of the level-3 suite checks: the mapping in ``CHOSEN_FIDELITY`` must
    name a parameter that actually exists in the scenario's fidelity space.

    Parameters
    ----------
    scenario : str
        YAHPO scenario name, e.g. ``"lcbench"`` or ``"rbv2_svm"``.
    fidelity_names : list of str
        Names of all fidelity parameters of the scenario (from its fidelity space).

    Returns
    -------
    str
        The chosen fidelity parameter, e.g. ``"epoch"``.

    Raises
    ------
    SuiteError
        If the scenario's family has no chosen fidelity, or the chosen name is
        not among the scenario's fidelity parameters.
    """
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
