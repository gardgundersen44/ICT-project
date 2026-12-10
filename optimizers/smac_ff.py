"""SMAC at full fidelity via SMAC 2.1.0's ``HyperparameterOptimizationFacade``.

Bayesian optimization with a random-forest surrogate and log expected
improvement (Hutter et al., 2011; Lindauer et al., 2022). Corresponds to
YAHPO's SMAC (SMAC4HPO 1.1.1). The facade defaults were checked to match
that version. SMAC is driven through ask/tell, so every evaluation goes
through the ``Evaluator``.

The initial design is SMAC's Sobol design with 10 configurations per
hyperparameter, capped at 25 % of ``n_trials``. For lcbench that is
min(70, floor(0.25 * 126)) = 31 configurations. They end at 31/126 = 0.246
of the budget, which is where SMAC's anytime curve drops sharply.

SMAC's run-history encoder for this facade min-max scales the costs before
taking the log, so negative costs (negated accuracy) are handled correctly.
"""

import tempfile
from pathlib import Path
from typing import Any

from ConfigSpace import Configuration
from smac import HyperparameterOptimizationFacade, Scenario
from smac.runhistory.dataclasses import TrialValue

from src.evaluator import Evaluator


def _not_called(config: Configuration, seed: int = 0) -> float:
    """Placeholder target function. Evaluations go through the ``Evaluator``."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")


class SMACFF:
    """SMAC (random forest + log EI) at full fidelity.

    Attributes
    ----------
    deterministic : bool
        True: the surrogate benchmark returns the same value for the same
        configuration, so repeated evaluations are pointless.
    max_config_calls : int
        1: each configuration is evaluated once (no intensification repeats).
    retrain_after : int
        1: the random forest is refit after every evaluation, as in SMAC4HPO
        1.1.1 used by YAHPO.
    initial_design : str
        Label of the facade's default initial design (see the module docstring).
    facade : str
        Name of the SMAC facade.
    n_trials : str
        Label: ``n_trials`` is set to the budget, one trial per evaluation.
    """

    single_objective = True
    multi_objective = False
    multi_fidelity = False
    deterministic = True
    max_config_calls = 1
    retrain_after = 1
    initial_design = "Sobol, 10 per HP, max 25 % of n_trials"
    facade = "HyperparameterOptimizationFacade"
    n_trials = "budget"

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "facade": self.facade,
            "deterministic": self.deterministic,
            "max_config_calls": self.max_config_calls,
            "retrain_after": self.retrain_after,
            "initial_design": self.initial_design,
            "n_trials": self.n_trials,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Ask SMAC for a configuration, evaluate it, tell the loss, ``while can_afford()``.

        SMAC always writes run logs. They go to a temporary directory that is
        removed afterwards, one per run, so parallel workers never share it.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds SMAC and the search space.
        """
        space = evaluator.space(seed)

        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                deterministic=self.deterministic,
                n_trials=int(evaluator.remaining),
                seed=seed,
                output_directory=Path(tmp),
            )
            intensifier = HyperparameterOptimizationFacade.get_intensifier(
                scenario, max_config_calls=self.max_config_calls
            )
            config_selector = HyperparameterOptimizationFacade.get_config_selector(
                scenario, retrain_after=self.retrain_after
            )
            smac = HyperparameterOptimizationFacade(
                scenario=scenario,
                target_function=_not_called,
                intensifier=intensifier,
                config_selector=config_selector,
                overwrite=True,
                logging_level=40,
            )

            while evaluator.can_afford():
                info = smac.ask()
                (loss,) = evaluator.evaluate(dict(info.config))
                smac.tell(info, TrialValue(cost=loss))
