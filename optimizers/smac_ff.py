import tempfile
from pathlib import Path
from typing import Any

from ConfigSpace import Configuration
from smac import Scenario, HyperparameterOptimizationFacade
from smac.runhistory.dataclasses import TrialValue

from src.evaluator import Evaluator


def _not_called(config: Configuration, seed: int = 0) -> float:
    """Placeholder target function; evaluations go through the Evaluator."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")

class SMACFF:
    single_objective = True
    multi_objective = False
    multi_fidelity = False
    deterministic = True
    max_config_calls = 1
    retrain_after = 1
    initial_design= "Sobol, 10 per HP, max 25 % of n_trials"
    facade = "HyperparameterOptimizationFacade"
    n_trials = "budget"
    
    @property
    def settings(self) -> dict[str, Any]:
        """
        Settings used by ``optimize``, recorded in the result meta.
    
        Returns
        -------
        dict
            JSON-serializable settings.
        """
        return {
            "facade": self.facade,
            "deterministic": self.deterministic,
            "max_config_calls": self.max_config_calls,
            "retrain_after": self.retrain_after,
            "initial_design": self.initial_design,
            "n_trials": self.n_trials
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)

        # Use temporary directory to store logs from SMAC, as SMAC always writes run logs.
        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                deterministic=self.deterministic,
                n_trials=int(evaluator.remaining),
                seed=seed,
                output_directory=Path(tmp)
            )
            # Evaluate each config once, since the surrogate is deterministic (same output for same seed).
            intensifier = HyperparameterOptimizationFacade.get_intensifier(
                scenario, max_config_calls=self.max_config_calls
            )
            # Refit the random forest after every evaluation, matching SMAC4HPO 1.1.1 used in YAHPO-Gym.
            config_selector = HyperparameterOptimizationFacade.get_config_selector(
                scenario, retrain_after=self.retrain_after
                )
            smac = HyperparameterOptimizationFacade(
                scenario=scenario, 
                target_function=_not_called,
                intensifier=intensifier,
                config_selector=config_selector,
                overwrite=True,
                logging_level=40
            )

            while evaluator.can_afford():
                info = smac.ask()
                (loss,) = evaluator.evaluate(dict(info.config))
                smac.tell(info, TrialValue(cost=loss))

