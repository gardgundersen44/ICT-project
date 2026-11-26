import tempfile
from pathlib import Path

from ConfigSpace import Configuration
from smac import Scenario, HyperparameterOptimizationFacade
from smac.runhistory.dataclasses import TrialValue

from src.evaluator import Evaluator


def _not_called(config: Configuration, seed: int = 0) -> float:
    """Placeholder target function; evaluations go through the Evaluator."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")

class SMACHFF:
    single_objective = True
    multi_objective = False
    multi_fidelity = False

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)

        # Use temporary directory to store logs from SMAC, as SMAC always writes run logs.
        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                deterministic=True,
                n_trials=int(evaluator.remaining),
                seed=seed,
                output_directory=Path(tmp)
            )
            # Evaluate each config once, since the surrogate is deterministic (same output for same seed).
            intensifier = HyperparameterOptimizationFacade.get_intensifier(
                scenario, max_config_calls=1
            )
            # Refit the random forest after every evaluation, matching SMAC4HPO 1.1.1 used in YAHPO-Gym.
            config_selector = HyperparameterOptimizationFacade.get_config_selector(
                scenario, retrain_after=1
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
                values = evaluator.evaluate(dict(info.config))
                assert len(values) == 1
                smac.tell(info, TrialValue(cost=values[0]))

