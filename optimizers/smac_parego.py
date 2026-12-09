"""ParEGO (Knowles, 2006) via SMAC 2.1.0: BO on random augmented-Chebyshev scalarizations."""
import tempfile
from pathlib import Path
from typing import Any

from ConfigSpace import Configuration
from smac import HyperparameterOptimizationFacade, Scenario
from smac.multi_objective.parego import ParEGO
from smac.runhistory.dataclasses import TrialValue

from src.evaluator import Evaluator


def _not_called(config: Configuration, seed: int = 0) -> list[float]:
    """Placeholder target function; evaluations go through the Evaluator."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")


class SMACParEGO:
    """ParEGO with SMAC's HPO facade (random forest, log EI), full fidelity.

    Each surrogate refit (after every evaluation, ``retrain_after = 1``) draws
    new weights theta ~ U[0, 1]^k normalized to sum 1. Objectives are min-max
    normalized by the bounds observed so far in the run and scalarized as
    ``max_i theta_i f_i + rho * sum_i theta_i f_i``. Intensifier and
    retraining as ``smac-FF``.
    """

    single_objective = False
    multi_objective = True
    multi_fidelity = False

    facade = "HyperparameterOptimizationFacade"
    multi_objective_algorithm = "ParEGO"
    rho = 0.05                           # SMAC's default
    deterministic = True
    max_config_calls = 1
    retrain_after = 1
    initial_design = "Sobol, 10 per HP, max 25 % of n_trials"   # facade default

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta.

        Returns
        -------
        dict
            JSON-serializable settings.
        """
        return {
            "facade": self.facade,
            "multi_objective_algorithm": self.multi_objective_algorithm,
            "rho": self.rho,
            "weights": "U[0,1]^k normalized to sum 1, redrawn at every refit",
            "normalization": "min-max over observed costs (SMAC objective_bounds)",
            "deterministic": self.deterministic,
            "max_config_calls": self.max_config_calls,
            "retrain_after": self.retrain_after,
            "initial_design": self.initial_design,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)
        objectives = [f"f{i}" for i in range(evaluator.n_objectives)]

        # SMAC always writes run logs; keep them in a directory removed afterwards.
        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                objectives=objectives,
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
                multi_objective_algorithm=ParEGO(scenario, rho=self.rho),
                overwrite=True,
                logging_level=40,
            )

            while evaluator.can_afford():
                info = smac.ask()
                values = evaluator.evaluate(dict(info.config))
                smac.tell(info, TrialValue(cost=list(values)))