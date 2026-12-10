"""ParEGO (Knowles, 2006) via SMAC 2.1.0, at full fidelity.

Multi-objective Bayesian optimization by random scalarization. Before every
surrogate refit, SMAC draws new weights and combines the objectives into one
augmented Chebyshev value. The random forest is trained on that value and
proposes the next configuration as in single-objective SMAC.

Corresponds to YAHPO's ParEGO, with two deviations:

- YAHPO used a Gaussian-process surrogate and an LHS initial design of
  4 * d points. SMAC uses a random forest and its Sobol design (31 points
  on lcbench).
- The original ParEGO picks weights from a fixed, evenly spaced set. SMAC
  draws them uniformly and normalizes them, which favours balanced weights.

The ParEGO algorithm must be passed explicitly. Without it, the HPO facade
falls back to a fixed mean of the objectives, which is not ParEGO.
"""

import tempfile
from pathlib import Path
from typing import Any

from ConfigSpace import Configuration
from smac import HyperparameterOptimizationFacade, Scenario
from smac.multi_objective.parego import ParEGO
from smac.runhistory.dataclasses import TrialValue

from src.evaluator import Evaluator


def _not_called(config: Configuration, seed: int = 0) -> list[float]:
    """Placeholder target function. Evaluations go through the ``Evaluator``."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")


class SMACParEGO:
    """ParEGO with SMAC's HPO facade (random forest, log EI), full fidelity.

    After every evaluation (``retrain_after = 1``) the forest is refit and new
    weights theta ~ U[0, 1]^k are drawn and normalized to sum 1. Objectives
    are min-max normalized by the bounds observed so far in the run and
    scalarized as ``max_i theta_i f_i + rho * sum_i theta_i f_i``. The max
    term can reach every Pareto-optimal point, unlike a weighted sum, and the
    small rho term breaks ties. Intensifier and retraining as ``smac-FF``.

    Attributes
    ----------
    facade : str
        Name of the SMAC facade.
    multi_objective_algorithm : str
        Name of the scalarization (ParEGO).
    rho : float
        Weight of the sum term (SMAC's default).
    deterministic, max_config_calls, retrain_after : bool, int, int
        As ``smac-FF``.
    initial_design : str
        Label of the facade's default initial design.
    """

    single_objective = False
    multi_objective = True
    multi_fidelity = False

    facade = "HyperparameterOptimizationFacade"
    multi_objective_algorithm = "ParEGO"
    rho = 0.05
    deterministic = True
    max_config_calls = 1
    retrain_after = 1
    initial_design = "Sobol, 10 per HP, max 25 % of n_trials"

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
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
        """Ask SMAC for a configuration, evaluate it, tell all objective values, ``while can_afford()``.

        The objective names given to SMAC are placeholders (``f0``, ``f1``).
        SMAC only needs their number. Run logs go to a temporary directory
        removed afterwards.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds SMAC, ParEGO's weights and the search space.
        """
        space = evaluator.space(seed)
        objectives = [f"f{i}" for i in range(evaluator.n_objectives)]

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
