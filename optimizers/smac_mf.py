# SMAC multi-fidelity methods: Hyperband (random) and SMAC-HB (random-forest)
import tempfile
from pathlib import Path
import math
from typing import Any

from smac import HyperbandFacade, MultiFidelityFacade, Scenario
from smac.runhistory.dataclasses import TrialValue
from ConfigSpace import Configuration

from optimizers._fidelity import compute_rungs
from src.evaluator import Evaluator, BudgetExhausted

def _not_called(config: Configuration, seed: int = 0, budget: float | None=None) -> float:
    """Placeholder target function; evaluations go through the Evaluator."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")

class _SMACMultiFidelity:
    single_objective = True
    multi_objective = False
    multi_fidelity = True
    facade: type = HyperbandFacade
    eta = 3
    n_init = 10
    retrain_after = 1
    deterministic = True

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
            "facade": self.facade.__name__,
            "eta": self.eta, 
            "deterministic": self.deterministic,
        }

    def _facade_kwargs(self, scenario: Scenario) -> dict[str, Any]:
         return {}
    
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)
        rungs = compute_rungs(evaluator.z_min, evaluator.z_max, self.eta)
        z_low = rungs[0]
        n_trials = math.ceil(evaluator.budget * evaluator.z_max / z_low)

         # Use temporary directory to store logs from SMAC, as SMAC always writes run logs.
        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                deterministic=self.deterministic,
                n_trials=n_trials,
                min_budget=evaluator.z_min,
                max_budget=evaluator.z_max,
                seed=seed,
                output_directory=Path(tmp)
            )

            intensifier = self.facade.get_intensifier(scenario, eta=self.eta)
            smac = self.facade(
                scenario=scenario,
                target_function=_not_called,
                intensifier=intensifier,
                overwrite=True,
                logging_level=40,
                **self._facade_kwargs(scenario)
            )

            while True:
                info = smac.ask()
                try:
                    (loss,) = evaluator.evaluate(dict(info.config), fidelity=info.budget)
                except BudgetExhausted:
                    return
                smac.tell(info, TrialValue(cost=loss))

class SMACHyperband(_SMACMultiFidelity):
     facade = HyperbandFacade

class SMACHB(_SMACMultiFidelity):
    facade = MultiFidelityFacade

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
            **super().settings, 
            "retrain_after": self.retrain_after, 
            "initial_design": "random",
            "n_init_per_hp": self.n_init
        }

    def _facade_kwargs(self, scenario: Scenario) -> dict[str, Any]:
        return {
            "config_selector": MultiFidelityFacade.get_config_selector(scenario, retrain_after=self.retrain_after),
            "initial_design": MultiFidelityFacade.get_initial_design(scenario, n_configs_per_hyperparamter=self.n_init)
        }