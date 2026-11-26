# SMAC featuring multi-fidelity methods featuring Hyperband and BOHB.
import tempfile
from pathlib import Path

from smac import HyperbandFacade, MultiFidelityFacade, Scenario
from ConfigSpace import Configuration

from src.evaluator import Evaluator

def _not_called(config: Configuration, seed: int = 0, budget=None) -> float:
    """Placeholder target function; evaluations go through the Evaluator."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")

class _SMACMultiFidelity:
    single_objective = True
    multi_objective = False
    multi_fidelity = True
    facade: type = HyperbandFacade
    eta = 3
    deterministic = True
    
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
        return 0