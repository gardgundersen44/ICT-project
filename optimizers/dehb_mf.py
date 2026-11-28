import tempfile
from typing import Any

from dehb import DEHB

from src.evaluator import Evaluator, BudgetExhausted


class DEHBOptimizer:
    single_objective = True
    multi_objective = False
    multi_fidelity = True
    eta = 3
    mutation_factor = 0.5
    crossover_prob = 0.5
    strategy = "rand1_bin"
    n_workers = 1
    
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
            "eta": self.eta,
            "mutation_factor": self.mutation_factor,
            "crossover_prob": self.crossover_prob,
            "strategy": self.strategy,
            "n_workers": self.n_workers
        }
        
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed=seed)
        
        with tempfile.TemporaryDirectory(prefix="dehb_") as tmp:
            dehb = DEHB(
                cs=space,
                min_fidelity=evaluator.z_min,
                max_fidelity=evaluator.z_max,
                eta=self.eta,
                mutation_factor=self.mutation_factor,
                crossover_prob=self.crossover_prob,
                strategy=self.strategy,
                seed=seed,
                n_workers=self.n_workers,
                output_path=tmp,
                save_freq="end",          # never reached in ask/tell: no checkpoints written
                log_level="WARNING",
            )
            
            while True:
                job_info = dehb.ask()
                try:
                    (loss,) = evaluator.evaluate(config=dict(job_info["config"]), fidelity=job_info["fidelity"])
                except BudgetExhausted:
                    return
                # DEHB requires a cost to be reported, but only uses it for logging.
                dehb.tell(job_info=job_info, result={
                    "fitness": loss,
                    "cost": 0.0
                })