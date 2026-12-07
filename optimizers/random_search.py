from typing import Any

from src.evaluator import Evaluator


class RandomSearch:
    multi_objective = True
    single_objective = True
    multi_fidelity = False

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
            "sampler": "ConfigSpace sample_configuration"
        }
        
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)
        while evaluator.can_afford():
            sample = space.sample_configuration().get_dictionary()
            evaluator.evaluate(sample)
   
            
class RandomSearchX4(RandomSearch):
    """
    Random search with 4x the evaluations at 1/4 cost each (YAHPO's ``randomx4``).

    A reference rather than a competitor: a model-based method that does not
    beat it gains less from its model than four times as many random
    evaluations would.
    """
    cost_scale = 0.25
    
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
            **super().settings, "cost_scale": self.cost_scale
        }