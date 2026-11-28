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