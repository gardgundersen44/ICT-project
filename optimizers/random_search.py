from src.evaluator import Evaluator


class RandomSearch:
    multi_objective = True
    single_objective = True
    multi_fidelity = False

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)
        while evaluator.can_afford():
            sample = space.sample_configuration().get_dictionary()
            evaluator.evaluate(sample)