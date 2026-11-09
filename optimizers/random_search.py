from src.evaluator import Evaluator


class RandomSearch:
    multi_objective = True
    single_objective = True

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        space = evaluator.space(seed)
        while evaluator.remaining >= 1:
            sample = space.sample_configuration().get_dictionary()
            evaluator.evaluate(sample)