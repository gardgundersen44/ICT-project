import optuna

from src.evaluator import Evaluator
from optimizers.optuna_space import sample_config

class OptunaFF:
    single_objective = True
    multi_objective = False
    multi_fidelity = False

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        # Settings are configured to match YAHPO Gym's version. 
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=5,
            multivariate=False,
            constant_liar=False
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        space = evaluator.space(seed)
        while evaluator.can_afford():
            trial = study.ask()
            config = sample_config(trial, space)
            values = evaluator.evaluate(config)
            assert len(values) == 1
            study.tell(trial, values[0])