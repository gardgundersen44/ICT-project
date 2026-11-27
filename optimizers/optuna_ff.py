import optuna

from src.evaluator import Evaluator
from optimizers.optuna_space import sample_config

class OptunaFF:
    single_objective = True
    multi_objective = False
    multi_fidelity = False
    n_startup_trials = 5
    
    @property
    def settings(self) -> dict:
        return {
            "sampler": "TPE",
            "n_startup_trials": self.n_startup_trials,
            "multivariate": False,
            "constant_liar": False
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        # Settings are configured to match YAHPO Gym's version. 
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=False,
            constant_liar=False
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        space = evaluator.space(seed=seed)
        while evaluator.can_afford():
            trial = study.ask()
            config = sample_config(trial=trial, space=space)
            (loss,) = evaluator.evaluate(config=config)
            study.tell(trial, loss)