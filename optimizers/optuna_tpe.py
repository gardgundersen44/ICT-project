from typing import Any

import optuna
from optuna.pruners import MedianPruner
from optuna.trial import TrialState

from src.evaluator import Evaluator, BudgetExhausted
from optimizers.optuna_space import sample_config
from optimizers._fidelity import compute_rungs

class OptunaTPE:
    single_objective = True
    multi_objective = False
    multi_fidelity = True
    eta = 3
    n_startup_trials = 5
    pruner_n_startup_trials = 5
    n_warmup_steps = 0
    interval_steps = 1
    multivariate = False
    constant_liar = False
    prune_at_last_rung = False
    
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
            "sampler": "TPESampler",
            "multivariate": self.multivariate,
            "constant_liar": self.constant_liar,
            "pruner": "MedianPruner",
            "n_startup_trials": self.n_startup_trials,
            "pruner_n_startup_trials": self.pruner_n_startup_trials,
            "n_warmup_steps": self.n_warmup_steps,
            "interval_steps": self.interval_steps,
            "prune_at_last_rung": self.prune_at_last_rung
        }
    
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=self.multivariate,
            constant_liar=self.constant_liar
        )
        pruner = MedianPruner(
            n_startup_trials=self.pruner_n_startup_trials,
            n_warmup_steps=self.n_warmup_steps,
            interval_steps=self.interval_steps
        )
        
        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        space = evaluator.space(seed=seed)
        rungs = compute_rungs(z_min=evaluator.z_min, z_max=evaluator.z_max, eta=self.eta)
        
        while True:
            trial = study.ask()
            config = sample_config(trial=trial, space=space)
            for step, z in enumerate(rungs):
                try:
                    (loss,) = evaluator.evaluate(config=config, fidelity=z)
                except BudgetExhausted:
                    return
                trial.report(value=loss, step=step)
                last = step == len(rungs) - 1
                if (self.prune_at_last_rung or not last) and trial.should_prune():
                    study.tell(trial=trial, state=TrialState.PRUNED)
                    break
            else:
                study.tell(trial=trial, values=loss)
        