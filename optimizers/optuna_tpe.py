"""TPE with median pruning on Hyperband rungs (multi-fidelity) via Optuna 5.0.

Mirrors the Optuna wrapper of YAHPO Gym's experiment code (yahpo_exps):
the same TPE sampler as ``optuna-FF`` plus Optuna's ``MedianPruner``. Each
trial walks up the rungs from ``compute_rungs`` (lcbench: 2, 6, 17 and 52
epochs). After each rung it is stopped if its loss is worse than the median
of completed trials at that rung.

Pruning is asynchronous. There are no brackets, and each trial decides on
its own. Every rung is a separate call charged in full, so a trial that
survives all rungs costs (2 + 6 + 17 + 52) / 52, about 1.48 full evaluations.

Deviation from YAHPO: no prune check at the last rung. A trial that has
reached full fidelity is always completed (YAHPO checked every step).
"""

from typing import Any

import optuna
from optuna.pruners import MedianPruner
from optuna.trial import TrialState

from optimizers._fidelity import compute_rungs
from optimizers.optuna_space import sample_config
from src.evaluator import BudgetExhausted, Evaluator


class OptunaTPE:
    """Univariate TPE with median pruning on Hyperband rungs.

    Completed trials are told to TPE with their full-fidelity loss. Pruned
    trials are told as pruned, so TPE treats them as bad configurations.
    The median and the startup count consider completed trials only. The
    first 5 trials therefore always run through all rungs.

    Attributes
    ----------
    eta : int
        Reduction factor of the rungs (3, as every Hyperband-based method).
    n_startup_trials : int
        Random trials before TPE starts.
    pruner_n_startup_trials : int
        Completed trials needed before pruning starts.
    n_warmup_steps : int
        Rungs before the first prune check (0: check from the first rung).
    interval_steps : int
        Check every rung.
    multivariate, constant_liar : bool
        As ``optuna-FF``.
    prune_at_last_rung : bool
        False: no prune check at full fidelity.
    """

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
        """Settings used by ``optimize``, recorded in the result meta."""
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
            "prune_at_last_rung": self.prune_at_last_rung,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Run trials rung by rung until the evaluator refuses a call.

        The cost of the next call is only known once the rung is chosen, so
        the loop runs until ``BudgetExhausted`` instead of checking
        ``can_afford``.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds the sampler and the search space.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        sampler = optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=self.multivariate,
            constant_liar=self.constant_liar,
        )
        pruner = MedianPruner(
            n_startup_trials=self.pruner_n_startup_trials,
            n_warmup_steps=self.n_warmup_steps,
            interval_steps=self.interval_steps,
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
                # Not pruned: the trial reached full fidelity, tell its final loss.
                study.tell(trial=trial, values=loss)
