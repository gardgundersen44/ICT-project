"""TPE at full fidelity (Bergstra et al., 2011) via Optuna 5.0.

Mirrors the Optuna TPE wrapper of YAHPO Gym's experiment code (yahpo_exps):
univariate TPE with 5 random startup trials and no pruning. One trial is one
full-fidelity evaluation.

Deviations from YAHPO: Optuna 5.0 instead of 2.10. The TPE bandwidth
computation changed between these versions. Optuna 5.0 also changed the
defaults of ``multivariate`` and ``constant_liar``, so both are set
explicitly here.
"""

from typing import Any

import optuna

from optimizers.optuna_space import sample_config
from src.evaluator import Evaluator


class OptunaFF:
    """Univariate TPE, one full-fidelity evaluation per trial.

    TPE splits the evaluated configurations into a good and a bad group by
    a loss quantile and fits a density to each. It proposes the candidate
    that maximizes the ratio of the good to the bad density, which is
    equivalent to maximizing expected improvement under TPE's model.

    Attributes
    ----------
    n_startup_trials : int
        Random trials before TPE starts (5, as yahpo_exps).
    multivariate : bool
        False: one density per hyperparameter (as yahpo_exps).
    constant_liar : bool
        False: only relevant for parallel trials, which are not used.
    """

    single_objective = True
    multi_objective = False
    multi_fidelity = False
    n_startup_trials = 5
    multivariate = False
    constant_liar = False

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "sampler": "TPESampler",
            "n_startup_trials": self.n_startup_trials,
            "multivariate": self.multivariate,
            "constant_liar": self.constant_liar,
            "pruner": None,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Ask a trial, evaluate it at full fidelity, tell the loss, ``while can_afford()``.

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
        study = optuna.create_study(direction="minimize", sampler=sampler)
        space = evaluator.space(seed=seed)
        while evaluator.can_afford():
            trial = study.ask()
            config = sample_config(trial=trial, space=space)
            (loss,) = evaluator.evaluate(config=config)
            study.tell(trial, loss)
