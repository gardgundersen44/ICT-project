"""Optuna multi-objective samplers: NSGA-II and MOTPE (full fidelity)."""
from typing import Any

import optuna
from optuna.samplers import BaseSampler, NSGAIISampler, TPESampler

from optimizers.optuna_space import sample_config
from src.evaluator import Evaluator

class _OptunaMultiObjective:
    """
    Ask/tell loop shared by the Optuna multi-objective samplers.

    Every objective is minimized (the Evaluator returns maximized metrics
    negated); one trial per full-fidelity evaluation, ``while can_afford()``.
    Subclasses set the sampler via ``_sampler`` and report it in ``settings``.
    """
    
    single_objective = False
    multi_objective = True
    multi_fidelity = False
    
    def _sampler(self, seed: int) -> BaseSampler:
        raise NotImplementedError
    
    @property
    def settings(self) -> dict[str, Any]:
        raise NotImplementedError
    
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(directions=["minimize"] * evaluator.n_objectives,
                                    sampler=self._sampler(seed)
                                    )
        space = evaluator.space(seed)
        while evaluator.can_afford():
                    trial = study.ask()
                    config = sample_config(trial=trial, space=space)
                    values = evaluator.evaluate(config=config)
                    study.tell(trial, list(values))
                    

class OptunaNSGA2(_OptunaMultiObjective):
    """
    NSGA-II (Deb et al., 2002) via Optuna's ``NSGAIISampler``.

    Population 20 instead of Optuna's default 50: with 126 evaluations the
    default gives only ~2.5 generations. 20 is close to YAHPO's MIES
    (mu = floor(126 / 6) = 21) and gives ~6 generations. Crossover and
    mutation at Optuna's defaults.
    """
    population_size = 20
    crossover = "UniformCrossover"
    crossover_prob = 0.9
    swapping_prob = 0.5
    mutation_prob: float | None = None
    
    def _sampler(self, seed: int) -> BaseSampler:
        return NSGAIISampler(
            population_size=self.population_size,
            mutation_prob=self.mutation_prob,
            crossover_prob=self.crossover_prob,
            swapping_prob=self.swapping_prob,
            seed=seed,
        )
        
    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta.

        Returns
        -------
        dict
            JSON-serializable settings.
        """
        return {
            "sampler": "NSGAIISampler",
            "population_size": self.population_size,
            "crossover": self.crossover,
            "crossover_prob": self.crossover_prob,
            "swapping_prob": self.swapping_prob,
            "mutation_prob": self.mutation_prob,
            "mutation": "default",
            "crossover": "default"
        }
        

class OptunaMOTPE(_OptunaMultiObjective):
    """
    Multi-objective TPE (Ozaki et al., 2020) via Optuna's ``TPESampler``.

    With several directions, ``TPESampler`` splits trials into good and bad
    by non-dominated sorting (hypervolume contribution for ties) instead of
    a value quantile. Same settings as ``optuna-FF``, so single- and
    multi-objective TPE are comparable.
    """
    
    n_startup_trials = 5
    multivariate = False
    constant_liar = False
    
    def _sampler(self, seed: int) -> BaseSampler:
        return TPESampler(
            seed=seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=self.multivariate,
            constant_liar=self.constant_liar
        )
    
    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta.

        Returns
        -------
        dict
            JSON-serializable settings.
        """
        return {
            "sampler": "TPESampler",
            "n_startup_trials": self.n_startup_trials,
            "multivariate": self.multivariate,
            "constant_liar": self.constant_liar,
        }