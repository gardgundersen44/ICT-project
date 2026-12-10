"""Multi-objective Optuna samplers at full fidelity: NSGA-II and MOTPE (Optuna 5.0).

Both share one ask/tell loop and differ only in the sampler. Every
objective is minimized, since the ``Evaluator`` returns maximized metrics
negated. One trial is one full-fidelity evaluation.

NSGA-II corresponds to YAHPO's evolutionary method MIES. MOTPE has no
counterpart in YAHPO's multi-objective study.
"""

from typing import Any

import optuna
from optuna.samplers import BaseSampler, NSGAIISampler, TPESampler

from optimizers.optuna_space import sample_config
from src.evaluator import Evaluator


class _OptunaMultiObjective:
    """Ask/tell loop shared by the Optuna multi-objective samplers.

    Subclasses set the sampler in ``_sampler`` and report it in ``settings``.
    """

    single_objective = False
    multi_objective = True
    multi_fidelity = False

    def _sampler(self, seed: int) -> BaseSampler:
        """The Optuna sampler for this run."""
        raise NotImplementedError

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        raise NotImplementedError

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Ask a trial, evaluate it, tell all objective values, ``while can_afford()``.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds the sampler and the search space.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            directions=["minimize"] * evaluator.n_objectives,
            sampler=self._sampler(seed),
        )
        space = evaluator.space(seed)
        while evaluator.can_afford():
            trial = study.ask()
            config = sample_config(trial=trial, space=space)
            values = evaluator.evaluate(config=config)
            study.tell(trial, list(values))


class OptunaNSGA2(_OptunaMultiObjective):
    """NSGA-II (Deb et al., 2002) via Optuna's ``NSGAIISampler``.

    The first generation is sampled at random. Each later trial is a child of
    two parents chosen by binary tournament: non-dominated rank first, then
    crowding distance. Uniform crossover swaps each parameter with
    probability ``swapping_prob``. Each parameter then mutates with
    probability 1 / (number of parameters).

    Population 20 instead of Optuna's default 50. With 126 evaluations the
    default gives only about 2.5 generations. 20 is close to YAHPO's MIES
    (mu = floor(126 / 6) = 21) and gives about 6 generations.

    Crossover only applies to hyperparameters present in every trial.
    Conditional hyperparameters are sampled at random (irrelevant for
    lcbench, whose space is flat).

    Attributes
    ----------
    population_size : int
        Trials per generation.
    crossover : str
        Name of the crossover operator (Optuna's default).
    crossover_prob : float
        Probability of crossover for a child (Optuna's default).
    swapping_prob : float
        Probability that a parameter comes from the second parent.
    mutation_prob : float or None
        None: Optuna's default of 1 / (number of parameters).
    """

    population_size = 20
    crossover = "UniformCrossover"  # Optuna's default when crossover=None
    crossover_prob = 0.9
    swapping_prob = 0.5
    mutation_prob: float | None = None

    def _sampler(self, seed: int) -> BaseSampler:
        """NSGA-II sampler with the class settings."""
        return NSGAIISampler(
            population_size=self.population_size,
            mutation_prob=self.mutation_prob,
            crossover_prob=self.crossover_prob,
            swapping_prob=self.swapping_prob,
            seed=seed,
        )

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "sampler": "NSGAIISampler",
            "population_size": self.population_size,
            "crossover": self.crossover,
            "crossover_prob": self.crossover_prob,
            "swapping_prob": self.swapping_prob,
            "mutation": "default",
            "mutation_prob": self.mutation_prob,
        }


class OptunaMOTPE(_OptunaMultiObjective):
    """Multi-objective TPE (Ozaki et al., 2020) via Optuna's ``TPESampler``.

    With several directions, ``TPESampler`` splits trials into good and bad
    by non-dominated sorting (hypervolume contribution for ties) instead of
    a loss quantile. Same settings as ``optuna-FF``, so single- and
    multi-objective TPE are comparable.

    Attributes
    ----------
    n_startup_trials : int
        Random trials before TPE starts.
    multivariate, constant_liar : bool
        As ``optuna-FF``.
    """

    n_startup_trials = 5
    multivariate = False
    constant_liar = False

    def _sampler(self, seed: int) -> BaseSampler:
        """TPE sampler with the class settings."""
        return TPESampler(
            seed=seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=self.multivariate,
            constant_liar=self.constant_liar,
        )

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "sampler": "TPESampler",
            "n_startup_trials": self.n_startup_trials,
            "multivariate": self.multivariate,
            "constant_liar": self.constant_liar,
        }
