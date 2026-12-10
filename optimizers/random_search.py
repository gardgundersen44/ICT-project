"""Random search baselines: plain random search and Random x4.

Configurations are drawn with ConfigSpace's ``sample_configuration``, which
samples uniformly on ConfigSpace's internal unit-cube representation. Log
scales and integer rounding follow the space's own definitions. Every call
is at full fidelity.

Both classes support any number of objectives, since random search ignores
the values it receives.

Random search samples from ``numpy.random.RandomState(seed)``, like Optuna's
random sampler. For the same seed, its first draws therefore coincide with
the random phases of the Optuna methods (common random numbers).
"""

from typing import Any

from src.evaluator import Evaluator


class RandomSearch:
    """Random search at full fidelity until the budget is spent.

    Attributes
    ----------
    single_objective, multi_objective : bool
        Both True: the sampler does not use the objective values.
    multi_fidelity : bool
        False: every call is at full fidelity.
    cost_scale : float
        1.0, every call costs one full evaluation.
    """

    single_objective = True
    multi_objective = True
    multi_fidelity = False
    cost_scale = 1.0

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {"sampler": "ConfigSpace sample_configuration"}

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Sample and evaluate configurations ``while evaluator.can_afford()``.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds the search space's sampler.
        """
        space = evaluator.space(seed)
        while evaluator.can_afford():
            sample = space.sample_configuration().get_dictionary()
            evaluator.evaluate(sample)


class RandomSearchX4(RandomSearch):
    """Random search with 4x the evaluations at 1/4 cost each (YAHPO's ``randomx4``).

    A reference rather than a competitor. A model-based method that does not
    beat it gains less from its model than four times as many random
    evaluations would. For the same seed, its first B samples are exactly
    those of ``RandomSearch``.

    Attributes
    ----------
    cost_scale : float
        0.25, passed to the ``Evaluator`` by ``run_job``. A budget of 126
        allows exactly 504 calls.
    """

    cost_scale = 0.25

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {**super().settings, "cost_scale": self.cost_scale}
