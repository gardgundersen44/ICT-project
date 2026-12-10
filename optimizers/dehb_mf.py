"""DEHB (Awad et al., 2021) via dehb 0.1.2: differential evolution inside Hyperband brackets.

DEHB keeps one population per rung. New configurations are created by
differential evolution (mutation and binomial crossover), with parents drawn
from the population of the rung below. Hyperband brackets decide how many
configurations start at each rung and how many are promoted.

The rungs are the shared ones (2, 6, 17 and 52 epochs on lcbench). DEHB's
own bracket sizes differ slightly from Li et al.: bracket s starts
floor((s_max + 1) / (s + 1)) * eta^s configurations, so the s = 2 bracket
starts 9 instead of 12. One cycle costs 782 epochs instead of 817. This is
the reference implementation's choice and is kept.

Settings are DEHB's defaults, as in YAHPO's DEHB wrapper.
"""

import tempfile
from typing import Any

from dehb import DEHB

from src.evaluator import BudgetExhausted, Evaluator


class DEHBOptimizer:
    """DEHB through its ask/tell interface.

    Attributes
    ----------
    eta : int
        Hyperband reduction factor (3, DEHB's default and as yahpo_exps).
    mutation_factor : float
        Differential-evolution scale factor F (DEHB's default).
    crossover_prob : float
        Binomial crossover probability (DEHB's default).
    strategy : str
        Mutation and crossover strategy: random base vector, one difference
        vector, binomial crossover (DEHB's default).
    n_workers : int
        1: sequential evaluation.
    """

    single_objective = True
    multi_objective = False
    multi_fidelity = True
    eta = 3
    mutation_factor = 0.5
    crossover_prob = 0.5
    strategy = "rand1_bin"
    n_workers = 1

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "eta": self.eta,
            "mutation_factor": self.mutation_factor,
            "crossover_prob": self.crossover_prob,
            "strategy": self.strategy,
            "n_workers": self.n_workers,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Ask DEHB for a (configuration, fidelity), evaluate it, tell the loss.

        Runs until the evaluator refuses a call. DEHB returns a ConfigSpace
        ``Configuration`` with inactive hyperparameters already removed.

        DEHB writes logs and checkpoints by default. Its output goes to a
        temporary directory removed afterwards. ``save_freq="end"`` is never
        reached in ask/tell mode, so no checkpoints are written at all.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds DEHB and the search space.
        """
        space = evaluator.space(seed=seed)

        with tempfile.TemporaryDirectory(prefix="dehb_") as tmp:
            dehb = DEHB(
                cs=space,
                min_fidelity=evaluator.z_min,
                max_fidelity=evaluator.z_max,
                eta=self.eta,
                mutation_factor=self.mutation_factor,
                crossover_prob=self.crossover_prob,
                strategy=self.strategy,
                seed=seed,
                n_workers=self.n_workers,
                output_path=tmp,
                save_freq="end",
                log_level="WARNING",
            )

            while True:
                job_info = dehb.ask()
                try:
                    (loss,) = evaluator.evaluate(
                        config=dict(job_info["config"]), fidelity=job_info["fidelity"]
                    )
                except BudgetExhausted:
                    return
                # DEHB requires a cost but only logs it. YAHPO also passed 0.
                dehb.tell(job_info=job_info, result={"fitness": loss, "cost": 0.0})
