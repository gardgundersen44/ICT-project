"""SMAC 2.1.0 multi-fidelity methods: Hyperband (random proposals) and SMAC-HB (random forest).

Both use SMAC's Hyperband intensifier with eta = 3 and differ only in how
new configurations are proposed:

- ``hyperband`` uses ``HyperbandFacade``: random proposals (Li et al., 2018).
  Its first configuration is the search space's default.
- ``smac-HB`` uses ``MultiFidelityFacade``: random-forest BO proposals with
  Hyperband scheduling (SMAC's multi-fidelity mode, as YAHPO's SMAC4MF).

SMAC's Hyperband reproduces Li et al.'s schedule exactly. On lcbench the
rungs are 2, 6, 17 and 52 epochs, the same as for BOHB. SMAC proposes the
unrounded rungs (e.g. 1.93), and the ``Evaluator`` rounds them.
"""

import math
import tempfile
from pathlib import Path
from typing import Any

from ConfigSpace import Configuration
from smac import HyperbandFacade, MultiFidelityFacade, Scenario
from smac.runhistory.dataclasses import TrialValue

from optimizers._fidelity import compute_rungs
from src.evaluator import BudgetExhausted, Evaluator


def _not_called(config: Configuration, seed: int = 0, budget: float | None = None) -> float:
    """Placeholder target function. Evaluations go through the ``Evaluator``."""
    raise RuntimeError("SMAC must be driven via ask/tell, not optimize().")


class _SMACMultiFidelity:
    """Ask/tell loop shared by the SMAC multi-fidelity methods.

    Subclasses choose the ``facade`` and may pass extra facade components
    through ``_facade_kwargs`` (template method).

    Attributes
    ----------
    facade : type
        SMAC facade class.
    eta : int
        Hyperband reduction factor (3, as yahpo_exps).
    n_init : int
        Initial configurations per hyperparameter (used by SMAC-HB only).
    retrain_after : int
        Evaluations between random-forest refits (used by SMAC-HB only).
    deterministic : bool
        True: no repeated evaluations of a configuration.
    """

    single_objective = True
    multi_objective = False
    multi_fidelity = True
    facade: type = HyperbandFacade
    eta = 3
    n_init = 10
    retrain_after = 1
    deterministic = True

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "facade": self.facade.__name__,
            "eta": self.eta,
            "deterministic": self.deterministic,
        }

    def _facade_kwargs(self, scenario: Scenario) -> dict[str, Any]:
        """Extra facade components. None by default."""
        return {}

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Run SMAC's Hyperband loop until the evaluator refuses a call.

        ``n_trials`` is an upper bound on the number of calls (the whole
        budget spent at the lowest rung), so it never stops the run. The
        evaluator's budget does. Results are told with the same ``info`` that
        was asked, so SMAC files them under its own (unrounded) budget value.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds SMAC and the search space.
        """
        space = evaluator.space(seed)
        rungs = compute_rungs(evaluator.z_min, evaluator.z_max, self.eta)
        z_low = rungs[0]
        n_trials = math.ceil(evaluator.budget * evaluator.z_max / z_low)

        # SMAC always writes run logs: one temporary directory per run, removed afterwards.
        with tempfile.TemporaryDirectory(prefix="smac_") as tmp:
            scenario = Scenario(
                configspace=space,
                deterministic=self.deterministic,
                n_trials=n_trials,
                min_budget=evaluator.z_min,
                max_budget=evaluator.z_max,
                seed=seed,
                output_directory=Path(tmp),
            )

            intensifier = self.facade.get_intensifier(scenario, eta=self.eta)
            smac = self.facade(
                scenario=scenario,
                target_function=_not_called,
                intensifier=intensifier,
                overwrite=True,
                logging_level=40,
                **self._facade_kwargs(scenario),
            )

            while True:
                info = smac.ask()
                try:
                    (loss,) = evaluator.evaluate(dict(info.config), fidelity=info.budget)
                except BudgetExhausted:
                    return
                smac.tell(info, TrialValue(cost=loss))


class SMACHyperband(_SMACMultiFidelity):
    """Hyperband with random proposals (``HyperbandFacade``)."""

    facade = HyperbandFacade


class SMACHB(_SMACMultiFidelity):
    """SMAC-HB: random-forest proposals with Hyperband scheduling (``MultiFidelityFacade``).

    The random forest is refit after every evaluation, as ``smac-FF``. The
    initial design has 10 random configurations per hyperparameter (70 for
    lcbench), as YAHPO's SMAC4MF 1.1.1. The 25 % cap applies to
    ``n_trials`` and does not bind. Initial configurations enter as
    Hyperband challengers, so most of them are evaluated at low rungs.
    """

    facade = MultiFidelityFacade

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            **super().settings,
            "retrain_after": self.retrain_after,
            "initial_design": "random",
            "n_init_per_hp": self.n_init,
        }

    def _facade_kwargs(self, scenario: Scenario) -> dict[str, Any]:
        """Random-forest refit after every evaluation and the per-HP initial design."""
        return {
            "config_selector": MultiFidelityFacade.get_config_selector(
                scenario, retrain_after=self.retrain_after
            ),
            # SMAC 2.1.0 spells this keyword "hyperparamter". n_configs would set the total instead.
            "initial_design": MultiFidelityFacade.get_initial_design(
                scenario, n_configs_per_hyperparamter=self.n_init
            ),
        }
