"""BOHB (Falkner et al., 2018) via Syne Tune 0.13.0: KDE proposals with synchronous Hyperband.

BOHB replaces Hyperband's random proposals with a TPE-like model: kernel
density estimates of good and bad configurations at the highest rung with
enough data. Syne Tune's ``SyncBOHB`` counts rungs up from the minimum
fidelity (1, 3, 9, 27 and 52 on lcbench), so it cannot reproduce the shared
rungs 2, 6, 17 and 52. This wrapper uses its parent scheduler
``SynchronousHyperbandScheduler(searcher="kde")`` with Li et al.'s brackets
passed explicitly. The schedule is then identical to Hyperband and SMAC-HB.

The KDE settings are those of HpBandSter 0.7.4, the original BOHB used by
YAHPO. One difference remains: HpBandSter needs #HPs + 1 points before
fitting the model, Syne Tune needs #HPs.

Search spaces are passed in ConfigSpace's unit-cube coordinates
(``synetune_space``) to avoid a Syne Tune bug with integer domains.
Conditional spaces are not supported.
"""

import contextlib
import io
import warnings
from datetime import datetime
from typing import Any

# pandas, called inside Syne Tune, announces a future change of its default
# random state. No effect with the pinned versions, and runs are verified
# reproducible.
warnings.filterwarnings(
    "ignore",
    message="After 0.17 or January 2028",
    category=FutureWarning,
)

# Syne Tune prints notices about optional extras (AWS, GP searchers) on import.
# BOHB needs neither, so that output is discarded.
with contextlib.redirect_stdout(io.StringIO()):
    from syne_tune.backend.trial_status import Trial
    from syne_tune.optimizer.schedulers.synchronous.hyperband import SynchronousHyperbandScheduler

from syne_tune.optimizer.scheduler import SchedulerDecision

from optimizers._fidelity import compute_rungs, hyperband_brackets
from optimizers.synetune_space import from_synetune, to_synetune
from src.evaluator import BudgetExhausted, Evaluator

METRIC = "loss"
"""Name of the reported loss in Syne Tune results."""

RESOURCE = "resource"
"""Name of the fidelity in Syne Tune results."""

MAX_RESOURCE = "max_resource"
"""Config key in which the scheduler requests a rung. Must be a constant in the config space."""


class SynetuneBOHB:
    """BOHB: KDE searcher + synchronous Hyperband, via Syne Tune.

    Attributes
    ----------
    supports_conditionals : bool
        False: Syne Tune spaces have no conditions.
    eta : int
        Hyperband reduction factor (3).
    min_bandwidth : float
        Smallest KDE bandwidth (HpBandSter's 1e-3; Syne Tune's multi-fidelity
        default is 0.1).
    top_n_percent : int
        Share of observations counted as good, in percent.
    num_candidates : int
        Candidates sampled from the good density per proposal.
    random_fraction : float
        Share of proposals drawn at random (HpBandSter's 1/3).
    bandwidth_factor : float
        Widening of the good density when sampling candidates.
    scheduler, searcher, brackets, encoding : str
        Labels for the settings record.
    points_to_evaluate : tuple
        Empty: no fixed initial configurations (Syne Tune would otherwise
        start with the space's default).
    """

    single_objective = True
    multi_objective = False
    multi_fidelity = True
    supports_conditionals = False
    eta = 3
    min_bandwidth = 1e-3
    top_n_percent = 15
    num_candidates = 64
    random_fraction = 1 / 3
    bandwidth_factor = 3
    scheduler = "SynchronousHyperbandScheduler"
    searcher = "kde"
    brackets = "Li et al. (explicit bracket_rungs)"
    points_to_evaluate = ()
    encoding = "unit cube (ConfigSpace vector)"

    @property
    def settings(self) -> dict[str, Any]:
        """Settings used by ``optimize``, recorded in the result meta."""
        return {
            "scheduler": self.scheduler,
            "searcher": self.searcher,
            "brackets": self.brackets,
            "points_to_evaluate": list(self.points_to_evaluate),
            "encoding": self.encoding,
            "eta": self.eta,
            **self._search_options(),
        }

    def _search_options(self) -> dict[str, Any]:
        """KDE settings passed to Syne Tune (HpBandSter 0.7.4's values)."""
        return {
            "min_bandwidth": self.min_bandwidth,
            "top_n_percent": self.top_n_percent,
            "num_candidates": self.num_candidates,
            "random_fraction": self.random_fraction,
            "bandwidth_factor": self.bandwidth_factor,
        }

    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        """Drive Syne Tune's scheduler by hand until the evaluator refuses a call.

        Each step asks the scheduler for a suggestion. That is either a new
        trial or the promotion of a paused trial to the next rung. The
        requested rung is read from ``config[MAX_RESOURCE]`` and removed. The
        rest is decoded with ``from_synetune`` and evaluated at that rung.
        The result is reported back, and the scheduler pauses the trial until
        it is promoted.

        Parameters
        ----------
        evaluator : Evaluator
            Charges each call and records the archive.
        seed : int
            Seeds the scheduler and the search space.

        Raises
        ------
        RuntimeError
            If Syne Tune returns no suggestion.
        """
        rungs = [
            int(round(z))
            for z in compute_rungs(z_min=evaluator.z_min, z_max=evaluator.z_max, eta=self.eta)
        ]
        space = evaluator.space(seed=seed)
        config_space = to_synetune(space=space)
        config_space[MAX_RESOURCE] = rungs[-1]

        scheduler = SynchronousHyperbandScheduler(
            config_space=config_space,
            bracket_rungs=hyperband_brackets(rungs=rungs, eta=self.eta),
            metric=METRIC,
            mode="min",
            searcher=self.searcher,
            search_options={**self._search_options(), "debug_log": False},
            points_to_evaluate=list(self.points_to_evaluate),
            random_seed=seed,
            resource_attr=RESOURCE,
            max_resource_attr=MAX_RESOURCE,
        )

        trials: dict[int, Trial] = {}
        next_id = 0
        while True:
            suggestion = scheduler.suggest(next_id)
            if suggestion is None:
                raise RuntimeError("Syne Tune's searcher returned no configuration.")

            if suggestion.spawn_new_trial_id:
                # A new trial.
                trial_id, next_id = next_id, next_id + 1
                config = suggestion.config
                trials[trial_id] = Trial(
                    trial_id=trial_id, config=config, creation_time=datetime.now()
                )
            else:
                # A paused trial promoted to the next rung.
                trial_id = suggestion.checkpoint_trial_id
                config = suggestion.config
                assert config is not None, "Promotion without config: requested rung unknown."

            # Split off the requested rung and decode the hyperparameters.
            level = config[MAX_RESOURCE]
            hp_config = from_synetune(
                space=space, config={k: v for k, v in config.items() if k != MAX_RESOURCE}
            )
            try:
                (loss,) = evaluator.evaluate(config=hp_config, fidelity=level)
            except BudgetExhausted:
                return

            decision = scheduler.on_trial_result(
                trial=trials[trial_id], result={METRIC: loss, RESOURCE: level}
            )
            assert decision == SchedulerDecision.PAUSE, (
                f"Unexpected scheduler decision {decision!r}."
            )
