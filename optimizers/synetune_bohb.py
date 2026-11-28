from datetime import datetime
import contextlib
import io
from typing import Any
import warnings

warnings.filterwarnings(
    "ignore",
    message="After 0.17 or January 2028",
    category=FutureWarning,
)

# Syne Tune prints notices about optional extras (AWS, GP searchers) on import;
# BOHB needs neither, so discard that output.
with contextlib.redirect_stdout(io.StringIO()):
    from syne_tune.backend.trial_status import Trial
    from syne_tune.optimizer.schedulers.synchronous.hyperband import SynchronousHyperbandScheduler

from syne_tune.optimizer.scheduler import SchedulerDecision

from optimizers._fidelity import compute_rungs, hyperband_brackets
from optimizers.synetune_space import to_synetune, from_synetune
from src.evaluator import Evaluator, BudgetExhausted


METRIC = "loss"
RESOURCE = "resource"
MAX_RESOURCE = "max_resource"

class SynetuneBOHB:
    """BOHB: KDE searcher + synchronous Hyperband (Falkner et al., 2018), via Syne Tune.

    Uses ``SynchronousHyperbandScheduler(searcher="kde")`` (what ``SyncBOHB``
    wraps) with explicit Li et al. brackets, so the rungs match the other methods.
    """
    single_objective = True
    multi_objective = False
    multi_fidelity = True
    supports_conditionals = False
    eta = 3
    min_bandwidth = 1e-3 # HpBandSter / Falkner et al.; Syne Tune's MF default is 0.1
    top_n_percent = 15
    num_candidates = 64
    random_fraction = 1 / 3      # HpBandSter's value (Syne Tune's default is 0.33)
    bandwidth_factor = 3
    scheduler = "SynchronousHyperbandScheduler"
    searcher = "kde"
    brackets = "Li et al. (explicit bracket_rungs)"
    points_to_evaluate = ()
    encoding = "unit cube (ConfigSpace vector)"
    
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
            "scheduler": self.scheduler,
            "searcher": self.searcher,
            "brackets": self.brackets,
            "points_to_evaluate": list(self.points_to_evaluate),
            "encoding": self.encoding,
            "eta": self.eta,
            **self._search_options(),
        }
        
    def _search_options(self) -> dict:
        return {
            "min_bandwidth": self.min_bandwidth, 
            "top_n_percent": self.top_n_percent,
            "num_candidates": self.num_candidates, 
            "random_fraction": self.random_fraction,
            "bandwidth_factor": self.bandwidth_factor
        }
        
    def optimize(self, evaluator: Evaluator, seed: int) -> None:
        rungs = [int(round(z)) for z in compute_rungs(z_min=evaluator.z_min, z_max=evaluator.z_max, eta=self.eta)]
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
            points_to_evaluate=self.points_to_evaluate,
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
                # A fresh trial.
                trial_id, next_id = next_id, next_id + 1
                config = suggestion.config
                trials[trial_id] = Trial(trial_id=trial_id, config=config, creation_time=datetime.now())
            else:
                # The trial is promoted to the next rung.
                trial_id = suggestion.checkpoint_trial_id
                config = suggestion.config
                assert config is not None, "Promotion without config: requested rung unknown."
            
            # Split the config up.
            level = config[MAX_RESOURCE]
            hp_config = from_synetune(space=space, config={k: v for k, v in config.items() if k != MAX_RESOURCE})
            try:
                (loss,) = evaluator.evaluate(config=hp_config, fidelity=level)
            except BudgetExhausted:
                return
            
            decision = scheduler.on_trial_result(trial=trials[trial_id], result={METRIC: loss, RESOURCE: level})
            assert decision == SchedulerDecision.PAUSE, f"Unexpected scheduler decision {decision!r}."