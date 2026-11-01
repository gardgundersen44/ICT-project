from yahpo_gym import BenchmarkSet
import numpy as np
import random


class RandomSearch:
    multi_objective = True
    single_objective = True

    def optimize(self, scenario, seed, instances):
        random.seed(seed)
        np.random.seed(seed)
        
        bench = BenchmarkSet(scenario, active_session=True)
        for inst in instances:
            bench.set_instance(inst)
            # The bounded hyperparameter space (except fidelity).
            opt_space = bench.get_opt_space(seed=seed)
            # The bounded Fidelity space.
            # fidelity_space = bench.get_fidelity_space(seed=seed)
            # fidelity_param_id = fidelity_space.get_hyperparameter_names()[0]
            # The max budget for the first fidelity parameter.
            max_budget = fidelity_space.get_hyperparameter(fidelity_param_id).upper

        print(opt_space)
        print("\n\n\n")
        print(fidelity_space)