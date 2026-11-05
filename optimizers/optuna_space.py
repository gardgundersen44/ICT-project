from typing import Any

import optuna

from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import OrConjunction
import ConfigSpace.hyperparameters as chp

def suggest_value(trial: optuna.trial.Trial, hp: chp.Hyperparameter) -> Any: 
    if getattr(hp, "q", None) is not None:
        raise ValueError(f"Quantization of {hp.name} is not supported.")

    if isinstance(hp, chp.UniformIntegerHyperparameter):
        val = trial.suggest_int(name=hp.name, low=hp.lower, high=hp.upper, log=hp.log)
    elif isinstance(hp, chp.UniformFloatHyperparameter):
        val = trial.suggest_float(name=hp.name, low=hp.lower, high=hp.upper, log=hp.log)
    elif isinstance(hp, chp.CategoricalHyperparameter):
        val = trial.suggest_categorical(name=hp.name, choices=hp.choices)
    elif isinstance(hp, chp.Constant):
        val = hp.value
    else:
        raise TypeError(f"Unsupported hyperparameter type {type(hp).__name__} for {hp.name!r}.")
    return val

def sample_config(trial: optuna.trial.Trial, space: ConfigurationSpace) -> dict[str, Any]:
    if space.get_forbiddens():
        raise ValueError("Forbidden clauses are not supported by sample_config.")
    hps = space.get_hyperparameters()
    config = {}
    for hp in hps:
        parents = space.get_parents_of(hp.name)
        # Parents are evaluated before children (in a topological order). 
        # If a parent is missing from the config it means the parent is inactive,
        # hence the child should also be inactive (as the child's condition refers to the parent's value).
        if any(p.name not in config for p in parents):
            continue
        
        conditions = space.get_parent_conditions_of(hp.name)
        if any(isinstance(cond, OrConjunction) for cond in conditions):
            raise ValueError(f"Incompatible logical operator for the conditions of {hp.name}.")
        
        # Unconditional hyperparameters have no conditions, they are always active.
        active = all(c.evaluate(config) for c in conditions)
        if active:
            val = suggest_value(trial, hp)
            config[hp.name] = val
            
    return config

