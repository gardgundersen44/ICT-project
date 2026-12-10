"""Translate a ConfigSpace search space into Optuna's define-by-run sampling.

Optuna has no conditional search spaces. Instead each trial suggests only the
hyperparameters that are active given the values suggested so far. Shared by
every Optuna wrapper (TPE, TPE with pruning, NSGA-II and MOTPE).

Supported: uniform integers and floats (with log scale), categoricals,
constants, and conditions joined by AND. Not supported: quantization (``q``),
forbidden clauses and OR conditions. None of these occur in YAHPO's spaces
(checked for all 14 scenarios), and each raises instead of being ignored.

Note for conditional spaces: Optuna's relative samplers (multivariate TPE,
NSGA-II's crossover) only model hyperparameters present in every trial.
Conditional hyperparameters are sampled independently. This does not affect
lcbench, whose space is flat.
"""

from typing import Any

import ConfigSpace.hyperparameters as chp
import optuna
from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import OrConjunction


def suggest_value(trial: optuna.trial.Trial, hp: chp.Hyperparameter) -> Any:
    """Suggest a value for one hyperparameter through ``trial``.

    Constants are returned directly without a suggestion, so they never
    appear among the trial's parameters.

    Parameters
    ----------
    trial : optuna.trial.Trial
        The trial to suggest through.
    hp : ConfigSpace Hyperparameter
        The hyperparameter to sample.

    Returns
    -------
    Any
        The suggested (or constant) value.

    Raises
    ------
    ValueError
        If the hyperparameter is quantized.
    TypeError
        If the hyperparameter type is not supported.
    """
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
    """Sample one configuration from ``space`` through ``trial``, define-by-run.

    Hyperparameters are visited in ConfigSpace's topological order, so every
    parent comes before its children. A hyperparameter is suggested only if
    all its parents are in the configuration and all its conditions hold.
    Inactive hyperparameters are left out of the configuration, as YAHPO
    expects.

    Parameters
    ----------
    trial : optuna.trial.Trial
        The trial to suggest through.
    space : ConfigurationSpace
        The search space (e.g. ``Evaluator.space(seed)``).

    Returns
    -------
    dict
        Active hyperparameters and their values.

    Raises
    ------
    ValueError
        If the space has forbidden clauses, a condition uses OR, or a
        hyperparameter is quantized.
    TypeError
        If a hyperparameter type is not supported.
    """
    if space.get_forbiddens():
        raise ValueError("Forbidden clauses are not supported by sample_config.")
    hps = space.get_hyperparameters()
    config = {}
    for hp in hps:
        # A parent missing from the config is inactive, so its children are inactive too.
        parents = space.get_parents_of(hp.name)
        if any(p.name not in config for p in parents):
            continue

        conditions = space.get_parent_conditions_of(hp.name)
        if any(isinstance(cond, OrConjunction) for cond in conditions):
            raise ValueError(f"Incompatible logical operator for the conditions of {hp.name}.")

        # Unconditional hyperparameters have no conditions and are always active.
        active = all(c.evaluate(config) for c in conditions)
        if active:
            config[hp.name] = suggest_value(trial, hp)

    return config
