import numpy as np
import syne_tune.config_space as st
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter, Constant,
    UniformFloatHyperparameter, UniformIntegerHyperparameter,
)


def to_synetune(space: ConfigurationSpace) -> dict:
    """ConfigSpace → Syne Tune space in ConfigSpace's unit-cube coordinates.

    Numerical HPs become ``uniform(0, 1)`` (ConfigSpace's vector value: log
    scale and integer rounding are applied by ConfigSpace on decoding, as in
    HpBandSter's BOHB). Categorical → ``choice``; Constant → plain value.
    Works around Syne Tune 0.13.0's KDE integer encoding, which ignores the
    lower bound and can propose out-of-range integers.
    """
    if space.get_conditions():
        raise ValueError("Syne Tune search spaces cannot express conditional hyperparameters.")
    out: dict = {}
    for hp in space.get_hyperparameters():
        if isinstance(hp, Constant):
            out[hp.name] = hp.value
        elif isinstance(hp, CategoricalHyperparameter):
            out[hp.name] = st.choice(list(hp.choices)) if len(hp.choices) > 1 else hp.choices[0]
        elif isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
            out[hp.name] = st.uniform(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported hyperparameter: {hp.name!r} : {type(hp).__name__}.")
    return out


def from_synetune(space: ConfigurationSpace, config: dict) -> dict:
    """Decode a Syne Tune config (unit-cube coordinates) into a ConfigSpace dict."""
    vector = np.zeros(len(space.get_hyperparameters()))
    for hp in space.get_hyperparameters():
        idx = space.get_idx_by_hyperparameter_name(hp.name)
        if isinstance(hp, CategoricalHyperparameter):
            vector[idx] = hp.choices.index(config[hp.name])
        elif isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
            vector[idx] = config[hp.name]
        # Constant: vector value 0, ConfigSpace fills in the constant.
    return Configuration(space, vector=vector).get_dictionary()