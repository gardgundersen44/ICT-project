"""Convert ConfigSpace spaces to Syne Tune and back, in ConfigSpace's unit-cube coordinates.

Syne Tune 0.13.0's KDE searcher (used by BOHB) mishandles integers and log
scales:

- Integer domains are encoded as (x - a) / (b - a) with a = 1 / (2 (upper -
  lower + 1)) and b = upper, ignoring the lower bound, and decoded with a
  different formula. On lcbench this proposed max_units = 34, below the
  lower bound 64, and YAHPO raised an error.
- Floats are encoded linearly even for log-uniform domains, so the KDE
  ignores log scales.

The workaround gives every numerical hyperparameter to Syne Tune as
``uniform(0, 1)``: its coordinate in ConfigSpace's internal vector. Syne
Tune's float encoding is then the identity. ``from_synetune`` decodes the
vector with ConfigSpace, which applies log scales and integer rounding
exactly as for every other method. This is also how HpBandSter's original
BOHB fits its KDE (on ConfigSpace vectors). Random sampling is uniform on
the vector, as for the other methods.

Adapted in structure from Syne Tune's ``cs_to_synetune`` (v0.13.0,
``blackbox_repository/conversion_scripts/scripts/yahpo_import.py``), with
this encoding instead of Syne Tune's own.
"""

import numpy as np
import syne_tune.config_space as st
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)


def to_synetune(space: ConfigurationSpace) -> dict:
    """Convert a ConfigSpace space to a Syne Tune config space in unit-cube coordinates.

    Numerical hyperparameters become ``uniform(0, 1)``. Categoricals become
    ``choice`` (a plain value if there is only one choice). Constants become
    plain values.

    Parameters
    ----------
    space : ConfigurationSpace
        A space without conditions.

    Returns
    -------
    dict
        Syne Tune config space.

    Raises
    ------
    ValueError
        If the space has conditions (Syne Tune cannot express them) or an
        unsupported hyperparameter type.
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
    """Decode a Syne Tune config (unit-cube coordinates) into a ConfigSpace dict.

    Builds ConfigSpace's vector (categoricals by index, constants as 0) and
    decodes it with ``Configuration(space, vector=...)``. Values are therefore
    always in range, with log scales and integer rounding applied by
    ConfigSpace.

    Parameters
    ----------
    space : ConfigurationSpace
        The space passed to ``to_synetune``.
    config : dict
        A Syne Tune config for that space (without the resource key).

    Returns
    -------
    dict
        Hyperparameter values ready for the ``Evaluator``.
    """
    vector = np.zeros(len(space.get_hyperparameters()))
    for hp in space.get_hyperparameters():
        idx = space.get_idx_by_hyperparameter_name(hp.name)
        if isinstance(hp, CategoricalHyperparameter):
            vector[idx] = hp.choices.index(config[hp.name])
        elif isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
            vector[idx] = config[hp.name]
        # Constant: vector value 0, ConfigSpace fills in the constant.
    return Configuration(space, vector=vector).get_dictionary()
