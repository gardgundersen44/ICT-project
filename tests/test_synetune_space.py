"""Tests for ``optimizers.synetune_space``: ConfigSpace ↔ Syne Tune (unit cube).

Numerical hyperparameters are handed to Syne Tune as ``uniform(0, 1)``
(ConfigSpace's vector coordinate) and decoded by ConfigSpace, as in
HpBandSter's BOHB. This works around Syne Tune 0.13.0's KDE integer
encoding, which ignores the lower bound and can propose out-of-range values
(e.g. max_units = 34 for a [64, 1024] domain).
"""

import numpy as np
import pytest
import syne_tune.config_space as st
from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import EqualsCondition
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from optimizers.synetune_space import from_synetune, to_synetune

NUMERICAL = ["momentum", "lr", "layers", "units"]


def lcbench_like() -> ConfigurationSpace:
    """Flat space with every supported type, incl. a log-int far from 1."""
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        Constant("task_id", "126029"),
        CategoricalHyperparameter("kind", ["a", "b", "c"]),
        CategoricalHyperparameter("single", ["only"]),
        UniformFloatHyperparameter("momentum", 0.1, 0.99),
        UniformFloatHyperparameter("lr", 1e-4, 1e-1, log=True),
        UniformIntegerHyperparameter("layers", 1, 5),
        UniformIntegerHyperparameter("units", 64, 1024, log=True),
    ])
    return cs


def unit_config(cs: ConfigurationSpace, u: dict[str, float], kind: str = "a") -> dict:
    """A Syne Tune-side config: unit-cube values for numerical HPs."""
    return {"task_id": "126029", "kind": kind, "single": "only", **u}


def is_int(x: object) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


# --------------------------------------------------------------------------
# to_synetune
# --------------------------------------------------------------------------

def test_numerical_become_unit_interval() -> None:
    """Every numerical HP, log or not, int or float, is uniform(0, 1)."""
    out = to_synetune(lcbench_like())
    for name in NUMERICAL:
        assert isinstance(out[name], st.Float), name
        assert (out[name].lower, out[name].upper) == (0.0, 1.0), name


def test_constants_and_categoricals() -> None:
    out = to_synetune(lcbench_like())
    assert out["task_id"] == "126029"
    assert out["single"] == "only"                     # single choice → constant
    assert isinstance(out["kind"], st.Categorical)
    assert out["kind"].categories == ["a", "b", "c"]


def test_conditional_space_rejected() -> None:
    cs = ConfigurationSpace()
    a = CategoricalHyperparameter("a", ["x", "y"])
    b = UniformFloatHyperparameter("b", 0.0, 1.0)
    cs.add_hyperparameters([a, b])
    cs.add_condition(EqualsCondition(b, a, "x"))
    with pytest.raises(ValueError, match="conditional"):
        to_synetune(cs)


def test_unsupported_type_rejected() -> None:
    cs = ConfigurationSpace()
    cs.add_hyperparameter(OrdinalHyperparameter("o", [1, 2, 3]))
    with pytest.raises(ValueError, match="Unsupported"):
        to_synetune(cs)


# --------------------------------------------------------------------------
# from_synetune
# --------------------------------------------------------------------------

def test_decoded_values_in_bounds_and_typed() -> None:
    """Any unit-cube point decodes to a legal config with the right types."""
    cs = lcbench_like()
    rng = np.random.default_rng(0)
    for _ in range(500):
        u = {name: float(rng.uniform()) for name in NUMERICAL}
        config = from_synetune(cs, unit_config(cs, u, kind=str(rng.choice(["a", "b", "c"]))))
        cs.check_configuration(config_from_dict(cs, config))
        assert 0.1 <= config["momentum"] <= 0.99
        assert 1e-4 <= config["lr"] <= 1e-1
        assert is_int(config["layers"]) and 1 <= config["layers"] <= 5
        assert is_int(config["units"]) and 64 <= config["units"] <= 1024
        assert config["task_id"] == "126029"
        assert config["single"] == "only"


def test_endpoints_map_to_bounds() -> None:
    cs = lcbench_like()
    low = from_synetune(cs, unit_config(cs, {n: 0.0 for n in NUMERICAL}))
    high = from_synetune(cs, unit_config(cs, {n: 1.0 for n in NUMERICAL}))
    assert low["layers"] == 1 and high["layers"] == 5
    assert low["units"] == 64 and high["units"] == 1024
    assert low["momentum"] == pytest.approx(0.1) and high["momentum"] == pytest.approx(0.99)
    assert low["lr"] == pytest.approx(1e-4) and high["lr"] == pytest.approx(1e-1)


def test_regression_low_unit_value_stays_in_range() -> None:
    """The Syne Tune bug: small encoded values decoded below the lower bound."""
    cs = lcbench_like()
    config = from_synetune(cs, unit_config(cs, {"momentum": 0.5, "lr": 0.5,
                                                "layers": 0.5, "units": 0.01}))
    assert config["units"] >= 64


def test_log_scale_respected() -> None:
    """u = 0.5 on a log-float is the geometric mean, not the arithmetic one."""
    cs = lcbench_like()
    config = from_synetune(cs, unit_config(cs, {"momentum": 0.5, "lr": 0.5,
                                                "layers": 0.5, "units": 0.5}))
    assert config["lr"] == pytest.approx(np.sqrt(1e-4 * 1e-1), rel=1e-6)
    assert config["momentum"] == pytest.approx((0.1 + 0.99) / 2)


def test_round_trip_from_configspace_sample() -> None:
    """ConfigSpace sample → vector → Syne Tune dict → decode gives it back."""
    cs = lcbench_like()
    cs.seed(1)
    for sample in cs.sample_configuration(50):
        vector = sample.get_array()
        st_config = {}
        for hp in cs.get_hyperparameters():
            idx = cs.get_idx_by_hyperparameter_name(hp.name)
            if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                st_config[hp.name] = float(vector[idx])
            else:
                st_config[hp.name] = sample[hp.name]
        decoded = from_synetune(cs, st_config)
        original = sample.get_dictionary()
        assert decoded.keys() == original.keys()
        for name, value in original.items():
            if isinstance(value, float):
                assert decoded[name] == pytest.approx(value)
            else:
                assert decoded[name] == value


def config_from_dict(cs: ConfigurationSpace, values: dict):
    from ConfigSpace import Configuration
    return Configuration(cs, values=values)