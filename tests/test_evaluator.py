"""Tests for ``src.evaluator.Evaluator``: fidelity handling and budget accounting.

Sections
--------
1. A fake ``BenchmarkSet`` (no YAHPO data): records every call.
2. Construction: fidelity attributes derived from the fidelity space.
3. Fidelity resolution: default, rounding, continuous fidelities, rejection.
4. Cost and budget: full cost per call, exhaustion is final, float tolerance.
5. ``can_afford``: agrees with ``evaluate`` and has no side effects.
6. Return values and archive.
7. One lcbench test through the real surrogate (skipped without data).

The budget rule mirrors YAHPO Gym's experiment code (``yahpo_exps``): every
call costs ``cost_scale * z / z_max`` (``cost_scale = 1`` except for Random
x4) with no credit for earlier fidelities, and the run ends at the first call
that would overshoot the budget.
"""

import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import (
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from src.evaluator import BUDGET_TOL, BudgetExhausted, Evaluator
from src.objectives import Column

INSTANCE_PARAM = "OpenML_task_id"
INSTANCE = "3945"
Z_MAX = 52


# --------------------------------------------------------------------------
# 1. Fake BenchmarkSet
# --------------------------------------------------------------------------


class FakeBench:
    """Minimal stand-in for ``yahpo_gym.BenchmarkSet``.

    Provides exactly what ``Evaluator`` uses: ``config.instance_names``,
    ``set_instance``, ``get_fidelity_space`` and ``objective_function``.
    The objective depends only on ``x``, so tests can predict values.
    """

    def __init__(self, fidelity_hps: list[Any]) -> None:
        self.config = SimpleNamespace(instance_names=INSTANCE_PARAM)
        self._fidelity_space = ConfigurationSpace()
        self._fidelity_space.add_hyperparameters(fidelity_hps)
        self.instance: str | None = None
        self.calls: list[dict[str, Any]] = []

    def set_instance(self, value: str) -> None:
        self.instance = value

    def get_fidelity_space(self) -> ConfigurationSpace:
        return self._fidelity_space

    def objective_function(self, config: dict[str, Any]) -> list[dict[str, float]]:
        self.calls.append(dict(config))
        return [{"val_accuracy": 50.0 + 10.0 * config["x"], "time": 1.0}]


def lcbench_like() -> tuple[list[Any], str]:
    """One integer fidelity, like lcbench's ``epoch``."""
    return [UniformIntegerHyperparameter("epoch", 1, Z_MAX)], "epoch"


def rbv2_like() -> tuple[list[Any], str]:
    """A continuous chosen fidelity plus a fixed one, like rbv2."""
    return [
        UniformFloatHyperparameter("trainsize", 0.03, 1.0),
        UniformIntegerHyperparameter("repl", 1, 10),
    ], "trainsize"


def make_evaluator(
    budget: float = 126.0,
    kind: str = "lcbench",
    minimize: bool = False,
    cost_scale: float = 1.0,
) -> tuple[Evaluator, FakeBench]:
    """Build an ``Evaluator`` on a fake bench; return both."""
    hps, chosen = lcbench_like() if kind == "lcbench" else rbv2_like()
    bench = FakeBench(hps)
    task = SimpleNamespace(instance=INSTANCE)
    spec = SimpleNamespace(
        metrics=(Column("val_accuracy", minimize=minimize),),
        budget=budget,
        fidelity_param=chosen,
    )
    return Evaluator(bench, task, spec, cost_scale=cost_scale), bench


def cfg(x: float = 0.5) -> dict[str, Any]:
    """A valid config without fidelity parameters."""
    return {INSTANCE_PARAM: INSTANCE, "x": x}


def assert_untouched(ev: Evaluator, bench: FakeBench) -> None:
    """A rejected call charged nothing and never reached the surrogate."""
    assert ev.spent == 0.0
    assert ev.archive == []
    assert bench.calls == []
    assert not ev.exhausted


# --------------------------------------------------------------------------
# 2. Construction
# --------------------------------------------------------------------------


def test_init_integer_fidelity() -> None:
    ev, bench = make_evaluator()
    assert bench.instance == INSTANCE
    assert ev.fidelity_name == "epoch"
    assert (ev.z_min, ev.z_max) == (1, Z_MAX)
    assert ev.fidelity_is_int
    assert ev.full_fidelity == {"epoch": Z_MAX}
    assert ev.fixed_fidelity == {}


def test_init_continuous_fidelity_with_fixed_param() -> None:
    """The non-chosen fidelity parameter is fixed at its upper bound."""
    ev, _ = make_evaluator(kind="rbv2")
    assert ev.fidelity_name == "trainsize"
    assert (ev.z_min, ev.z_max) == (0.03, 1.0)
    assert not ev.fidelity_is_int
    assert ev.fixed_fidelity == {"repl": 10}


def test_init_state() -> None:
    ev, _ = make_evaluator()
    assert ev.spent == 0.0
    assert ev.remaining == 126.0
    assert not ev.exhausted
    assert ev.archive == []


# --------------------------------------------------------------------------
# 3. Fidelity resolution
# --------------------------------------------------------------------------


def test_default_is_full_fidelity() -> None:
    """Full-fidelity optimizers pass no fidelity: epoch = z_max, cost 1."""
    ev, bench = make_evaluator()
    ev.evaluate(cfg())
    assert bench.calls[0]["epoch"] == Z_MAX
    assert ev.archive[0]["fidelity"] == Z_MAX
    assert ev.archive[0]["cost"] == 1.0
    assert ev.spent == 1.0


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (1.93, 2),  # Hyperband rungs for z_max = 52, eta = 3
        (5.78, 6),
        (17.33, 17),
        (52.0000001, 52),  # float noise above z_max is rounded, not rejected
        (2.5, 2),  # round half to even, as in YAHPO's wrappers
        (3.5, 4),
        (1, 1),
        (np.float64(17.33), 17),  # numpy scalars from DEHB/SMAC
        (np.int64(6), 6),
    ],
)
def test_integer_fidelity_rounded(requested: Any, expected: int) -> None:
    ev, bench = make_evaluator()
    ev.evaluate(cfg(), fidelity=requested)
    sent = bench.calls[-1]["epoch"]
    assert sent == expected
    assert type(sent) is int
    assert type(ev.archive[-1]["fidelity"]) is int
    assert ev.archive[-1]["cost"] == pytest.approx(expected / Z_MAX)


def test_continuous_fidelity_not_rounded() -> None:
    """trainsize is passed through as a float; repl is merged at 10."""
    ev, bench = make_evaluator(kind="rbv2")
    ev.evaluate(cfg(), fidelity=np.float64(0.37))
    assert bench.calls[0]["trainsize"] == 0.37
    assert type(bench.calls[0]["trainsize"]) is float
    assert bench.calls[0]["repl"] == 10
    assert ev.archive[0]["cost"] == pytest.approx(0.37)


@pytest.mark.parametrize(
    "bad",
    [
        0,
        0.4,  # 0.4 rounds to 0, below z_min = 1
        53,
        52.6,  # 52.6 rounds to 53, above z_max
        -1,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_integer_fidelity_rejected(bad: float) -> None:
    ev, bench = make_evaluator()
    with pytest.raises(ValueError):
        ev.evaluate(cfg(), fidelity=bad)
    assert_untouched(ev, bench)


@pytest.mark.parametrize("bad", [0.01, 1.5, math.nan])
def test_invalid_continuous_fidelity_rejected(bad: float) -> None:
    ev, bench = make_evaluator(kind="rbv2")
    with pytest.raises(ValueError):
        ev.evaluate(cfg(), fidelity=bad)
    assert_untouched(ev, bench)


@pytest.mark.parametrize(
    ("kind", "key"),
    [
        ("lcbench", "epoch"),
        ("rbv2", "trainsize"),
        ("rbv2", "repl"),  # fixed fidelity parameters are rejected too
    ],
)
def test_config_with_fidelity_key_rejected(kind: str, key: str) -> None:
    ev, bench = make_evaluator(kind=kind)
    with pytest.raises(ValueError, match="fidelity parameter"):
        ev.evaluate({**cfg(), key: 1})
    assert_untouched(ev, bench)


def test_wrong_instance_rejected() -> None:
    ev, bench = make_evaluator()
    with pytest.raises(ValueError, match="instance"):
        ev.evaluate({INSTANCE_PARAM: "999", "x": 0.5})
    assert_untouched(ev, bench)


def test_config_not_modified() -> None:
    """The optimizer's dict is not mutated by the fidelity merge."""
    ev, _ = make_evaluator()
    config = cfg()
    before = dict(config)
    ev.evaluate(config, fidelity=6)
    assert config == before


# --------------------------------------------------------------------------
# 4. Cost and budget
# --------------------------------------------------------------------------


def test_promotion_charged_in_full() -> None:
    """Same config at 2 → 6 → 17 → 52 costs 77/52: no credit for earlier rungs."""
    ev, _ = make_evaluator()
    for z in (2, 6, 17, 52):
        ev.evaluate(cfg(), fidelity=z)
    assert [e["cost"] for e in ev.archive] == pytest.approx([2 / 52, 6 / 52, 17 / 52, 1.0])
    assert ev.spent == pytest.approx(77 / 52)


def test_archive_bookkeeping() -> None:
    """index counts up, spent is the running sum of cost."""
    ev, _ = make_evaluator()
    for z in (2, 17, None):
        ev.evaluate(cfg(), fidelity=z)
    assert [e["index"] for e in ev.archive] == [0, 1, 2]
    assert [e["spent"] for e in ev.archive] == pytest.approx(
        np.cumsum([e["cost"] for e in ev.archive]).tolist()
    )
    assert ev.remaining == pytest.approx(126.0 - ev.spent)


def test_full_fidelity_budget_unchanged() -> None:
    """Budget 3 at full fidelity: exactly 3 evaluations, as before."""
    ev, bench = make_evaluator(budget=3.0)
    for _ in range(3):
        ev.evaluate(cfg())
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg())
    assert len(ev.archive) == 3
    assert len(bench.calls) == 3


def test_exhaustion_at_first_overshoot() -> None:
    """3 × 17 = 51/52 fits; the next call at 2 (→ 53/52) is refused."""
    ev, bench = make_evaluator(budget=1.0)
    for _ in range(3):
        ev.evaluate(cfg(), fidelity=17)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(), fidelity=2)
    assert len(ev.archive) == 3
    assert len(bench.calls) == 3
    assert ev.spent == pytest.approx(51 / 52)
    assert ev.exhausted


def test_exhaustion_is_final() -> None:
    """After a refusal, even a call that would fit (1/52 → 52/52) is refused.

    Keeps the archive a prefix of the optimizer's proposals, like YAHPO's
    post-hoc truncation.
    """
    ev, bench = make_evaluator(budget=1.0)
    for _ in range(3):
        ev.evaluate(cfg(), fidelity=17)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(), fidelity=2)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(), fidelity=1)
    assert len(ev.archive) == 3
    assert len(bench.calls) == 3


def test_exact_budget_despite_float_error() -> None:
    """26 × 2/52 sums to 1.0 only up to float error; all 26 must succeed."""
    ev, _ = make_evaluator(budget=1.0)
    for _ in range(26):
        ev.evaluate(cfg(), fidelity=2)
    assert len(ev.archive) == 26
    assert ev.spent == pytest.approx(1.0, abs=BUDGET_TOL)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(), fidelity=1)


def test_invalid_call_does_not_exhaust() -> None:
    """A ValueError is a wrapper bug, not the end of the budget."""
    ev, _ = make_evaluator(budget=1.0)
    with pytest.raises(ValueError):
        ev.evaluate(cfg(), fidelity=99)
    assert not ev.exhausted
    ev.evaluate(cfg(), fidelity=2)
    assert len(ev.archive) == 1


# --------------------------------------------------------------------------
# 5. can_afford
# --------------------------------------------------------------------------


def test_can_afford_matches_evaluate() -> None:
    """After 51/52 spent: 1 epoch fits exactly, 2 epochs do not."""
    ev, _ = make_evaluator(budget=1.0)
    for _ in range(3):
        ev.evaluate(cfg(), fidelity=17)
    assert ev.can_afford(1)
    assert not ev.can_afford(2)
    assert not ev.can_afford()  # full fidelity


def test_can_afford_has_no_side_effects() -> None:
    ev, bench = make_evaluator(budget=1.0)
    ev.evaluate(cfg(), fidelity=17)
    spent = ev.spent
    assert not ev.can_afford(52)
    assert not ev.exhausted
    assert ev.spent == spent
    assert len(bench.calls) == 1


def test_can_afford_false_once_exhausted() -> None:
    ev, _ = make_evaluator(budget=1.0)
    ev.evaluate(cfg(), fidelity=52)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(), fidelity=2)
    assert not ev.can_afford(1)


def test_can_afford_rejects_invalid_fidelity() -> None:
    ev, _ = make_evaluator()
    with pytest.raises(ValueError):
        ev.can_afford(0)


def test_full_fidelity_loop_condition() -> None:
    """``while can_afford()`` gives exactly floor(budget) full evaluations."""
    ev, _ = make_evaluator(budget=5.0)
    while ev.can_afford():
        ev.evaluate(cfg())
    assert len(ev.archive) == 5
    assert ev.remaining == pytest.approx(0.0)


# --------------------------------------------------------------------------
# 6. Return values and archive
# --------------------------------------------------------------------------


def test_maximized_metric_returned_negated() -> None:
    """Optimizers always minimize; the archive keeps the raw value."""
    ev, _ = make_evaluator(minimize=False)
    assert ev.evaluate(cfg(x=0.5)) == (-55.0,)
    assert ev.archive[0]["values"] == (55.0,)


def test_minimized_metric_returned_unchanged() -> None:
    ev, _ = make_evaluator(minimize=True)
    assert ev.evaluate(cfg(x=0.5)) == (55.0,)


def test_archive_config_is_what_yahpo_received() -> None:
    ev, bench = make_evaluator(kind="rbv2")
    ev.evaluate(cfg(), fidelity=0.5)
    assert ev.archive[0]["config"] == bench.calls[0]
    assert ev.archive[0]["config"]["trainsize"] == 0.5
    assert ev.archive[0]["config"]["repl"] == 10


# --------------------------------------------------------------------------
# 7. Real surrogate (skipped without data)
# --------------------------------------------------------------------------

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", "../yahpo_data"))


@pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")
def test_lcbench_low_fidelity_reaches_surrogate(tmp_path: Path) -> None:
    """The fidelity really reaches YAHPO: epoch 2 and 52 give different values.

    Adapt the CLI arguments if your argument names or defaults differ.
    """
    from yahpo_gym import BenchmarkSet, local_config

    from src.setup_cli import parse_args
    from src.suite import resolve_suite

    local_config.init_config()
    local_config.set_data_path(str(DATA_PATH))
    args = parse_args(
        [
            "--scenario",
            "lcbench",
            "--instances",
            INSTANCE,
            "--objectives",
            "accuracy",
            "--optimizers",
            "rnd",
            "--budget-size",
            "3",
            "--out-path",
            str(tmp_path / "out"),
            "--data-path",
            str(DATA_PATH),
        ]
    )
    suite = resolve_suite(args)
    task = suite.tasks[0]
    spec = suite.scenarios[task.scenario]
    assert spec.fidelity_param == "epoch"

    ev = Evaluator(BenchmarkSet(task.scenario), task, spec)
    config = ev.space(0).sample_configuration().get_dictionary()
    low = ev.evaluate(config, fidelity=1.93)
    high = ev.evaluate(config)

    assert [e["config"]["epoch"] for e in ev.archive] == [2, 52]
    assert ev.spent == pytest.approx(54 / 52)
    assert low != high


# --- cost_scale (Random x4: 4x the evaluations at 1/4 cost each) ---


def test_cost_scale_default_is_one() -> None:
    ev, _ = make_evaluator()
    assert ev.cost_scale == 1.0
    assert type(ev.cost_scale) is float


def test_cost_scale_charges_fraction() -> None:
    """Scale 1/4: each full-fidelity call costs 0.25, archive records it."""
    ev, _ = make_evaluator(budget=2.0, cost_scale=0.25)
    ev.evaluate(cfg())
    assert ev.archive[0]["cost"] == 0.25
    assert ev.spent == 0.25


def test_cost_scale_quadruples_calls() -> None:
    """Budget 126 at scale 1/4 gives exactly 504 calls and spends exactly 126.

    0.25 = 2**-2 is exact in binary, so the sum has no rounding error.
    """
    ev, bench = make_evaluator(budget=126.0, cost_scale=0.25)
    while ev.can_afford():
        ev.evaluate(cfg())
    assert len(ev.archive) == 504
    assert len(bench.calls) == 504
    assert ev.spent == 126.0
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg())


def test_cost_scale_multiplies_fidelity_cost() -> None:
    """The scale applies on top of z / z_max (no current method uses both)."""
    ev, _ = make_evaluator(cost_scale=0.25)
    ev.evaluate(cfg(), fidelity=26)
    assert ev.archive[0]["cost"] == pytest.approx(0.25 * 26 / Z_MAX)


def test_cost_scale_can_afford_agrees() -> None:
    """After 3 quarter-calls of a budget of 1, one more fits, two do not."""
    ev, _ = make_evaluator(budget=1.0, cost_scale=0.25)
    for _ in range(3):
        ev.evaluate(cfg())
    assert ev.can_afford()
    ev.evaluate(cfg())
    assert not ev.can_afford()


@pytest.mark.parametrize("bad", [0.0, -0.25, 1.5, math.nan, math.inf])
def test_cost_scale_invalid_rejected_before_side_effects(bad: float) -> None:
    """An invalid scale raises before the bench is touched (no set_instance)."""
    hps, chosen = lcbench_like()
    bench = FakeBench(hps)
    spec = SimpleNamespace(
        metrics=(Column("val_accuracy", minimize=False),), budget=126.0, fidelity_param=chosen
    )
    with pytest.raises(ValueError, match="cost_scale"):
        Evaluator(bench, SimpleNamespace(instance=INSTANCE), spec, cost_scale=bad)
    assert bench.instance is None

    def test_n_objectives() -> None:
        ev, _ = make_evaluator()
        assert ev.n_objectives == 1
