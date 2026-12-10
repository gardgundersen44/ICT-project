"""Tests for ``src.analysis`` on small hand-built result files.

No YAHPO and no real results needed: each test writes fake result files
with the same layout as ``run_suite`` produces
(``<run_dir>/<scenario>/<instance>/<optimizer>/seed_<s>.json``).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    aggregate,
    at_budget,
    cd_groups,
    check_complete,
    check_unique_runs,
    friedman_test,
    holm,
    incumbent_traces,
    instance_ranks,
    load_runs,
    nemenyi_cd,
    normalized_regret,
    rank_matrix,
    to_grid,
    wilcoxon_holm,
)

COLUMNS = [
    "scenario",
    "instance",
    "optimizer",
    "seed",
    "budget",
    "z_max",
    "t",
    "fidelity",
    "cost",
    "spent",
    "value",
    "metric",
    "minimize",
]

Z_MAX = 52


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def write_run(
    run_dir: Path,
    values: list[float],
    *,
    scenario: str = "lcbench",
    instance: Any = "3945",
    optimizer: str = "rnd",
    seed: int = 0,
    metrics: list[dict[str, Any]] | None = None,
    budget: int | None = None,
    indices: list[int] | None = None,
    fidelities: list[int] | None = None,
    legacy: bool = False,
) -> Path:
    """Write one fake result file and return its path.

    By default every evaluation is at full fidelity (epoch 52, cost 1).
    ``fidelities`` gives a multi-fidelity archive: cost = z / 52, spent =
    running sum. ``legacy=True`` writes the pre-multi-fidelity format
    (no ``fidelity`` per entry, no ``z_max`` in meta), like ``results/lcbench_ff``.
    """
    metrics = metrics or [{"name": "val_accuracy", "minimize": False}]
    indices = list(range(len(values))) if indices is None else indices
    fidelities = [Z_MAX] * len(values) if fidelities is None else fidelities
    costs = [z / Z_MAX for z in fidelities]
    spent = np.cumsum(costs).tolist()
    if budget is None:
        budget = round(spent[-1]) if spent else 0
    archive = []
    for i, v, z, c, s in zip(indices, values, fidelities, costs, spent):
        entry = {"index": i, "cost": c, "spent": s, "config": {"x": 0.5}, "values": [v]}
        if not legacy:
            entry["fidelity"] = z
        archive.append(entry)
    meta = {
        "scenario": scenario,
        "instance": instance,
        "optimizer": optimizer,
        "seed": seed,
        "budget": budget,
        "dim": 7,
        "metrics": metrics,
        "fidelity_params": ["epoch"],
        "versions": {"python": "3.11.9"},
    }
    if not legacy:
        meta.update({"fidelity_param": "epoch", "z_min": 1, "z_max": Z_MAX})
    path = run_dir / scenario / str(instance) / optimizer / f"seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "archive": archive}))
    return path


# --------------------------------------------------------------------------
# load_runs: happy path
# --------------------------------------------------------------------------


def test_one_row_per_evaluation(tmp_path: Path) -> None:
    """Rows = runs × evaluations, with exactly the expected columns."""
    for opt in ("rnd", "smac-FF"):
        for seed in (0, 1):
            write_run(tmp_path, [80.0, 85.0, 83.0], optimizer=opt, seed=seed)
    df = load_runs(tmp_path)
    assert df.shape == (4 * 3, len(COLUMNS))
    assert list(df.columns) == COLUMNS


def test_values_are_raw_and_t_starts_at_one(tmp_path: Path) -> None:
    """Values are stored unchanged (no sign flip); t = index + 1."""
    write_run(tmp_path, [80.0, 85.0, 83.0])
    df = load_runs(tmp_path)
    assert df["value"].tolist() == [80.0, 85.0, 83.0]
    assert df["t"].tolist() == [1, 2, 3]
    assert df["spent"].tolist() == [1.0, 2.0, 3.0]


def test_metric_and_direction_from_meta(tmp_path: Path) -> None:
    """Metric name and minimize flag come from meta, per run."""
    write_run(
        tmp_path,
        [0.2, 0.1],
        scenario="iaml_rpart",
        instance="40981",
        metrics=[{"name": "mmce", "minimize": True}],
    )
    write_run(tmp_path, [80.0, 85.0])
    df = load_runs(tmp_path)
    by_scenario = df.groupby("scenario")[["metric", "minimize"]].first()
    assert by_scenario.loc["iaml_rpart"].tolist() == ["mmce", True]
    assert by_scenario.loc["lcbench"].tolist() == ["val_accuracy", False]


def test_types(tmp_path: Path) -> None:
    """Instance is a string even if stored as an int; seed and t are ints."""
    write_run(tmp_path, [80.0, 85.0], instance=3945)
    df = load_runs(tmp_path)
    assert df["instance"].map(type).eq(str).all()
    assert df.loc[0, "instance"] == "3945"
    assert pd.api.types.is_integer_dtype(df["seed"])
    assert pd.api.types.is_integer_dtype(df["t"])
    assert pd.api.types.is_bool_dtype(df["minimize"])


def test_seed_from_meta_not_filename(tmp_path: Path) -> None:
    """The seed column uses meta['seed'], even if the file name disagrees."""
    path = write_run(tmp_path, [80.0, 85.0], seed=7)
    path.rename(path.with_name("seed_99.json"))
    assert load_runs(tmp_path)["seed"].unique().tolist() == [7]


def test_sorted(tmp_path: Path) -> None:
    """Output is sorted by run keys and t, independent of file order."""
    for seed in (2, 0, 1):
        write_run(tmp_path, [80.0, 85.0], seed=seed)
    df = load_runs(tmp_path)
    assert df[["seed", "t"]].values.tolist() == [
        [0, 1],
        [0, 2],
        [1, 1],
        [1, 2],
        [2, 1],
        [2, 2],
    ]


def test_ignores_other_files(tmp_path: Path) -> None:
    """Only seed_*.json is read; figures and summaries are ignored."""
    write_run(tmp_path, [80.0, 85.0])
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "regret.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "summary.json").write_text("{}")
    assert len(load_runs(tmp_path)) == 2


def test_finds_nested_files(tmp_path: Path) -> None:
    """Result files are found at any depth below run_dir (rglob)."""
    nested = tmp_path / "results" / "lcbench_ff"
    write_run(nested, [80.0, 85.0])
    assert len(load_runs(tmp_path / "results")) == 2


# --------------------------------------------------------------------------
# load_runs: rejected input
# --------------------------------------------------------------------------


def test_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_runs(tmp_path)


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_runs(tmp_path / "does_not_exist")


def test_multi_objective_raises(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        [80.0],
        metrics=[
            {"name": "val_accuracy", "minimize": False},
            {"name": "time", "minimize": True},
        ],
    )
    with pytest.raises(ValueError, match="single objective"):
        load_runs(tmp_path)


def test_unused_budget_raises(tmp_path: Path) -> None:
    """2 full evaluations on budget 3 leave 1 unused: the run stopped early."""
    write_run(tmp_path, [80.0, 85.0], budget=3)
    with pytest.raises(ValueError, match="left unused"):
        load_runs(tmp_path)


def test_overspent_raises(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0, 83.0], budget=2)
    with pytest.raises(ValueError, match="exceeds budget"):
        load_runs(tmp_path)


def test_empty_archive_raises(tmp_path: Path) -> None:
    write_run(tmp_path, [], budget=3)
    with pytest.raises(ValueError, match="empty archive"):
        load_runs(tmp_path)


# --------------------------------------------------------------------------
# load_runs: multi-fidelity and legacy files
# --------------------------------------------------------------------------

# One s = 3 Hyperband bracket: 27×2, 9×6, 3×17, 1×52 = 211 epochs ≈ 4.06.
BRACKET = [2] * 27 + [6] * 9 + [17] * 3 + [52]


def test_multi_fidelity_archive_loads(tmp_path: Path) -> None:
    """More evaluations than budget is fine if < 1 full evaluation is left."""
    values = [50.0 + i * 0.1 for i in range(len(BRACKET))]
    write_run(tmp_path, values, fidelities=BRACKET, budget=5, optimizer="hyperband")  # left ≈ 0.94
    df = load_runs(tmp_path)
    assert len(df) == 40
    assert df["fidelity"].tolist() == BRACKET
    assert df["cost"].tolist() == pytest.approx([z / 52 for z in BRACKET])
    assert df["spent"].iloc[-1] == pytest.approx(211 / 52)
    assert (df["z_max"] == 52).all()


def test_multi_fidelity_leftover_below_one_allowed(tmp_path: Path) -> None:
    """optuna-TPE-like leftover of 0.96 is allowed; 1.0 would not be."""
    write_run(tmp_path, [80.0, 81.0], fidelities=[2, 52], budget=2)  # left 50/52
    assert len(load_runs(tmp_path)) == 2


def test_multi_fidelity_unused_budget_raises(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 81.0], fidelities=[2, 52], budget=3)  # left 1 + 50/52
    with pytest.raises(ValueError, match="left unused"):
        load_runs(tmp_path)


def test_legacy_files_load_with_missing_fidelity(tmp_path: Path) -> None:
    """Files written before multi-fidelity (no fidelity / z_max keys) still load."""
    write_run(tmp_path, [80.0, 85.0, 83.0], legacy=True)
    df = load_runs(tmp_path)
    assert len(df) == 3
    assert df["fidelity"].isna().all()
    assert df["z_max"].isna().all()


def test_non_contiguous_indices_raise(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0, 83.0], indices=[0, 2, 1])
    with pytest.raises(ValueError, match="indices"):
        load_runs(tmp_path)


# --------------------------------------------------------------------------
# check_unique_runs
# --------------------------------------------------------------------------


def test_duplicate_runs_across_experiments_raise(tmp_path: Path) -> None:
    """Concatenating the same run from two experiments is caught."""
    write_run(tmp_path / "exp_a", [80.0, 85.0], seed=3)
    write_run(tmp_path / "exp_b", [80.0, 85.0], seed=3)
    combined = pd.concat([load_runs(tmp_path / "exp_a"), load_runs(tmp_path / "exp_b")])
    with pytest.raises(ValueError, match="Duplicate runs") as err:
        check_unique_runs(combined)
    # The message names the run once, not once per evaluation.
    assert str(err.value).count("'seed': 3") == 1


def test_duplicate_within_one_directory_raises(tmp_path: Path) -> None:
    """The same run stored twice in one experiment folder is caught."""
    path = write_run(tmp_path, [80.0, 85.0], seed=3)
    copy = tmp_path / "copy" / "seed_3.json"
    copy.parent.mkdir()
    copy.write_text(path.read_text())
    with pytest.raises(ValueError, match="Duplicate runs"):
        load_runs(tmp_path)


def test_distinct_runs_pass(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0], seed=0)
    write_run(tmp_path, [80.0, 85.0], seed=1)
    check_unique_runs(load_runs(tmp_path))


# --------------------------------------------------------------------------
# check_complete
# --------------------------------------------------------------------------


def write_design(
    run_dir: Path, instances=("3945", "126029"), optimizers=("rnd", "smac-FF"), seeds=(0, 1, 2)
) -> None:
    """Write a complete instance × optimizer × seed design."""
    for inst in instances:
        for opt in optimizers:
            for seed in seeds:
                write_run(run_dir, [80.0, 85.0], instance=inst, optimizer=opt, seed=seed)


def test_complete_design_passes(tmp_path: Path) -> None:
    write_design(tmp_path)
    check_complete(load_runs(tmp_path))


def test_missing_seed_reported(tmp_path: Path) -> None:
    write_design(tmp_path)
    (tmp_path / "lcbench" / "126029" / "smac-FF" / "seed_2.json").unlink()
    with pytest.raises(ValueError, match=r"lcbench/126029/smac-FF: missing seeds \[2\]"):
        check_complete(load_runs(tmp_path))


def test_missing_optimizer_reported(tmp_path: Path) -> None:
    write_design(tmp_path)
    for f in (tmp_path / "lcbench" / "3945" / "rnd").iterdir():
        f.unlink()
    with pytest.raises(ValueError, match=r"lcbench/3945: missing optimizers \['rnd'\]"):
        check_complete(load_runs(tmp_path))


def test_multiple_budgets_reported(tmp_path: Path) -> None:
    write_design(tmp_path)
    write_run(tmp_path, [80.0, 85.0, 86.0], instance="3945", optimizer="smac-FF", seed=0)
    with pytest.raises(ValueError, match=r"lcbench/3945: multiple budgets \[2, 3\]"):
        check_complete(load_runs(tmp_path))


def test_multiple_targets_reported(tmp_path: Path) -> None:
    write_design(tmp_path)
    write_run(
        tmp_path,
        [0.2, 0.1],
        instance="3945",
        optimizer="rnd",
        seed=0,
        metrics=[{"name": "time", "minimize": True}],
    )
    with pytest.raises(ValueError, match=r"lcbench: multiple targets"):
        check_complete(load_runs(tmp_path))


def test_all_problems_reported_at_once(tmp_path: Path) -> None:
    """Several problems end up in one error, not one per rerun."""
    write_design(tmp_path)
    (tmp_path / "lcbench" / "126029" / "smac-FF" / "seed_2.json").unlink()
    (tmp_path / "lcbench" / "3945" / "rnd" / "seed_0.json").unlink()
    with pytest.raises(ValueError) as err:
        check_complete(load_runs(tmp_path))
    message = str(err.value)
    assert "126029/smac-FF: missing seeds [2]" in message
    assert "3945/rnd: missing seeds [0]" in message


def test_different_budgets_across_scenarios_allowed(tmp_path: Path) -> None:
    """Budgets may differ between scenarios, only not within an instance."""
    for opt in ("rnd", "smac-FF"):
        write_run(tmp_path, [80.0, 85.0], optimizer=opt)
        write_run(
            tmp_path,
            [0.2, 0.1, 0.05],
            scenario="rbv2_super",
            instance="1053",
            optimizer=opt,
            metrics=[{"name": "acc", "minimize": False}],
        )
    check_complete(load_runs(tmp_path))


# --------------------------------------------------------------------------
# incumbent_traces
# --------------------------------------------------------------------------


def test_incumbent_known_values_maximize(tmp_path: Path) -> None:
    """Accuracy (maximized): loss = -value, incumbent = running best."""
    write_run(tmp_path, [80.0, 85.0, 83.0, 90.0, 88.0])
    tr = incumbent_traces(load_runs(tmp_path))
    assert tr["loss"].tolist() == [-80.0, -85.0, -83.0, -90.0, -88.0]
    assert tr["incumbent"].tolist() == [-80.0, -85.0, -85.0, -90.0, -90.0]
    assert tr["incumbent_raw"].tolist() == [80.0, 85.0, 85.0, 90.0, 90.0]


def test_incumbent_known_values_minimize(tmp_path: Path) -> None:
    """Error (minimized): loss = value, incumbent = running minimum."""
    write_run(
        tmp_path,
        [0.3, 0.1, 0.2, 0.05],
        scenario="iaml_rpart",
        instance="40981",
        metrics=[{"name": "mmce", "minimize": True}],
    )
    tr = incumbent_traces(load_runs(tmp_path))
    assert tr["loss"].tolist() == [0.3, 0.1, 0.2, 0.05]
    assert tr["incumbent"].tolist() == [0.3, 0.1, 0.1, 0.05]
    assert tr["incumbent_raw"].tolist() == [0.3, 0.1, 0.1, 0.05]


def test_incumbent_restarts_per_run(tmp_path: Path) -> None:
    """A good early run must not leak into the next run's incumbent."""
    write_run(tmp_path, [95.0, 90.0], seed=0)
    write_run(tmp_path, [70.0, 75.0], seed=1)
    tr = incumbent_traces(load_runs(tmp_path))
    assert tr.loc[tr["seed"] == 1, "incumbent_raw"].tolist() == [70.0, 75.0]


def test_incumbent_never_increases(tmp_path: Path) -> None:
    for seed, values in enumerate([[80.0, 70.0, 90.0, 60.0], [50.0, 95.0, 40.0, 96.0]]):
        write_run(tmp_path, values, seed=seed)
    tr = incumbent_traces(load_runs(tmp_path))
    for _, run in tr.groupby(["seed"]):
        assert run["incumbent"].is_monotonic_decreasing


def test_frac_ends_at_one(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0, 83.0, 90.0])
    tr = incumbent_traces(load_runs(tmp_path))
    assert tr["frac"].tolist() == [0.25, 0.5, 0.75, 1.0]


def test_incumbent_independent_of_row_order(tmp_path: Path) -> None:
    """Shuffled input gives the same traces (sorting happens inside)."""
    for seed in (0, 1):
        write_run(tmp_path, [80.0, 70.0, 90.0, 60.0], seed=seed)
    df = load_runs(tmp_path)
    shuffled = df.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(incumbent_traces(df), incumbent_traces(shuffled))


def test_input_not_modified(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0])
    df = load_runs(tmp_path)
    before = df.copy()
    incumbent_traces(df)
    pd.testing.assert_frame_equal(df, before)


# --------------------------------------------------------------------------
# normalized_regret
# --------------------------------------------------------------------------


def regret_of(tmp_path: Path) -> pd.DataFrame:
    return normalized_regret(incumbent_traces(load_runs(tmp_path)))


def test_regret_known_values(tmp_path: Path) -> None:
    """Best = 90, worst = 70 over both runs; regret = (90 - best_so_far) / 20."""
    write_run(tmp_path, [70.0, 80.0, 90.0], optimizer="rnd")
    write_run(tmp_path, [75.0, 85.0, 85.0], optimizer="smac-FF")
    rg = regret_of(tmp_path)
    assert rg.loc[rg["optimizer"] == "rnd", "regret"].tolist() == pytest.approx([1.0, 0.5, 0.0])
    assert rg.loc[rg["optimizer"] == "smac-FF", "regret"].tolist() == pytest.approx(
        [0.75, 0.25, 0.25]
    )


def test_regret_in_unit_interval(tmp_path: Path) -> None:
    for seed, values in enumerate([[60.0, 95.0, 70.0], [80.0, 81.0, 99.0]]):
        write_run(tmp_path, values, seed=seed)
    rg = regret_of(tmp_path)
    assert rg["regret"].between(0.0, 1.0).all()


def test_regret_reference_uses_all_evaluations(tmp_path: Path) -> None:
    """Worst is the worst single evaluation, not the worst incumbent."""
    write_run(tmp_path, [90.0, 50.0, 95.0], seed=0)  # 50 is never an incumbent
    write_run(tmp_path, [80.0, 85.0, 85.0], seed=1)
    rg = regret_of(tmp_path)
    # best 95, worst 50: seed 1 ends at (95 - 85) / 45.
    assert rg.loc[rg["seed"] == 1, "regret"].iloc[-1] == pytest.approx(10 / 45)


def test_regret_normalized_per_instance(tmp_path: Path) -> None:
    """Instances on different scales are normalized separately."""
    write_run(tmp_path, [90.0, 100.0], instance="3945")
    write_run(tmp_path, [80.0, 85.0], instance="167200")
    rg = regret_of(tmp_path)
    for _, inst in rg.groupby("instance"):
        assert inst["regret"].tolist() == pytest.approx([1.0, 0.0])


def test_regret_same_for_minimize_and_maximize(tmp_path: Path) -> None:
    """acc and mmce = 1 - acc give identical regret curves."""
    write_run(tmp_path / "acc", [0.7, 0.8, 0.75, 0.9], metrics=[{"name": "acc", "minimize": False}])
    write_run(
        tmp_path / "mmce", [0.3, 0.2, 0.25, 0.1], metrics=[{"name": "mmce", "minimize": True}]
    )
    acc = regret_of(tmp_path / "acc")["regret"].tolist()
    mmce = regret_of(tmp_path / "mmce")["regret"].tolist()
    assert acc == pytest.approx(mmce)


def test_regret_flat_instance_raises(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 80.0, 80.0])
    with pytest.raises(ValueError, match="No spread"):
        regret_of(tmp_path)


# --------------------------------------------------------------------------
# instance_ranks
# --------------------------------------------------------------------------


def ranks_of(tmp_path: Path) -> pd.DataFrame:
    return instance_ranks(incumbent_traces(load_runs(tmp_path)))


def rank_at(ranks: pd.DataFrame, optimizer: str, frac: float, instance: str = "3945") -> float:
    row = ranks[
        (ranks["optimizer"] == optimizer)
        & (ranks["instance"] == instance)
        & (ranks["frac"] == frac)
    ]
    assert len(row) == 1
    return float(row["rank"].iloc[0])


def test_ranks_columns_and_shape(tmp_path: Path) -> None:
    """One row per (scenario, instance, optimizer, frac), seeds collapsed."""
    for opt in ("rnd", "optuna-FF", "smac-FF"):
        for seed in (0, 1):
            write_run(tmp_path, [80.0, 85.0], optimizer=opt, seed=seed)
    ranks = ranks_of(tmp_path)
    assert list(ranks.columns) == ["scenario", "instance", "optimizer", "frac", "rank"]
    assert len(ranks) == 3 * 2  # 3 optimizers × 2 budget points


def test_ranks_known_order(tmp_path: Path) -> None:
    """Higher accuracy → lower loss → better (smaller) rank."""
    write_run(tmp_path, [85.0], optimizer="rnd")
    write_run(tmp_path, [86.4], optimizer="optuna-FF")
    write_run(tmp_path, [87.1], optimizer="smac-FF")
    ranks = ranks_of(tmp_path)
    assert rank_at(ranks, "smac-FF", 1.0) == 1.0
    assert rank_at(ranks, "optuna-FF", 1.0) == 2.0
    assert rank_at(ranks, "rnd", 1.0) == 3.0


def test_ranks_use_incumbent_not_current_value(tmp_path: Path) -> None:
    """A later bad evaluation does not worsen the rank (incumbent keeps the best)."""
    write_run(tmp_path, [90.0, 50.0], optimizer="rnd")
    write_run(tmp_path, [80.0, 85.0], optimizer="smac-FF")
    ranks = ranks_of(tmp_path)
    assert rank_at(ranks, "rnd", 1.0) == 1.0


def test_ties_get_average_rank(tmp_path: Path) -> None:
    write_run(tmp_path, [85.0], optimizer="rnd")
    write_run(tmp_path, [85.0], optimizer="optuna-FF")
    write_run(tmp_path, [87.0], optimizer="smac-FF")
    ranks = ranks_of(tmp_path)
    assert rank_at(ranks, "smac-FF", 1.0) == 1.0
    assert rank_at(ranks, "rnd", 1.0) == 2.5
    assert rank_at(ranks, "optuna-FF", 1.0) == 2.5


def test_seed_mean_decides_not_seed_pairing(tmp_path: Path) -> None:
    """Ranked on seed means, so relabelling seeds cannot change the result.

    Per-seed pairing would make B win 2 of 3 seeds; the seed means
    (A = 85, B ≈ 84.67) make A better.
    """
    for seed, value in enumerate([90.0, 85.0, 80.0]):
        write_run(tmp_path, [value], optimizer="A", seed=seed)
    for seed, value in enumerate([84.0, 88.0, 82.0]):
        write_run(tmp_path, [value], optimizer="B", seed=seed)
    ranks = ranks_of(tmp_path)
    assert rank_at(ranks, "A", 1.0) == 1.0
    assert rank_at(ranks, "B", 1.0) == 2.0


def test_ranked_within_instance(tmp_path: Path) -> None:
    """Each instance is ranked separately, whatever its accuracy scale."""
    write_run(tmp_path, [99.0], optimizer="rnd", instance="3945")
    write_run(tmp_path, [98.0], optimizer="smac-FF", instance="3945")
    write_run(tmp_path, [80.0], optimizer="rnd", instance="167200")
    write_run(tmp_path, [83.0], optimizer="smac-FF", instance="167200")
    ranks = ranks_of(tmp_path)
    assert rank_at(ranks, "rnd", 1.0, instance="3945") == 1.0
    assert rank_at(ranks, "smac-FF", 1.0, instance="167200") == 1.0


def test_ranks_average_to_k_plus_one_over_two(tmp_path: Path) -> None:
    """With K optimizers, ranks at every (instance, frac) sum to K(K+1)/2."""
    for opt, values in {
        "rnd": [80.0, 70.0, 90.0],
        "optuna-FF": [85.0, 85.0, 86.0],
        "smac-FF": [60.0, 95.0, 95.0],
    }.items():
        for seed in (0, 1):
            write_run(tmp_path, values, optimizer=opt, seed=seed)
    ranks = ranks_of(tmp_path)
    means = ranks.groupby(["scenario", "instance", "frac"])["rank"].mean()
    assert means.tolist() == pytest.approx([2.0] * len(means))


# --------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------


def frame(rows: list[tuple]) -> pd.DataFrame:
    """Small regret-style table: (instance, optimizer, seed, frac, regret)."""
    df = pd.DataFrame(rows, columns=["instance", "optimizer", "seed", "frac", "regret"])
    df.insert(0, "scenario", "lcbench")
    return df


def test_aggregate_seed_mean_then_instance_mean() -> None:
    """Seeds averaged first: instance means 0.2 and 0.6 → mean 0.4, n = 2."""
    df = frame(
        [
            ("a", "rnd", 0, 1.0, 0.1),
            ("a", "rnd", 1, 1.0, 0.3),  # instance a: 0.2
            ("b", "rnd", 0, 1.0, 0.5),
            ("b", "rnd", 1, 1.0, 0.7),  # instance b: 0.6
        ]
    )
    out = aggregate(df, "regret")
    row = out.iloc[0]
    assert row["mean"] == pytest.approx(0.4)
    assert row["n"] == 2
    # sd of [0.2, 0.6] (ddof=1) = 0.2828..., se = sd / sqrt(2) = 0.2
    assert row["se"] == pytest.approx(0.2)


def test_aggregate_counts_instances_not_runs() -> None:
    """Ten seeds on each of 4 instances is n = 4, not 40."""
    rows = [(inst, "rnd", s, 1.0, 0.1 * i) for i, inst in enumerate("abcd") for s in range(10)]
    out = aggregate(frame(rows), "regret")
    assert out["n"].tolist() == [4]


def test_aggregate_unbalanced_seeds_weight_instances_equally() -> None:
    """An instance with more seeds does not get more weight."""
    df = frame(
        [
            ("a", "rnd", 0, 1.0, 0.2),
            ("b", "rnd", 0, 1.0, 0.8),
            ("b", "rnd", 1, 1.0, 0.8),
        ]
    )
    # Instance means 0.2 and 0.8 → 0.5. Pooling all rows would give 0.6.
    assert aggregate(df, "regret")["mean"].iloc[0] == pytest.approx(0.5)


def test_aggregate_over_seed() -> None:
    """Per-instance supplement: mean ± SE over seeds, n = number of seeds."""
    df = frame([("a", "rnd", s, 1.0, v) for s, v in enumerate([0.1, 0.2, 0.3])])
    out = aggregate(df, "regret", over="seed")
    row = out.iloc[0]
    assert row["instance"] == "a"
    assert row["mean"] == pytest.approx(0.2)
    assert row["n"] == 3
    assert row["se"] == pytest.approx(0.1 / np.sqrt(3))


def test_aggregate_rank_table_has_no_seed_step() -> None:
    """Rank tables (no seed column) are averaged over instances directly."""
    ranks = pd.DataFrame(
        {
            "scenario": "lcbench",
            "instance": ["a", "b", "a", "b"],
            "optimizer": ["rnd", "rnd", "smac-FF", "smac-FF"],
            "frac": 1.0,
            "rank": [2.0, 1.0, 1.0, 2.0],
        }
    )
    out = aggregate(ranks, "rank").set_index("optimizer")
    assert out.loc["rnd", "mean"] == pytest.approx(1.5)
    assert out.loc["smac-FF", "n"] == 2


def test_aggregate_columns_and_one_row_per_curve_point() -> None:
    rows = [
        (inst, opt, s, f, 0.5)
        for inst in "ab"
        for opt in ("rnd", "smac-FF")
        for s in range(3)
        for f in (0.5, 1.0)
    ]
    out = aggregate(frame(rows), "regret")
    assert list(out.columns) == ["optimizer", "frac", "mean", "std", "n", "se"]
    assert len(out) == 2 * 2  # optimizers × budget points


def test_aggregate_single_instance_se_is_nan() -> None:
    """One instance: no spread to estimate, so SE is NaN, not 0."""
    out = aggregate(frame([("a", "rnd", 0, 1.0, 0.3), ("a", "rnd", 1, 1.0, 0.5)]), "regret")
    assert np.isnan(out["se"].iloc[0])


def test_aggregate_rejects_bad_input() -> None:
    df = frame([("a", "rnd", 0, 1.0, 0.3)])
    with pytest.raises(ValueError, match="not in table"):
        aggregate(df, "incumbent")
    with pytest.raises(ValueError, match="over must be"):
        aggregate(df, "regret", over="optimizer")
    ranks = df.drop(columns="seed").rename(columns={"regret": "rank"})
    with pytest.raises(ValueError, match="seed column"):
        aggregate(ranks, "rank", over="seed")


def test_full_pipeline_end_to_end(tmp_path: Path) -> None:
    """load → incumbents → regret/ranks → aggregate, on a small complete design."""
    write_design(
        tmp_path, instances=("3945", "126029"), optimizers=("rnd", "smac-FF"), seeds=(0, 1)
    )
    df = load_runs(tmp_path)
    check_complete(df)
    traces = incumbent_traces(df)
    regret = aggregate(normalized_regret(traces), "regret")
    ranks = aggregate(instance_ranks(traces), "rank")
    assert regret["n"].eq(2).all() and ranks["n"].eq(2).all()
    assert regret["mean"].between(0, 1).all()
    assert ranks.groupby("frac")["mean"].mean().tolist() == pytest.approx([1.5, 1.5])


# --------------------------------------------------------------------------
# at_budget
# --------------------------------------------------------------------------


def budget_table(budget: int) -> pd.DataFrame:
    fracs = [k / budget for k in range(1, budget + 1)]
    return pd.DataFrame({"optimizer": "rnd", "frac": fracs, "mean": range(budget)})


def test_at_budget_rounds_down() -> None:
    """25 % of 126 is 31.5 evaluations: pick t = 31 (at most 25 % spent)."""
    out = at_budget(budget_table(126), 0.25)
    assert out["frac"].tolist() == [31 / 126]


def test_at_budget_exact_point() -> None:
    """Exact points survive floating-point error, e.g. 1.0 and 32/128 = 0.25."""
    assert at_budget(budget_table(126), 1.0)["frac"].tolist() == [1.0]
    assert at_budget(budget_table(128), 0.25)["frac"].tolist() == [0.25]


def test_at_budget_keeps_all_rows_at_that_point() -> None:
    table = pd.concat([budget_table(126), budget_table(126).assign(optimizer="smac-FF")])
    out = at_budget(table, 0.5)
    assert sorted(out["optimizer"]) == ["rnd", "smac-FF"]
    assert out["frac"].nunique() == 1


def test_at_budget_below_first_point_raises() -> None:
    with pytest.raises(ValueError, match="No budget point"):
        at_budget(budget_table(126), 0.005)


# --------------------------------------------------------------------------
# to_grid
# --------------------------------------------------------------------------


def grid_of(tmp_path: Path) -> pd.DataFrame:
    return to_grid(normalized_regret(incumbent_traces(load_runs(tmp_path))))


def test_grid_full_fidelity_equals_traces(tmp_path: Path) -> None:
    """One evaluation per unit of budget: the grid is exactly the trace."""
    write_run(tmp_path, [80.0, 85.0, 83.0, 90.0])
    traces = normalized_regret(incumbent_traces(load_runs(tmp_path)))
    grid = to_grid(traces)
    assert grid["frac"].tolist() == traces["frac"].tolist() == [0.25, 0.5, 0.75, 1.0]
    for col in ("incumbent", "incumbent_raw", "regret"):
        assert grid[col].tolist() == pytest.approx(traces[col].tolist())


def test_grid_one_row_per_run_and_point(tmp_path: Path) -> None:
    for opt in ("rnd", "hyperband"):
        for seed in (0, 1):
            write_run(tmp_path, [80.0, 85.0, 83.0], optimizer=opt, seed=seed)
    grid = grid_of(tmp_path)
    assert len(grid) == 2 * 2 * 3
    assert list(grid.columns) == [
        "scenario",
        "instance",
        "optimizer",
        "seed",
        "budget",
        "frac",
        "incumbent",
        "incumbent_raw",
        "regret",
    ]
    assert not grid.duplicated(["optimizer", "seed", "frac"]).any()


def test_grid_multi_fidelity_step_function(tmp_path: Path) -> None:
    """26 calls at epoch 2 cost exactly 1: all of them count at b = 1/B.

    Values rise with each call, so the incumbent at grid point 1 is the 26th
    value, and at point 2 the 52nd (float sums of 2/52 must not drop any).
    """
    values = [50.0 + i for i in range(52)]
    write_run(tmp_path, values, fidelities=[2] * 52, budget=2, optimizer="hyperband")
    grid = grid_of(tmp_path)
    assert grid["frac"].tolist() == [0.5, 1.0]
    assert grid["incumbent_raw"].tolist() == [values[25], values[51]]


def test_grid_uses_last_evaluation_within_budget(tmp_path: Path) -> None:
    """A point between evaluations takes the earlier one, never a later one."""
    # spent: 6/52, 23/52, 75/52 (> 1), ... -> at k = 1 only the first two count.
    write_run(tmp_path, [80.0, 85.0, 99.0, 70.0], fidelities=[6, 17, 52, 52], budget=3)
    grid = grid_of(tmp_path)
    assert grid["incumbent_raw"].tolist() == [85.0, 99.0, 99.0]


def test_grid_mixes_full_and_multi_fidelity_on_same_points(tmp_path: Path) -> None:
    """Both kinds of run land on identical frac values, so they can be ranked."""
    write_run(tmp_path, [80.0, 85.0, 83.0], optimizer="rnd")
    write_run(
        tmp_path,
        [70.0, 75.0, 90.0, 91.0, 92.0],
        fidelities=[2, 6, 52, 52, 17],
        budget=3,
        optimizer="hyperband",
    )
    grid = grid_of(tmp_path)
    fracs = grid.groupby("optimizer")["frac"].apply(list)
    assert fracs["rnd"] == fracs["hyperband"] == [1 / 3, 2 / 3, 1.0]


def test_grid_nan_before_first_evaluation() -> None:
    """A run whose first evaluation costs more than 1 has no value at b = 1/B."""
    traces = pd.DataFrame(
        {
            "scenario": "lcbench",
            "instance": "3945",
            "optimizer": "x",
            "seed": 0,
            "budget": 3,
            "t": [1, 2],
            "spent": [1.5, 2.5],
            "incumbent": [-80.0, -85.0],
            "incumbent_raw": [80.0, 85.0],
        }
    )
    grid = to_grid(traces)
    assert np.isnan(grid["incumbent"].iloc[0])
    assert grid["incumbent_raw"].tolist()[1:] == [80.0, 85.0]


def test_grid_rejects_non_integer_budget() -> None:
    traces = pd.DataFrame(
        {
            "scenario": "lcbench",
            "instance": "3945",
            "optimizer": "x",
            "seed": 0,
            "budget": 2.5,
            "t": [1],
            "spent": [1.0],
            "incumbent": [-80.0],
        }
    )
    with pytest.raises(ValueError, match="integer budget"):
        to_grid(traces)


def test_grid_input_not_modified(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0])
    traces = incumbent_traces(load_runs(tmp_path))
    before = traces.copy()
    to_grid(traces)
    pd.testing.assert_frame_equal(traces, before)


def test_grid_pipeline_ranks_mixed_methods(tmp_path: Path) -> None:
    """load → traces → regret → grid → ranks/aggregate with FF and MF methods."""
    for seed in (0, 1):
        for inst in ("3945", "126029"):
            write_run(tmp_path, [80.0, 85.0, 86.0], optimizer="rnd", seed=seed, instance=inst)
            write_run(
                tmp_path,
                [60.0, 70.0, 95.0, 96.0, 97.0],
                fidelities=[2, 6, 52, 52, 17],
                budget=3,
                optimizer="hyperband",
                seed=seed,
                instance=inst,
            )
    df = load_runs(tmp_path)
    check_complete(df)
    grid = to_grid(normalized_regret(incumbent_traces(df)))
    ranks = aggregate(instance_ranks(grid), "rank")
    final = at_budget(ranks, 1.0).set_index("optimizer")["mean"]
    assert final["hyperband"] == 1.0 and final["rnd"] == 2.0
    assert aggregate(grid, "regret")["n"].eq(2).all()


# --------------------------------------------------------------------------
# best_below_top
# --------------------------------------------------------------------------
from src.analysis import best_below_top


def test_best_below_top_full_fidelity_never_flagged(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0, 83.0])
    report = best_below_top(load_runs(tmp_path))
    assert not report["below_top"].any()
    assert report["gap"].tolist() == [0.0]


def test_best_below_top_flags_low_fidelity_best(tmp_path: Path) -> None:
    """Best value (90) at epoch 17, best at epoch 52 is 88: gap 2 points."""
    write_run(tmp_path, [70.0, 90.0, 88.0], fidelities=[2, 17, 52], budget=2)
    report = best_below_top(load_runs(tmp_path))
    assert report["below_top"].tolist() == [True]
    assert report["gap"].tolist() == pytest.approx([2.0])


def test_best_below_top_minimized_metric(tmp_path: Path) -> None:
    """For a minimized metric the low-fidelity best is the smaller value."""
    write_run(
        tmp_path,
        [0.30, 0.10, 0.15],
        fidelities=[2, 17, 52],
        budget=2,
        metrics=[{"name": "mmce", "minimize": True}],
    )
    report = best_below_top(load_runs(tmp_path))
    assert report["below_top"].tolist() == [True]
    assert report["gap"].tolist() == pytest.approx([0.05])


def test_best_below_top_never_reached_top(tmp_path: Path) -> None:
    write_run(tmp_path, [70.0, 75.0], fidelities=[2, 6], budget=1)
    report = best_below_top(load_runs(tmp_path))
    assert report["below_top"].tolist() == [True]
    assert report["gap"].isna().all()


def test_best_below_top_legacy_files_count_as_top(tmp_path: Path) -> None:
    write_run(tmp_path, [80.0, 85.0], legacy=True)
    assert not best_below_top(load_runs(tmp_path))["below_top"].any()


def test_friedman_matches_hand_computation() -> None:
    # 3 instances, 3 methods; ranks per row: (1, 2, 3), (1, 3, 2), (2, 1, 3)
    values = pd.DataFrame(
        [[0.1, 0.2, 0.3], [0.1, 0.3, 0.2], [0.2, 0.1, 0.3]], columns=["a", "b", "c"]
    )
    stat, df, p = friedman_test(values)
    # mean ranks 4/3, 2, 8/3 -> 12*3/(3*4) * (16/9 + 4 + 64/9 - 12) = 3 * 8/9
    assert stat == pytest.approx(8 / 3)
    assert df == 2


def test_ties_get_average_rank() -> None:
    values = pd.DataFrame([[0.1, 0.1, 0.3]], columns=["a", "b", "c"])
    assert rank_matrix(values).iloc[0].tolist() == [1.5, 1.5, 3.0]


def test_nemenyi_cd_matches_scmamp_formula() -> None:
    # k = 8, N = 34: q_0.95(8, 264)/sqrt(2) = 3.0554 -> CD = 1.8152
    assert nemenyi_cd(8, 34) == pytest.approx(1.8152, abs=1e-4)


def test_cd_groups() -> None:
    ranks = pd.Series({"a": 1.0, "b": 1.5, "c": 3.0, "d": 3.4})
    assert cd_groups(ranks, cd=1.0) == [("a", "b"), ("c", "d")]
    # a reaches c (2.0 < 2.2) but not d (2.4); b reaches d (1.9): two overlapping bars.
    assert cd_groups(ranks, cd=2.2) == [("a", "b", "c"), ("b", "c", "d")]
    # a reaches d (2.4 < 2.5): one bar covers everything.
    assert cd_groups(ranks, cd=2.5) == [("a", "b", "c", "d")]


def test_holm_hand_example() -> None:
    # m = 3: sorted 0.01, 0.02, 0.04 -> 0.03, 0.04, 0.04 (max-accumulated)
    adjusted = holm(np.array([0.04, 0.01, 0.02]))
    assert adjusted == pytest.approx([0.04, 0.03, 0.04])


def test_holm_caps_at_one() -> None:
    assert holm(np.array([0.5, 0.6])).max() == 1.0


def test_wilcoxon_holm_detects_dominance() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.1, 0.5, size=20)
    values = pd.DataFrame(
        {"good": base - 0.05, "bad": base + 0.05, "same": base + rng.normal(0, 1e-3, 20)}
    )
    out = wilcoxon_holm(values).set_index(["a", "b"])
    assert out.loc[("good", "bad"), "significant"]
    assert out.loc[("good", "bad"), "wins_a"] == 20


def _two_eval_run() -> pd.DataFrame:
    """One run: a good value at epoch 2, then a worse one at epoch 52."""
    base = {
        "scenario": "lcbench",
        "instance": "1",
        "optimizer": "x",
        "seed": 0,
        "budget": 2,
        "z_max": 52,
        "minimize": True,
    }
    return pd.DataFrame(
        [
            {**base, "t": 1, "fidelity": 2, "value": 0.1, "spent": 2 / 52},
            {**base, "t": 2, "fidelity": 52, "value": 0.3, "spent": 2 / 52 + 1},
            {**base, "t": 3, "fidelity": 2, "value": 0.05, "spent": 4 / 52 + 1},
        ]
    )


def test_incumbent_all_counts_every_fidelity() -> None:
    inc = incumbent_traces(_two_eval_run(), fidelity="all")["incumbent"].tolist()
    assert inc == [0.1, 0.1, 0.05]


def test_incumbent_top_counts_only_top_fidelity() -> None:
    inc = incumbent_traces(_two_eval_run(), fidelity="top")["incumbent"].tolist()
    assert np.isnan(inc[0])  # no epoch-52 evaluation yet
    assert inc[1:] == [0.3, 0.3]  # the later epoch-2 value 0.05 does not count


def test_incumbent_rejects_unknown_fidelity() -> None:
    with pytest.raises(ValueError):
        incumbent_traces(_two_eval_run(), fidelity="low")
