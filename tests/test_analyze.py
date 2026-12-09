"""Smoke test for analyze.py: a small complete experiment produces all outputs."""

from pathlib import Path

import pandas as pd
import pytest

import analyze
from test_analysis import write_design, write_run

EXPECTED = [
    # anytime curves
    "rank.pdf", "rank.png", "rank_all.pdf", "rank_all.png",
    "regret.pdf", "regret.png", "regret_per_instance.pdf", "regret_per_instance.png",
    # tables
    "summary.csv", "per_seed.csv", "incumbent_fidelity.csv",
    # statistical tests (written only with more than one instance)
    "friedman.csv", "wilcoxon_025.csv", "wilcoxon_100.csv",
    "cd_025.pdf", "cd_025.png", "cd_100.pdf", "cd_100.png",
    # per-instance ranks
    "ranks_025.csv", "ranks_100.csv",
    "heatmap_025.pdf", "heatmap_025.png", "heatmap_100.pdf", "heatmap_100.png",
]


def test_analyze_writes_all_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "exp"
    for inst in ("3945", "126029"):
        for opt, values in (("rnd", [80, 82, 81, 84, 83, 85, 84, 86, 85, 87]),
                            ("smac-FF", [79, 83, 85, 86, 88, 88, 89, 90, 90, 91])):
            for seed in (0, 1):
                write_run(run_dir, [float(v + seed) for v in values],
                          instance=inst, optimizer=opt, seed=seed)
    analyze.main([str(run_dir)])
    out = run_dir / "figures"
    assert sorted(p.name for p in out.iterdir()) == sorted(EXPECTED)

    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["metric"]) == {"regret", "rank"}
    final_rank = summary[(summary["metric"] == "rank") & (summary["target"] == 1.0)]
    assert final_rank.set_index("optimizer").loc["smac-FF", "mean"] == pytest.approx(1.0)

    friedman = pd.read_csv(out / "friedman.csv")
    assert list(friedman["target"]) == [0.25, 1.0]
    assert set(friedman[["n", "k"]].itertuples(index=False)) == {(2, 2)}


def test_analyze_refuses_incomplete_experiment(tmp_path: Path, capsys) -> None:
    write_design(tmp_path, instances=("3945",), optimizers=("rnd", "smac-FF"), seeds=(0, 1))
    (tmp_path / "lcbench" / "3945" / "smac-FF" / "seed_1.json").unlink()
    with pytest.raises(SystemExit) as err:
        analyze.main([str(tmp_path)])
    assert err.value.code == 1
    assert "missing seeds [1]" in capsys.readouterr().err
    assert not (tmp_path / "figures").exists()