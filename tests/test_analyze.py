"""Smoke test for analyze.py: a small complete experiment produces all outputs."""

import json
from pathlib import Path

import pandas as pd
import pytest
from test_analysis import write_design, write_run

import analyze

EXPECTED = [
    # anytime curves
    "rank.pdf",
    "rank.png",
    "rank_all.pdf",
    "rank_all.png",
    "regret.pdf",
    "regret.png",
    "regret_per_instance.pdf",
    "regret_per_instance.png",
    "regret_per_instance_p1.pdf",
    "regret_per_instance_p1.png",
    # tables
    "summary.csv",
    "per_seed.csv",
    "incumbent_fidelity.csv",
    # statistical tests (written only with more than one instance)
    "friedman.csv",
    "wilcoxon_025.csv",
    "wilcoxon_100.csv",
    "cd_025.pdf",
    "cd_025.png",
    "cd_100.pdf",
    "cd_100.png",
    # per-instance ranks
    "ranks_025.csv",
    "ranks_100.csv",
    "heatmap_025.pdf",
    "heatmap_025.png",
    "heatmap_100.pdf",
    "heatmap_100.png",
]

EXPECTED_MO = [
    "hvi.pdf",
    "hvi.png",
    "hvi_per_instance.pdf",
    "hvi_per_instance.png",
    "hvi_per_instance_p1.pdf",
    "hvi_per_instance_p1.png",
    "rank.pdf",
    "rank.png",
    "summary.csv",
    "per_seed.csv",
    "friedman.csv",
    "wilcoxon_025.csv",
    "wilcoxon_100.csv",
    "cd_025.pdf",
    "cd_025.png",
    "cd_100.pdf",
    "cd_100.png",
    "ranks_025.csv",
    "ranks_100.csv",
    "heatmap_025.pdf",
    "heatmap_025.png",
    "heatmap_100.pdf",
    "heatmap_100.png",
    "fronts_126029_seed0.pdf",
    "fronts_126029_seed0.png",
]


def test_analyze_writes_all_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "exp"
    for inst in ("3945", "126029"):
        for opt, values in (
            ("rnd", [80, 82, 81, 84, 83, 85, 84, 86, 85, 87]),
            ("smac-FF", [79, 83, 85, 86, 88, 88, 89, 90, 90, 91]),
        ):
            for seed in (0, 1):
                write_run(
                    run_dir,
                    [float(v + seed) for v in values],
                    instance=inst,
                    optimizer=opt,
                    seed=seed,
                )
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


def _write_mo_run(
    run_dir: Path, instance: str, optimizer: str, seed: int, points: list[tuple[float, float]]
) -> None:
    """One two-objective result file (accuracy max, cross-entropy min), budget = len(points)."""
    meta = {
        "scenario": "lcbench",
        "instance": instance,
        "optimizer": optimizer,
        "seed": seed,
        "budget": len(points),
        "z_max": 52,
        "metrics": [
            {"name": "val_accuracy", "minimize": False},
            {"name": "val_cross_entropy", "minimize": True},
        ],
    }
    archive = [
        {
            "index": i,
            "fidelity": 52,
            "cost": 1.0,
            "spent": float(i + 1),
            "config": {},
            "values": [acc, ce],
        }
        for i, (acc, ce) in enumerate(points)
    ]
    path = run_dir / "lcbench" / instance / optimizer / f"seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "archive": archive}), encoding="utf-8")


def test_analyze_mo_writes_all_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "exp_mo"
    good = [
        (70, 0.70),
        (75, 0.65),
        (78, 0.60),
        (82, 0.55),
        (85, 0.50),
        (87, 0.45),
        (89, 0.40),
        (90, 0.35),
        (91, 0.32),
        (92, 0.30),
    ]
    bad = [
        (60, 0.80),
        (64, 0.78),
        (66, 0.75),
        (68, 0.72),
        (70, 0.70),
        (71, 0.69),
        (72, 0.68),
        (73, 0.67),
        (74, 0.66),
        (75, 0.65),
    ]
    for inst in ("3945", "126029"):
        for seed in (0, 1):
            _write_mo_run(run_dir, inst, "smac-ParEGO", seed, [(a + seed, c) for a, c in good])
            _write_mo_run(run_dir, inst, "rnd", seed, [(a + seed, c) for a, c in bad])
    analyze.main([str(run_dir)])
    out = run_dir / "figures"
    assert sorted(p.name for p in out.iterdir()) == sorted(EXPECTED_MO)

    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["metric"]) == {"hvi", "rank"}
    final = summary[(summary["metric"] == "rank") & (summary["target"] == 1.0)]
    assert final.set_index("optimizer").loc["smac-ParEGO", "mean"] == pytest.approx(1.0)


def test_per_instance_pages_split_evenly() -> None:
    """34 instances split into 12, 11 and 11 panels on pages of equal size."""
    import pandas as pd

    from src.plotting import plot_per_instance_pages

    rows = [
        {"scenario": "lcbench", "instance": str(i), "optimizer": "rnd", "frac": f, "mean": 1 - f, "se": 0.0}
        for i in range(34)
        for f in (0.0, 0.5, 1.0)
    ]
    figs = plot_per_instance_pages(pd.DataFrame(rows), "Normalized regret")
    shown = [sum(ax.get_visible() for ax in fig.axes) for fig in figs]
    sizes = {tuple(fig.get_size_inches()) for fig in figs}
    assert shown == [12, 11, 11]
    assert len(sizes) == 1