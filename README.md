# STRATA

*Search-space sTRucture And Tuner Assessment*

An empirical comparison of hyperparameter optimization (HPO) methods on a
surrogate-based benchmark. All experiments use the `lcbench` scenario of
[YAHPO Gym](https://github.com/slds-lmu/yahpo_gym) (34 instances, 30 seeds per
method) and follow the experimental protocol of Pfisterer et al. (2022) as
closely as possible.

- **Single-objective** (validation accuracy): three full-fidelity methods
  (random search, TPE, SMAC) and five multi-fidelity methods (Hyperband,
  SMAC-HB, BOHB, DEHB, TPE with median pruning). The multi-fidelity methods
  share the same Hyperband rungs (2, 6, 17 and 52 epochs).
- **Multi-objective** (validation accuracy and cross-entropy): random search,
  random search with 4x the evaluations, ParEGO, NSGA-II and MOTPE.

All methods get the same budget of ⌈20 + 40·√d⌉ = 126 full-fidelity
evaluations and are compared by normalized regret (single-objective) or the
normalized hypervolume indicator (multi-objective), mean ranks, Friedman
tests with Nemenyi critical differences, and Wilcoxon–Holm tests.

| Single-objective: mean rank | Multi-objective: mean normalized HVI |
|---|---|
| ![Mean rank, single-objective](docs/rank_so.png) | ![Mean HVI, multi-objective](docs/hvi_mo.png) |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Linux. Python 3.11 and all
pinned dependencies are installed by uv.

```bash
git clone https://github.com/slds-lmu/yahpo_data ../yahpo_data   # surrogate models, next to the project
bash scripts/build_pyrfr.sh                                        # patched pyrfr wheel for SMAC (vendor/)
uv sync
uv run pytest                                                      # optional: run the tests
```

## Running experiments

`run.py` runs every optimizer on every instance for every seed and writes one
JSON file per run (metadata and full archive of evaluations).

```bash
# Single-objective study
uv run python run.py --scenario lcbench --objectives accuracy \
    --seeds $(seq 0 29) --workers 8 --out-path results/final_so

# Multi-objective study
uv run python run.py --scenario lcbench --objectives accuracy logloss \
    --seeds $(seq 0 29) --workers 8 --out-path results/final_mo
```

Without `--optimizers`, every method that supports the number of objectives
is run. Use `--instances` to select instances, `--resume` to continue an
interrupted run and `--overwrite` to start over. See `uv run python run.py --help`.

## Analyzing results

```bash
uv run python analyze.py results/final_so results/final_mo
uv run python analyze.py results/final_so --incumbent top          # sensitivity check
uv run python -m scripts.appendix_tables results/final_so results/final_mo
```

Figures (PDF and PNG) and tables are written to `<run_dir>/figures/`. The
analysis detects single- or multi-objective results automatically.

## Project structure

```
run.py                  run an experiment
analyze.py              figures, tables and statistical tests
src/
  setup_cli.py          command line and optimizer registry
  suite.py              suite of scenarios and instances, budgets
  evaluator.py          the only route to YAHPO Gym; budget accounting
  parallel.py           serial and parallel execution of runs
  results.py            result files (metadata and archive)
  analysis.py           regret, budget grid, ranks and statistical tests
  mo_analysis.py        Pareto fronts and hypervolume indicator
  plotting.py           all figures
optimizers/             one wrapper per method (Optuna, SMAC, DEHB, Syne Tune)
scripts/                appendix tables, result comparison, inspection
tests/                  unit and contract tests
```

## Reference

```bibtex
@misc{pfisterer2022yahpogymefficient,
      title={YAHPO Gym -- An Efficient Multi-Objective Multi-Fidelity Benchmark for Hyperparameter Optimization},
      author={Florian Pfisterer and Lennart Schneider and Julia Moosbauer and Martin Binder and Bernd Bischl},
      year={2022},
      eprint={2109.03670},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2109.03670},
}
```