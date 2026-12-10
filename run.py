"""Run a STRATA experiment: every optimizer on every task of a suite, for every seed.

Usage
-----
    uv run python run.py --scenario lcbench --objectives accuracy --seeds $(seq 0 29) --workers 8 --out-path results/final_so
    uv run python run.py --scenario lcbench --objectives accuracy logloss --seeds $(seq 0 29) --workers 8 --resume --out-path results/final_mo

Steps: parse and validate the arguments (``src.setup_cli``), point YAHPO
Gym at its data, resolve the suite (``src.suite``), then plan and execute
the jobs (``src.parallel``). Each job writes one result file
(``src.results``). See ``python run.py --help`` for all arguments.

Exit codes: 0 on success, 1 if the suite is invalid or any job failed, and
2 for invalid arguments (from argparse).
"""

import argparse
import shutil
import sys

from yahpo_gym import local_config

from src.errors import SuiteError
from src.parallel import plan_jobs, run_parallel, run_serial
from src.setup_cli import parse_args
from src.suite import Suite, resolve_suite


def run() -> None:
    """Entry point: parse arguments, configure YAHPO, resolve the suite and run it.

    YAHPO's configuration file is written here, in the main process only.
    Parallel workers read it and never write it.
    """
    args = parse_args()

    local_config.init_config()
    local_config.set_data_path(args.data_path)

    try:
        suite = resolve_suite(args)
    except SuiteError as err:
        print(f"strata: error: {err}", file=sys.stderr)
        sys.exit(1)

    run_suite(suite, args)


def run_suite(suite: Suite, args: argparse.Namespace) -> None:
    """Plan the jobs of ``suite`` and run them, serially or in parallel.

    With ``--overwrite`` the output folder is deleted first, before planning.
    Otherwise ``--resume`` would skip files that are about to be removed.
    With ``--resume`` existing result files are skipped. A run with failed
    jobs exits with code 1, and rerunning with ``--resume`` repeats exactly
    those jobs.

    Parameters
    ----------
    suite : Suite
        Resolved suite.
    args : argparse.Namespace
        Validated arguments (out_path, optimizers, seeds, overwrite, resume, workers).
    """
    if args.overwrite and args.out_path.exists():
        print(f"Removing existing results in {args.out_path}.")
        shutil.rmtree(args.out_path)

    jobs, skipped = plan_jobs(suite, args.optimizers, args.seeds, args.out_path, args.resume)
    print(f"{len(jobs)} jobs to run, {skipped} skipped (already exist).")

    if args.workers == 1:
        failures = run_serial(jobs)
    else:
        failures = run_parallel(jobs, args.workers)

    if failures:
        print(
            f"strata: {len(failures)}/{len(jobs)} job(s) failed; fix and rerun with --resume.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    run()
