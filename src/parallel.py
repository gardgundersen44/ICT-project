"""Single-job execution for serial and process-parallel suite runs."""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
import multiprocessing as mp
import os
from concurrent.futures import Future, ProcessPoolExecutor, as_completed

from yahpo_gym import BenchmarkSet
from tqdm import tqdm

from src.evaluator import Evaluator
from src.results import build_meta, write_result, result_path
from src.setup_cli import OPTIMIZERS
from src.suite import ScenarioSpec, Task, Suite
from src.bench import make_bench

# Per-process cache: in a spawned worker this dict belongs to that worker only.
_BENCHES: dict[str, BenchmarkSet] = {}

# Thread-pool variables read by numpy/BLAS/onnxruntime at import time.
THREAD_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


@dataclass(frozen=True)
class Job:
    """One (task, optimizer, seed) run.

    Attributes
    ----------
    task : Task
        Scenario and instance to optimize on.
    spec : ScenarioSpec
        Scenario specification (search space, budget, fidelity).
    optimizer : str
        Key into ``OPTIMIZERS``.
    seed : int
        Seed passed to the optimizer.
    path : Path
        Where the result file is written.
    """

    task: Task
    spec: ScenarioSpec
    optimizer: str
    seed: int
    path: Path


def get_bench(scenario: str) -> BenchmarkSet:
    """Return this process's ``BenchmarkSet`` for ``scenario``, creating it once.

    Parameters
    ----------
    scenario : str
        YAHPO scenario name, e.g. ``"lcbench"``.

    Returns
    -------
    BenchmarkSet
        Cached benchmark; ``Evaluator`` sets the instance per job.
    """
    if scenario not in _BENCHES:
        _BENCHES[scenario] = make_bench(scenario=scenario, multithread=False)
    return _BENCHES[scenario]


def run_job(job: Job) -> Path:
    """Run one optimizer on one task with one seed and write the result.

    Parameters
    ----------
    job : Job
        The run to execute.

    Returns
    -------
    Path
        Path of the written result file.
    """
    optimizer = OPTIMIZERS[job.optimizer]()
    evaluator = Evaluator(get_bench(job.task.scenario), job.task, job.spec,
                          cost_scale=getattr(optimizer, "cost_scale", 1.0))
    start = time.perf_counter()
    optimizer.optimize(evaluator, job.seed)
    wall_time = time.perf_counter() - start
    meta = build_meta(job.task, job.spec, job.optimizer, job.seed, evaluator,
                      wall_time_s=wall_time, optimizer_settings=optimizer.settings)
    write_result(job.path, meta, evaluator.archive)
    return job.path


def run_serial(jobs: list[Job]) -> list[tuple[Job, BaseException]]:
    """Run jobs one after another in this process.

    Parameters
    ----------
    jobs : list of Job
        Jobs to run, in order.

    Returns
    -------
    list of (Job, BaseException)
        Jobs that raised, with their exceptions.
    """
    failures: list[tuple[Job, BaseException]] = []
    with tqdm(total=len(jobs), unit="job", dynamic_ncols=True, disable=None) as bar:
        for job in jobs:
            bar.set_postfix_str(describe(job), refresh=False)
            try:
                run_job(job)
            except Exception as err:
                failures.append((job, err))
                tqdm.write(f"FAILED {describe(job)}: {err!r}")
                tqdm.write(traceback.format_exc())
            bar.update()
    return failures


def describe(job: Job) -> str:
    """Return a short label for a job, e.g. ``lcbench/126029 smac-FF seed=3``."""
    return f"{job.task.scenario}/{job.task.instance} {job.optimizer} seed={job.seed}"


def plan_jobs(
    suite: Suite,
    optimizers: Sequence[str],
    seeds: Sequence[int],
    out_path: Path,
    resume: bool,
) -> tuple[list[Job], int]:
    """List all jobs in the suite, leaving out results that already exist.

    Parameters
    ----------
    suite : Suite
        Resolved suite (scenarios and tasks).
    optimizers : sequence of str
        Optimizer keys into ``OPTIMIZERS``.
    seeds : sequence of int
        Seeds to run for every (task, optimizer) pair.
    out_path : Path
        Root directory for result files.
    resume : bool
        If ``True``, skip jobs whose result file already exists.

    Returns
    -------
    jobs : list of Job
        Jobs still to run, in suite order.
    skipped : int
        Number of jobs skipped because their result file exists.
    """
    jobs: list[Job] = []
    skipped = 0
    for name, spec in suite.scenarios.items():
        for task in (t for t in suite.tasks if t.scenario == name):
            for opt in optimizers:
                for seed in seeds:
                    path = result_path(out_path, task, opt, seed)
                    if resume and path.exists():
                        skipped += 1
                        continue
                    jobs.append(Job(task, spec, opt, seed, path))
    return jobs, skipped

def run_parallel(jobs: list[Job], workers: int) -> list[tuple[Job, BaseException]]:
    """Run jobs in a pool of spawned worker processes.

    Each worker is limited to one thread per numerical library, so ``workers``
    processes use about ``workers`` cores. Results are written by the workers
    themselves; jobs complete in arbitrary order.

    Parameters
    ----------
    jobs : list of Job
        Jobs to run.
    workers : int
        Number of worker processes (at least 2).

    Returns
    -------
    list of (Job, BaseException)
        Jobs that raised, with their exceptions.
    """
    # Set before the pool starts: spawned workers inherit the environment and
    # read these when they import numpy/onnxruntime. Does not affect this process.
    for var in THREAD_VARS:
        os.environ.setdefault(var, "1")

    failures: list[tuple[Job, BaseException]] = []
    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
    try:
        futures: dict[Future[Path], Job] = {pool.submit(run_job, job): job for job in jobs}
        with tqdm(total=len(jobs), unit="job", dynamic_ncols=True, disable=None) as bar:
            for fut in as_completed(futures):
                job = futures[fut]
                err = fut.exception()
                if err is not None:
                    failures.append((job, err))
                    tqdm.write(f"FAILED {describe(job)}: {err!r}")
                    tqdm.write("".join(traceback.format_exception(err)))
                bar.set_postfix_str(describe(job), refresh=False)
                bar.update()
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return failures
