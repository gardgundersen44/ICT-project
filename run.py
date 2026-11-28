# Utility packages.
import sys
import shutil
import argparse

# Core packages.
from yahpo_gym import local_config
from src.suite import resolve_suite, Suite
from src.errors import SuiteError
from src.setup_cli import parse_args
from src.parallel import plan_jobs, run_serial, run_parallel


# Run the pipeline.
def run() -> None:
    args = parse_args()
    
    # Initialization for YAHPO Gym.
    local_config.init_config()
    local_config.set_data_path(args.data_path)
    
    try:
        suite = resolve_suite(args)
    except SuiteError as err:
        print(f"strata: error: {err}", file=sys.stderr)
        sys.exit(1)

    run_suite(suite, args)

def run_suite(suite: Suite, args: argparse.Namespace) -> None:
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
        print(f"strata: {len(failures)}/{len(jobs)} job(s) failed; "
              "fix and rerun with --resume.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    run()