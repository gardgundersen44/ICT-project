"""Compare the archives of two result folders, file by file.

Used to check that a code change does not change results, e.g. serial
against parallel execution. Files are matched by their path relative to
each folder. Only archives are compared, so meta fields such as wall time
may differ.

Usage
-----
    uv run python -m scripts.compare_results results/check results/final_so

Exit code 0 if every result file in the first folder has an identical
archive in the second, 1 otherwise.
"""

import argparse
import json
import sys
from pathlib import Path


def load_archive(path: Path) -> list[dict]:
    """The archive of one result file."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)["archive"]


def compare(new_dir: Path, ref_dir: Path) -> int:
    """Compare every result file in ``new_dir`` with its counterpart in ``ref_dir``.

    Parameters
    ----------
    new_dir : Path
        Folder to check.
    ref_dir : Path
        Reference folder.

    Returns
    -------
    int
        0 if all archives are identical, 1 if a file differs, is missing
        from the reference, or ``new_dir`` has no result files.
    """
    new_files = sorted(new_dir.rglob("seed_*.json"))
    if not new_files:
        print(f"no result files in {new_dir}")
        return 1

    bad = 0
    for new in new_files:
        rel = new.relative_to(new_dir)
        ref = ref_dir / rel
        if not ref.exists():
            print(f"MISSING in reference: {rel}")
            bad += 1
        elif load_archive(new) != load_archive(ref):
            print(f"DIFFERS: {rel}")
            bad += 1
        else:
            print(f"same:    {rel}")

    print(f"{len(new_files) - bad}/{len(new_files)} identical")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("new_dir", type=Path, help="folder to check")
    parser.add_argument("ref_dir", type=Path, help="reference folder")
    args = parser.parse_args(argv)
    sys.exit(compare(args.new_dir, args.ref_dir))


if __name__ == "__main__":
    main()
