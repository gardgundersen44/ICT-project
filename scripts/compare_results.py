"""Compare result archives in two result directories, matched by relative path."""
import json
import sys
from pathlib import Path


def load_archive(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)["archive"]


def main(new_dir: Path, ref_dir: Path) -> int:
    new_files = sorted(new_dir.rglob("*.json"))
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


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))