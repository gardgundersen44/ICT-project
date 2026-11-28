"""Summarize per-job wall time by optimizer from result meta."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

times: dict[str, list[float]] = defaultdict(list)
for path in Path(sys.argv[1]).rglob("*.json"):
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    if "wall_time_s" in meta:
        times[meta["optimizer"]].append(meta["wall_time_s"])

total = sum(sum(t) for t in times.values())
for opt, t in sorted(times.items(), key=lambda kv: -sum(kv[1])):
    print(f"{opt:12s} n={len(t):3d}  mean={mean(t):7.1f}s  "
          f"max={max(t):7.1f}s  share={sum(t) / total:5.1%}")
print(f"total CPU time: {total / 3600:.2f} h")