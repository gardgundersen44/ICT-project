import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

root = Path("results/lcbench/126029")
for opt_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    runs = [json.loads(f.read_text()) for f in opt_dir.glob("seed_*.json")]
    calls, left, bests, low_best, schedules = [], [], [], 0, set()
    for run in runs:
        arch, budget = run["archive"], run["meta"]["budget"]
        fid = [e["fidelity"] for e in arch]
        vals = [e["values"][0] for e in arch]
        z_top = max(fid)
        best = max(vals)
        best_top = max(v for v, z in zip(vals, fid) if z == z_top)
        calls.append(len(arch))
        left.append(budget - arch[-1]["spent"])
        bests.append(best)
        low_best += best != best_top
        schedules.add(tuple(sorted(Counter(fid).items())))
    sched = dict(next(iter(schedules))) if len(schedules) == 1 else f"{len(schedules)} different"
    print(f"{opt_dir.name:<11} seeds {len(runs):>2} | calls {min(calls)}–{max(calls)} "
          f"| max left {max(left):.4f} | best {mean(bests):.2f} ± {stdev(bests):.2f} "
          f"| best<52 in {low_best} runs | schedule {sched}")