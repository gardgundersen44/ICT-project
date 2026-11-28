import json
from pathlib import Path

root = Path("results/lcbench/126029")
for opt, seed in [("smac-FF", 3), ("smac-FF", 6), ("smac-FF", 7),
                  ("smac-HB", 5), ("smac-HB", 8), ("smac-FF", 0)]:
    arch = json.loads((root / opt / f"seed_{seed}.json").read_text())["archive"]
    best = max(arch, key=lambda e: e["values"][0])
    cfg = {k: round(v, 5) if isinstance(v, float) else v for k, v in best["config"].items()}
    print(f"{opt:<8} seed {seed}: {best['values'][0]:.2f} at epoch {best['fidelity']}  {cfg}")