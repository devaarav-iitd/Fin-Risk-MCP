"""Generate the synthetic market + benchmark scenarios.

    python scripts/generate_scenarios.py --n 1200 --seed 42 --out data
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finrisk.scenarios import generate_scenarios, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="data")
a = ap.parse_args()

u, sc = generate_scenarios(a.n, a.seed)
save(u, sc, a.out)
print(f"{len(sc)} scenarios -> {a.out}/scenarios.jsonl")
print("tasks:", dict(Counter(s["task"] for s in sc)))
print("styles:", dict(Counter(s["portfolio"]["style"] for s in sc)))
print("stress kinds:", dict(Counter(s["params"].get("kind") for s in sc if s["task"] == "stress")))
