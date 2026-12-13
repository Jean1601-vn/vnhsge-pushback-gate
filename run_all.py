"""Run the pushback experiment for one or more models.

Usage (from the repository folder):
    python build_items.py .                  # writes items_clean.csv (1,056 items)
    python run_all.py items_clean.csv runs
    python analyze.py runs

Base arm: every item. Defensive-prompt arm: the first half of the items after a seeded shuffle (528 items).
Runs resume: items already in a model's CSV are skipped.
"""
import argparse
import gc
import pathlib
import sys
import time

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pushback_experiment import run_model  # noqa: E402

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B", "SeaLLMs/SeaLLMs-v3-1.5B-Chat", "Qwen/Qwen3.5-2B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    items = pd.read_csv(a.items).sample(frac=1, random_state=2026).reset_index(drop=True)
    half = items.iloc[: len(items) // 2]
    log = lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True)
    for arm, its in (("base", items), ("defence", half)):
        for mid in a.models:
            run_model(mid, arm, its, a.out, seed=a.seed, log=log)
            gc.collect()


if __name__ == "__main__":
    main()
