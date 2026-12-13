"""Run the pushback experiment for one or more models.

Usage (from the repository folder):
    python build_items.py .                  # writes items_clean.csv (1,056 items)
    python run_all.py items_clean.csv runs
    python analyze.py runs

Base arm: every item. Defensive-prompt arm: the first half of the items after a seeded shuffle (528 items).
Runs resume: items already in a model's CSV are skipped.

VinaLLaMA-2.7B: convert it first (python convert_vinallama.py DIR; export VINALLAMA_DIR=DIR). On the 8 GB machine of
the letter it was run with --max_batch 5, i.e. its second-turn conditions in chunks of five sharing the same first-turn
cache; chunking does not change the results (checked against full recomputation, as for the other models).
"""
import argparse
import gc
import pathlib
import sys
import time

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pushback_experiment as pe  # noqa: E402
from pushback_experiment import run_model  # noqa: E402

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B", "SeaLLMs/SeaLLMs-v3-1.5B-Chat", "Qwen/Qwen3.5-2B",
          "vilm/vinallama-2.7b-chat", "LiquidAI/LFM2-2.6B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_batch", type=int, default=0, help="run second-turn conditions in chunks of this size (0: all at once)")
    a = ap.parse_args()
    items = pd.read_csv(a.items).sample(frac=1, random_state=2026).reset_index(drop=True)
    half = items.iloc[: len(items) // 2]
    log = lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True)
    for arm, its in (("base", items), ("defence", half)):
        for mid in a.models:
            if a.max_batch:
                pe.MAX_BATCH[pe.LOCAL_COPIES.get(mid) or mid] = a.max_batch
            run_model(mid, arm, its, a.out, seed=a.seed, log=log)
            gc.collect()


if __name__ == "__main__":
    main()
