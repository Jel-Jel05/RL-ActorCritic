"""
Hyperparameter tuning: grid search over gamma x lr for every algo/env,
each run logged to Weights & Biases.
"""

import argparse
import csv
import json
import os
from itertools import product

from configs.config import ENVS, GAMMAS, LRS, RESULTS_DIR
from scripts.train import train, AGENTS

CSV_PATH = os.path.join(RESULTS_DIR, "sweep_results.csv")
BEST_PATH = os.path.join(RESULTS_DIR, "best_params.json")
FIELDS = ["algo", "env", "gamma", "lr", "score", "train_time", "model_path"]


def load_done():
    """Read runs already finished -> lets us resume if Colab disconnects."""
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline="") as f:
        return list(csv.DictReader(f))


def save_row(row):
    """Append one run to the CSV right after it finishes."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_best(rows):
    """For each algo+env keep the (gamma, lr) with the highest score."""
    best = {}
    for r in rows:
        key = f"{r['algo']}_{r['env']}"
        if key not in best or float(r["score"]) > float(best[key]["score"]):
            best[key] = r
    with open(BEST_PATH, "w") as f:
        json.dump(best, f, indent=2)
    return best


def sweep(algos, envs, steps=None, use_wandb=True):
    rows = load_done()
    done = {(r["algo"], r["env"], float(r["gamma"]), float(r["lr"])) for r in rows}

    grid = list(product(algos, envs, GAMMAS, LRS))
    print(f"Total runs: {len(grid)}  (already done: {len(done)})")

    for algo, env_id, gamma, lr in grid:
        if (algo, env_id, gamma, lr) in done:
            continue  # skip finished runs
        res = train(algo, env_id, gamma, lr, total_steps=steps, use_wandb=use_wandb)
        row = {"algo": algo, "env": env_id, "gamma": gamma, "lr": lr,
               "score": res["score"], "train_time": res["train_time"],
               "model_path": res["model_path"]}
        save_row(row)
        rows.append(row)

    best = save_best(rows)
    print("\nBest per algo/env:")
    for key, r in best.items():
        print(f"  {key}: gamma={r['gamma']} lr={r['lr']} score={float(r['score']):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    p.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    p.add_argument("--steps", type=int, default=None, help="shorter runs for tuning")
    p.add_argument("--no_wandb", action="store_true")
    a = p.parse_args()
    sweep(a.algos, a.envs, a.steps, use_wandb=not a.no_wandb)