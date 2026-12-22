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

FIELDS = ["algo", "env", "gamma", "lr", "score", "train_time", "model_path"]


def paths(alpha):
    """Separate result files per alpha so SAC alpha sweeps don't overwrite each other."""
    suffix = "" if alpha is None else f"_a{alpha}"
    return (os.path.join(RESULTS_DIR, f"sweep_results{suffix}.csv"),
            os.path.join(RESULTS_DIR, f"best_params{suffix}.json"))


CSV_PATH, BEST_PATH = paths(None)  # default alpha -> used by scripts/test.py


def load_done(path=CSV_PATH):
    """Read runs already finished -> lets us resume if Colab disconnects."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_row(row, path=CSV_PATH):
    """Append one run to the CSV right after it finishes."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_best(rows, path=BEST_PATH):
    """For each algo+env keep the (gamma, lr) with the highest score."""
    best = {}
    for r in rows:
        key = f"{r['algo']}_{r['env']}"
        if key not in best or float(r["score"]) > float(best[key]["score"]):
            best[key] = r
    # entries picked by the SAC alpha study (scripts/alpha_sweep.py) carry an "alpha"
    # field: keep them, the gamma x lr grid must not replace the chosen SAC model
    if os.path.exists(path):
        with open(path) as f:
            best.update({k: v for k, v in json.load(f).items() if "alpha" in v})
    with open(path, "w") as f:
        json.dump(best, f, indent=2)
    return best


def sweep(algos, envs, steps=None, use_wandb=True, alpha=None):
    if alpha is not None:
        # alpha only exists in SAC: A2C/PPO runs would ignore it and overwrite their models
        skipped = [a for a in algos if a != "SAC"]
        if skipped:
            print(f"--alpha is SAC-only: skipping {', '.join(skipped)}")
        algos = [a for a in algos if a == "SAC"]

    csv_path, best_path = paths(alpha)
    rows = load_done(csv_path)
    done = {(r["algo"], r["env"], float(r["gamma"]), float(r["lr"])) for r in rows}

    grid = list(product(algos, envs, GAMMAS, LRS))
    print(f"Total runs: {len(grid)}  (already done: {len(done)})")

    for algo, env_id, gamma, lr in grid:
        if (algo, env_id, gamma, lr) in done:
            continue  # skip finished runs
        res = train(algo, env_id, gamma, lr, total_steps=steps, use_wandb=use_wandb, alpha=alpha)
        row = {"algo": algo, "env": env_id, "gamma": gamma, "lr": lr,
               "score": res["score"], "train_time": res["train_time"],
               "model_path": res["model_path"]}
        save_row(row, csv_path)
        rows.append(row)

    best = save_best(rows, best_path)
    print("\nBest per algo/env:")
    for key, r in best.items():
        print(f"  {key}: gamma={r['gamma']} lr={r['lr']} score={float(r['score']):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    p.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    p.add_argument("--steps", type=int, default=None, help="shorter runs for tuning")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--alpha", type=float, default=None,
                   help="SAC entropy weight; results go to sweep_results_a<alpha>.csv")
    a = p.parse_args()
    sweep(a.algos, a.envs, a.steps, use_wandb=not a.no_wandb, alpha=a.alpha)