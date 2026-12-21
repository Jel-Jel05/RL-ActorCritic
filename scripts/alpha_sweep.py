"""
SAC entropy-weight (alpha) study: for one env, fix gamma and lr and train SAC once per alpha.

Writes:
- results/alpha_sweep.csv          one row per (env, gamma, lr, alpha) run (lets us resume)
- results/best_params_a<alpha>.json the run of each alpha per env -> scripts.test --alpha
- results/best_params.json         SAC_<env> = the best alpha's run, so the main test,
                                    plots and videos use it next to A2C / PPO
"""

import argparse
import csv
import json
import os

from configs.config import ENVS, RESULTS_DIR
from scripts.train import train
from scripts.sweep import BEST_PATH, paths

CSV_PATH = os.path.join(RESULTS_DIR, "alpha_sweep.csv")
FIELDS = ["algo", "env", "gamma", "lr", "alpha", "score", "train_time", "model_path"]


def load_rows():
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline="") as f:
        return list(csv.DictReader(f))


def save_row(row):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def run_key(r):
    return r["env"], float(r["gamma"]), float(r["lr"]), float(r["alpha"])


def update_best_files(rows):
    """Per env, only the runs of its latest (gamma, lr) count (in case it was changed)."""
    latest = {r["env"]: (float(r["gamma"]), float(r["lr"])) for r in rows}
    rows = [r for r in rows if (float(r["gamma"]), float(r["lr"])) == latest[r["env"]]]

    # one file per alpha: {SAC_<env>: run}
    by_alpha = {}
    for r in rows:
        by_alpha.setdefault(float(r["alpha"]), {})[f"SAC_{r['env']}"] = r
    for alpha, best in by_alpha.items():
        with open(paths(alpha)[1], "w") as f:
            json.dump(best, f, indent=2)

    # best alpha per env -> the SAC entry of the main best_params.json
    chosen = {}
    for r in rows:
        key = f"SAC_{r['env']}"
        if key not in chosen or float(r["score"]) > float(chosen[key]["score"]):
            chosen[key] = r
    main = {}
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH) as f:
            main = json.load(f)
    main.update(chosen)
    with open(BEST_PATH, "w") as f:
        json.dump(main, f, indent=2)
    return chosen


def alpha_sweep(env_id, gamma, lr, alphas, steps=None, use_wandb=True):
    rows = load_rows()
    done = {run_key(r) for r in rows}
    todo = [a for a in alphas if (env_id, gamma, lr, float(a)) not in done]
    print(f"SAC {env_id} gamma={gamma} lr={lr}: alphas {alphas}  (to run: {len(todo)})")

    for alpha in todo:
        res = train("SAC", env_id, gamma, lr, total_steps=steps, use_wandb=use_wandb, alpha=alpha)
        row = {"algo": "SAC", "env": env_id, "gamma": gamma, "lr": lr, "alpha": alpha,
               "score": res["score"], "train_time": res["train_time"],
               "model_path": res["model_path"]}
        save_row(row)
        rows.append(row)

    # re-read the CSV: other alpha_sweep processes running in parallel may have added rows
    chosen = update_best_files(load_rows())
    print("\nScore per alpha:")
    for r in rows:
        if r["env"] == env_id and (float(r["gamma"]), float(r["lr"])) == (gamma, lr):
            print(f"  alpha={float(r['alpha']):<5g} score={float(r['score']):.1f}")
    best = chosen[f"SAC_{env_id}"]
    print(f"Best: alpha={best['alpha']} -> SAC_{env_id} in {BEST_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENVS), required=True)
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--alphas", type=float, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=None, help="override total_steps")
    p.add_argument("--no_wandb", action="store_true")
    a = p.parse_args()
    alpha_sweep(a.env, a.gamma, a.lr, a.alphas, a.steps, use_wandb=not a.no_wandb)
