"""
Extra experiment, outside the assignment's gamma grid: does gamma = 0.99 (the usual
published value) close the gap to published results?

Only gamma changes: lr (and SAC's alpha) are the ones in results/best_params.json.
Each run writes its own file in results/extra_gamma/, so runs can go in parallel and
the main results are never touched.
"""

import argparse
import json
import os
from glob import glob

import pandas as pd

from configs.config import ALGOS, ENVS, N_TEST_EPISODES, RESULTS_DIR, WANDB_PROJECT
from scripts.alpha_sweep import CSV_PATH as ALPHA_CSV
from scripts.sweep import BEST_PATH, CSV_PATH as SWEEP_CSV
from scripts.train import train
from src.utils import get_device

GAMMA = 0.99
BASE_GAMMA = 0.9  # closest value in the assignment grid
OUT_DIR = os.path.join(RESULTS_DIR, "extra_gamma")


def run(algo, env_id, steps=None, use_wandb=True, n_episodes=N_TEST_EPISODES):
    # imported here: scripts.test switches matplotlib to "Agg", which would stop
    # figures from showing in a notebook that only imports summary()
    from scripts.test import load_agent, run_tests

    out = os.path.join(OUT_DIR, f"{algo}_{env_id}.json")
    if os.path.exists(out):
        print(f"RESULT {algo} {env_id}: already done, skipped")
        return

    with open(BEST_PATH) as f:
        best = json.load(f)[f"{algo}_{env_id}"]
    lr = float(best["lr"])
    alpha = float(best["alpha"]) if algo == "SAC" else None

    res = train(algo, env_id, GAMMA, lr, total_steps=steps, use_wandb=use_wandb, alpha=alpha)
    agent = load_agent(algo, env_id, GAMMA, lr, res["model_path"], get_device())
    lengths, returns, _ = run_tests(agent, env_id, n_episodes)

    row = {"algo": algo, "env": env_id, "gamma": GAMMA, "lr": lr, "alpha": alpha,
           "score": res["score"], "test_return": float(returns.mean()),
           "test_std": float(returns.std()), "train_time": res["train_time"],
           "model_path": res["model_path"]}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "w") as f:
        json.dump(row, f, indent=2)
    print(f"RESULT {algo} {env_id}: train score {row['score']:.1f}, "
          f"test return {row['test_return']:.1f} +/- {row['test_std']:.1f}")


def test_all(n_episodes=N_TEST_EPISODES, use_wandb=True):
    """Test every trained gamma = 0.99 model: duration figures + CSVs in OUT_DIR,
    and one W&B run per model (same metrics as scripts.test, own group)."""
    import wandb

    from scripts.test import load_agent, plot_durations, plot_env_comparison, run_tests

    paths = sorted(glob(os.path.join(OUT_DIR, "*.json")))
    if not paths:
        raise SystemExit(f"no trained models listed in {OUT_DIR}: run the training cell first")

    results, raw, by_env = [], [], {}
    for path in paths:
        with open(path) as f:
            r = json.load(f)
        algo, env_id = r["algo"], r["env"]
        agent = load_agent(algo, env_id, r["gamma"], r["lr"], r["model_path"], get_device())
        lengths, returns, _ = run_tests(agent, env_id, n_episodes)

        plot_path = os.path.join(OUT_DIR, f"test_{algo}_{env_id}.png")
        plot_durations(lengths, f"{algo} on {env_id} (γ={r['gamma']}, lr={r['lr']:g})", plot_path)
        by_env.setdefault(env_id, {})[algo] = lengths
        raw += [{"algo": algo, "env": env_id, "episode": i + 1, "duration": int(n)}
                for i, n in enumerate(lengths)]
        row = {"algo": algo, "env": env_id, "gamma": r["gamma"], "lr": r["lr"],
               "alpha": r["alpha"], "mean_duration": lengths.mean(),
               "std_duration": lengths.std(), "min_duration": lengths.min(),
               "max_duration": lengths.max(), "mean_return": returns.mean()}
        results.append(row)
        print(f"{algo:4s} {env_id:12s} duration {lengths.mean():6.1f} +/- {lengths.std():5.1f}"
              f"  return {returns.mean():7.1f}")

        if use_wandb:
            with wandb.init(project=WANDB_PROJECT, name=f"test_{algo}_{env_id}_g{r['gamma']}",
                            group=f"test_g{GAMMA}", job_type="test", config=row) as wb:
                for i, (n, ret) in enumerate(zip(lengths, returns), 1):
                    wb.log({"test/duration": n, "test/return": ret, "test/episode": i})
                wb.log({"test/duration_plot": wandb.Image(plot_path)})

    for env_id, durations in by_env.items():
        plot_env_comparison(env_id, durations, os.path.join(OUT_DIR, f"test_compare_{env_id}.png"))
    pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "test_results.csv"), index=False)
    pd.DataFrame(raw).to_csv(os.path.join(OUT_DIR, "test_durations.csv"), index=False)


def summary():
    """One row per finished run, next to the matching results from the main experiments."""
    rows = []
    for path in sorted(glob(os.path.join(OUT_DIR, "*.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    if not rows:
        return pd.DataFrame()

    sweep = pd.read_csv(SWEEP_CSV)
    alphas = pd.read_csv(ALPHA_CSV)
    tests = pd.read_csv(os.path.join(RESULTS_DIR, "test_results.csv"))

    table = []
    for r in rows:
        # same algo, env, lr (and alpha), but gamma = 0.9 -> only gamma differs
        base = alphas if r["algo"] == "SAC" else sweep
        m = base[(base.algo == r["algo"]) & (base.env == r["env"])
                 & (base.gamma == BASE_GAMMA) & (base.lr == r["lr"])]
        if r["algo"] == "SAC":
            m = m[m.alpha == r["alpha"]]
        t = tests[(tests.algo == r["algo"]) & (tests.env == r["env"])]
        table.append({
            "env": r["env"], "algo": r["algo"], "lr": f"{r['lr']:g}",  # text: survives .round()
            "alpha": "-" if r["alpha"] is None else f"{r['alpha']:g}",
            f"train g={BASE_GAMMA}": m.score.iloc[-1] if len(m) else float("nan"),
            f"train g={GAMMA}": r["score"],
            "test, best of main grid": t.mean_return.iloc[-1] if len(t) else float("nan"),
            f"test g={GAMMA}": r["test_return"], f"test std g={GAMMA}": r["test_std"],
        })
    return pd.DataFrame(table).sort_values(["env", "algo"]).reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS)
    p.add_argument("--env", choices=list(ENVS))
    p.add_argument("--steps", type=int, default=None, help="override total_steps")
    p.add_argument("--episodes", type=int, default=N_TEST_EPISODES, help="test episodes")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--test", action="store_true", help="only test the trained models")
    a = p.parse_args()
    if a.test:
        test_all(a.episodes, use_wandb=not a.no_wandb)
        raise SystemExit
    if not (a.algo and a.env):
        p.error("--algo and --env are required (or use --test)")
    run(a.algo, a.env, a.steps, use_wandb=not a.no_wandb, n_episodes=a.episodes)
