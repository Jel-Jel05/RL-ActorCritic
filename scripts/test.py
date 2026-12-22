"""
Load a trained agent, run 100 test episodes, record each episode duration,
and save the duration plot to results/.
"""

import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")  # save plots to files (no window needed, works on Colab)
import matplotlib.pyplot as plt
import numpy as np
import wandb

from configs.config import (ALGO_CFGS, HIDDEN_SIZE, SEED, N_TEST_EPISODES,
                            RESULTS_DIR, WANDB_PROJECT)
from src.envs import make_env, get_env_dims
from src.utils import get_device
from scripts.train import AGENTS
from scripts.sweep import paths


def load_agent(algo, env_id, gamma, lr, model_path, device):
    env = make_env(env_id)
    obs_dim, n_actions = get_env_dims(env)
    env.close()
    agent = AGENTS[algo](obs_dim, n_actions, gamma, lr, ALGO_CFGS[algo], device, HIDDEN_SIZE)
    agent.load(model_path)
    return agent


def run_tests(agent, env_id, n_episodes=N_TEST_EPISODES, seed=SEED):
    """Play n episodes greedily. Returns steps, return and seconds per episode."""
    env = make_env(env_id, seed=seed)
    lengths, returns, seconds = [], [], []
    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + 1000 + i)  # new start each episode, not seen in training
        done, ep_len, ep_ret = False, 0, 0.0
        start = time.time()
        while not done:
            action, _, _ = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_len += 1
            ep_ret += reward
        lengths.append(ep_len)
        returns.append(ep_ret)
        seconds.append(time.time() - start)
    env.close()
    return np.array(lengths), np.array(returns), np.array(seconds)


def plot_durations(lengths, title, path):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(lengths) + 1), lengths, marker=".", label="episode duration")
    plt.axhline(lengths.mean(), color="red", linestyle="--",
                label=f"mean = {lengths.mean():.1f} ± {lengths.std():.1f}")
    plt.xlabel("Test episode")
    plt.ylabel("Duration (steps)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_env_comparison(env_id, results, path):
    """All algos on one env in one figure -> easy to compare stability."""
    plt.figure(figsize=(8, 4))
    for algo, lengths in results.items():
        plt.plot(range(1, len(lengths) + 1), lengths, marker=".", label=algo)
    plt.xlabel("Test episode")
    plt.ylabel("Duration (steps)")
    plt.title(f"{env_id} - test episode duration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main(algos, envs, use_wandb, alpha=None):
    with open(paths(alpha)[1]) as f:
        best = json.load(f)
    # alpha runs get their own output files so they don't replace the main results
    suffix = "" if alpha is None else f"_a{alpha}"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = get_device()
    summary, by_env = [], {}
    raw = []

    for key, r in best.items():
        algo, env_id = r["algo"], r["env"]
        if (algos and algo not in algos) or (envs and env_id not in envs):
            continue
        if algo not in AGENTS:
            print(f"skip {key}: {algo} not implemented yet")
            continue

        agent = load_agent(algo, env_id, float(r["gamma"]), float(r["lr"]),
                           r["model_path"], device)
        lengths, returns, seconds = run_tests(agent, env_id)
        raw += [{"algo": algo, "env": env_id, "episode": i + 1, "duration": int(l)}
                for i, l in enumerate(lengths)]

        plot_path = os.path.join(RESULTS_DIR, f"test_{algo}_{env_id}{suffix}.png")
        plot_durations(lengths, f"{algo} on {env_id} (γ={r['gamma']}, lr={r['lr']})", plot_path)
        by_env.setdefault(env_id, {})[algo] = lengths

        row = {"algo": algo, "env": env_id, "gamma": r["gamma"], "lr": r["lr"],
               "mean_duration": lengths.mean(), "std_duration": lengths.std(),
               "min_duration": lengths.min(), "max_duration": lengths.max(),
               "mean_return": returns.mean(), "mean_seconds": seconds.mean()}
        summary.append(row)
        print(f"{algo:4s} {env_id:15s} duration {lengths.mean():6.1f} ± {lengths.std():5.1f}"
              f"  return {returns.mean():7.1f}")

        if use_wandb:
            run = wandb.init(project=WANDB_PROJECT, name=f"test_{algo}_{env_id}{suffix}",
                             group="test", config=row, job_type="test")
            for i, (l, ret) in enumerate(zip(lengths, returns), 1):
                wandb.log({"test/duration": l, "test/return": ret, "test/episode": i})
            wandb.log({"test/duration_plot": wandb.Image(plot_path)})
            run.finish()

    for env_id, results in by_env.items():
        plot_env_comparison(env_id, results, os.path.join(RESULTS_DIR, f"test_compare_{env_id}{suffix}.png"))

    with open(os.path.join(RESULTS_DIR, f"test_results{suffix}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    with open(os.path.join(RESULTS_DIR, f"test_durations{suffix}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["algo", "env", "episode", "duration"])
        writer.writeheader()
        writer.writerows(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=None)
    p.add_argument("--envs", nargs="+", default=None)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--alpha", type=float, default=None,
                   help="test that alpha's sweep (best_params_a<alpha>.json); outputs get an _a<alpha> suffix")
    a = p.parse_args()
    main(a.algos, a.envs, use_wandb=not a.no_wandb, alpha=a.alpha)