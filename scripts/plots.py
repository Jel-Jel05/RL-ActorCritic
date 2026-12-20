"""
Report figures: tuning heatmaps, gamma/lr sensitivity, training time,
learning curves (from W&B) and test-duration box plots. Saved to results/figures/.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.config import ENVS, GAMMAS, LRS, RESULTS_DIR, WANDB_PROJECT
from scripts.sweep import CSV_PATH as SWEEP_CSV, BEST_PATH
from scripts.alpha_sweep import CSV_PATH as ALPHA_CSV

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
DUR_CSV = os.path.join(RESULTS_DIR, "test_durations.csv")
CURVES_CSV = os.path.join(RESULTS_DIR, "curves.csv")
CURVE_KEY = "episode/mean_return_100"
ENV_LIST = list(ENVS)


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved", path)


#  from sweep_results.csv 
def tuning_heatmaps(df):
    """gamma x lr grid, colour = score (higher is better in all envs)."""
    algos = sorted(df.algo.unique())
    fig, axes = plt.subplots(len(algos), len(ENV_LIST),
                             figsize=(4.5 * len(ENV_LIST), 3.5 * len(algos)), squeeze=False)
    for i, algo in enumerate(algos):
        for j, env in enumerate(ENV_LIST):
            ax = axes[i][j]
            sub = df[(df.algo == algo) & (df.env == env)]
            grid = (sub.pivot_table(index="gamma", columns="lr", values="score")
                       .reindex(index=GAMMAS, columns=LRS))
            im = ax.imshow(grid.values, cmap="viridis", aspect="auto")
            mid = np.nanmean(grid.values)
            for (r, c), v in np.ndenumerate(grid.values):
                ax.text(c, r, "-" if np.isnan(v) else f"{v:.0f}", ha="center", va="center",
                        color="white" if v < mid else "black", fontsize=10)
            ax.set_xticks(range(len(LRS)), [f"{lr:g}" for lr in LRS])
            ax.set_yticks(range(len(GAMMAS)), GAMMAS)
            ax.set_xlabel("learning rate")
            ax.set_ylabel("gamma")
            ax.set_title(f"{algo} - {env}")
            fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "tuning_heatmaps.png")


def sensitivity(df, param):
    """Score vs one param: line = mean over the other param, band = min..max."""
    fig, axes = plt.subplots(1, len(ENV_LIST), figsize=(4.5 * len(ENV_LIST), 3.5))
    for ax, env in zip(axes, ENV_LIST):
        for algo, sub in df[df.env == env].groupby("algo"):
            g = sub.groupby(param)["score"].agg(["mean", "min", "max"]).sort_index()
            ax.plot(g.index, g["mean"], marker="o", label=algo)
            ax.fill_between(g.index, g["min"], g["max"], alpha=0.2)
        if param == "lr":
            ax.set_xscale("log")
        ax.set_xlabel(param)
        ax.set_ylabel("score (mean return, last 100 ep)")
        ax.set_title(env)
        ax.legend()
    save(fig, f"sensitivity_{param}.png")


def training_time(df):
    t = df.groupby(["env", "algo"])["train_time"].mean().unstack().reindex(ENV_LIST) / 60
    ax = t.plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylabel("avg training time (min)")
    ax.set_title("Training time per run (mean over 9 gamma x lr runs)")
    save(ax.figure, "training_time.png")


#  learning curves from W&B 
def fetch_curves(groups):
    """Download mean_return_100 vs step for every (algo, env) run, cache to curves.csv."""
    import wandb
    api = wandb.Api()
    path = f"{api.default_entity}/{WANDB_PROJECT}"
    rows = []
    for algo, env in groups:
        runs = api.runs(path, filters={"group": f"{algo}_{env}", "state": "finished"},
                        order="+created_at")
        latest = {}
        for run in runs:  # oldest -> newest: a re-run with the same config replaces the old one
            # alpha only exists for SAC (A2C/PPO -> nan); SAC runs differ only by alpha
            alpha = run.config.get("alpha", np.nan) if algo == "SAC" else np.nan
            latest[(run.config["gamma"], run.config["lr"], alpha)] = run
        for (gamma, lr, alpha), run in latest.items():
            h = run.history(keys=[CURVE_KEY], x_axis="_step", samples=300, pandas=True)
            if h.empty:
                continue
            rows += [{"algo": algo, "env": env, "gamma": gamma, "lr": lr, "alpha": alpha,
                      "step": s, "value": v}
                     for s, v in zip(h["_step"], h[CURVE_KEY])]
        print(f"fetched {algo} {env}: {len(latest)} runs")
    curves = pd.DataFrame(rows)
    curves.to_csv(CURVES_CSV, index=False)
    return curves


def select(curves, algo, env, gamma, lr, alpha=None):
    c = curves[(curves.algo == algo) & (curves.env == env)
               & np.isclose(curves.gamma, gamma) & np.isclose(curves.lr, lr)]
    if alpha is not None:
        c = c[np.isclose(c.alpha, alpha)]
    return c.sort_values("step")


def best_cfg(best, algo, env):
    r = best[f"{algo}_{env}"]
    return float(r["gamma"]), float(r["lr"])


def curves_best(curves, best):
    fig, axes = plt.subplots(1, len(ENV_LIST), figsize=(4.5 * len(ENV_LIST), 3.5))
    for ax, env in zip(axes, ENV_LIST):
        for algo in sorted(curves.algo.unique()):
            if f"{algo}_{env}" not in best:
                continue
            g, lr = best_cfg(best, algo, env)
            alpha = best[f"{algo}_{env}"].get("alpha")  # set for SAC (alpha study)
            alpha = None if alpha is None else float(alpha)
            c = select(curves, algo, env, g, lr, alpha)
            label = f"{algo} (γ={g}, lr={lr:g}" + ("" if alpha is None else f", α={alpha:g}") + ")"
            ax.plot(c.step, c.value, label=label)
        ax.set_xlabel("env steps")
        ax.set_ylabel("mean return (last 100 ep)")
        ax.set_title(env)
        ax.legend(fontsize=8)
    save(fig, "learning_curves_best.png")


def curves_param(curves, best, algo, param):
    """Change one param, keep the other at its best value."""
    other = "lr" if param == "gamma" else "gamma"
    values = GAMMAS if param == "gamma" else LRS
    fig, axes = plt.subplots(1, len(ENV_LIST), figsize=(4.5 * len(ENV_LIST), 3.5))
    for ax, env in zip(axes, ENV_LIST):
        if f"{algo}_{env}" not in best:
            continue
        g, lr = best_cfg(best, algo, env)
        fixed = {"gamma": g, "lr": lr}[other]
        for v in values:
            cfg = {param: v, other: fixed}
            c = select(curves, algo, env, cfg["gamma"], cfg["lr"])
            ax.plot(c.step, c.value, label=f"{param}={v:g}")
        ax.set_xlabel("env steps")
        ax.set_ylabel("mean return (last 100 ep)")
        ax.set_title(f"{algo} - {env} ({other}={fixed:g})")
        ax.legend(fontsize=8)
    save(fig, f"learning_curves_{param}_{algo}.png")


def curves_alpha(curves, alpha_df):
    """SAC: one line per alpha, at each env's fixed (gamma, lr)."""
    fig, axes = plt.subplots(1, len(ENV_LIST), figsize=(4.5 * len(ENV_LIST), 3.5))
    for ax, env in zip(axes, ENV_LIST):
        sub = alpha_df[alpha_df.env == env]
        for _, r in sub.sort_values("alpha").iterrows():
            c = select(curves, "SAC", env, r.gamma, r.lr, r.alpha)
            ax.plot(c.step, c.value, label=f"α={r.alpha:g}")
        if len(sub):
            ax.set_title(f"SAC - {env} (γ={sub.gamma.iloc[-1]}, lr={sub.lr.iloc[-1]:g})")
            ax.legend(fontsize=8)
        else:
            ax.set_title(f"SAC - {env} (no runs)")
        ax.set_xlabel("env steps")
        ax.set_ylabel("mean return (last 100 ep)")
    save(fig, "learning_curves_alpha_SAC.png")


#  from test_durations.csv 
def test_boxplots(dur):
    fig, axes = plt.subplots(1, len(ENV_LIST), figsize=(4.5 * len(ENV_LIST), 3.5))
    for ax, env in zip(axes, ENV_LIST):
        sub = dur[dur.env == env]
        algos = sorted(sub.algo.unique())
        ax.boxplot([sub[sub.algo == a].duration for a in algos])
        ax.set_xticks(range(1, len(algos) + 1), algos)
        ax.set_ylabel("test episode duration (steps)")
        ax.set_title(env)
    save(fig, "test_boxplots.png")


def main(refresh):
    df = pd.read_csv(SWEEP_CSV)
    df = df[df.algo != "SAC"]  # SAC is not tuned on the gamma x lr grid (alpha study instead)
    with open(BEST_PATH) as f:
        best = json.load(f)
    alpha_df = pd.read_csv(ALPHA_CSV) if os.path.exists(ALPHA_CSV) else pd.DataFrame()
    if len(alpha_df):
        # only each env's latest (gamma, lr), same rule as scripts/alpha_sweep.py
        last = alpha_df.groupby("env")[["gamma", "lr"]].last()
        alpha_df = alpha_df[[tuple(last.loc[r.env]) == (r.gamma, r.lr)
                             for r in alpha_df.itertuples()]]

    tuning_heatmaps(df)
    sensitivity(df, "gamma")
    sensitivity(df, "lr")
    training_time(df)

    if os.path.exists(DUR_CSV):
        test_boxplots(pd.read_csv(DUR_CSV))
    else:
        print("no test_durations.csv -> run scripts.test first for box plots")

    groups = sorted({(r.algo, r.env) for r in df.itertuples()}
                    | {("SAC", e) for e in alpha_df.get("env", [])})
    curves = pd.read_csv(CURVES_CSV) if os.path.exists(CURVES_CSV) and not refresh else None
    if curves is None or "alpha" not in curves or \
            not set(groups) <= set(zip(curves.algo, curves.env)):
        curves = fetch_curves(groups)  # no cache, old cache format, or new runs (e.g. SAC)
    curves_best(curves, best)
    for algo in sorted(df.algo.unique()):
        curves_param(curves, best, algo, "gamma")
        curves_param(curves, best, algo, "lr")
    if len(alpha_df):
        curves_alpha(curves, alpha_df)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="download curves from W&B again")
    a = p.parse_args()
    main(a.refresh)