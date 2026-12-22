"""
Train one agent (algo + env + gamma + lr) and log metrics to Weights & Biases.
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import wandb

from configs.config import (ENVS, ALGO_CFGS, HIDDEN_SIZE, SEED,
                            WANDB_PROJECT, MODELS_DIR)
from src.envs import make_env, get_env_dims
from src.buffers import RolloutBuffer, ReplayBuffer
from src.utils import set_seed, get_device, run_name
from src.agents.a2c import A2CAgent
from src.agents.ppo import PPOAgent
from src.agents.sac import SACAgent

AGENTS = {"A2C": A2CAgent, "PPO": PPOAgent, "SAC": SACAgent}
SAC_LOG_EVERY = 100  # SAC updates every step: log its losses only every N steps


def train(algo, env_id, gamma, lr, total_steps=None, seed=SEED, use_wandb=True, alpha=None):
    total_steps = total_steps or ENVS[env_id]["total_steps"]
    cfg = dict(ALGO_CFGS[algo], alpha=alpha) if alpha is not None and algo == "SAC" else ALGO_CFGS[algo]
    name = run_name(algo, env_id, gamma, lr) + (f"_a{alpha}" if alpha is not None and algo == "SAC" else "")

    set_seed(seed)
    device = get_device()
    env = make_env(env_id, seed=seed)
    obs_dim, n_actions = get_env_dims(env)

    agent = AGENTS[algo](obs_dim, n_actions, gamma, lr, cfg, device, HIDDEN_SIZE)
    buffer = ReplayBuffer(cfg["buffer_size"], device) if algo == "SAC" else RolloutBuffer(device)

    wandb.init(
        project=WANDB_PROJECT,
        name=name,
        group=f"{algo}_{env_id}",  # groups the 9 tuning runs together in W&B
        config={"algo": algo, "env": env_id, "gamma": gamma, "lr": lr,
                "total_steps": total_steps, "seed": seed, **cfg},
        mode="online" if use_wandb else "disabled",
    )

    state, _ = env.reset(seed=seed)
    ep_return, ep_len, episodes = 0.0, 0, 0
    recent_returns = deque(maxlen=100)  # for a smooth "how good is it now" metric
    start = time.time()

    if algo == "SAC":
        # off-policy: store every step, learn every step after learning_starts
        for step in range(1, total_steps + 1):
            if step <= cfg["learning_starts"]:
                action = env.action_space.sample()  # explore before the buffer has data
            else:
                action, _, _ = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            ep_len += 1
            done = terminated or truncated

            # truncated = time limit, not a real terminal -> keep bootstrapping
            buffer.add(state, action, reward, next_state, terminated)
            state = next_state

            if done:
                episodes += 1
                recent_returns.append(ep_return)
                wandb.log({"episode/return": ep_return,
                           "episode/length": ep_len,
                           "episode/mean_return_100": np.mean(recent_returns)}, step=step)
                state, _ = env.reset()
                ep_return, ep_len = 0.0, 0

            if step >= cfg["learning_starts"] and len(buffer) >= cfg["batch_size"]:
                losses = agent.update(buffer)
                if step % SAC_LOG_EVERY == 0:
                    wandb.log({f"train/{k}": v.item() for k, v in losses.items()}, step=step)

    else:
        for step in range(1, total_steps + 1):
            action, value, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            ep_len += 1
            done = terminated or truncated

            # time limit cut the episode (not a failure) -> add the future the agent would get
            if truncated and not terminated:
                reward += gamma * agent.get_value(next_state)

            buffer.add(state, action, reward, done, value, log_prob)
            state = next_state

            if done:
                episodes += 1
                recent_returns.append(ep_return)
                wandb.log({"episode/return": ep_return,
                           "episode/length": ep_len,
                           "episode/mean_return_100": np.mean(recent_returns)}, step=step)
                state, _ = env.reset()
                ep_return, ep_len = 0.0, 0

            # rollout full -> learn
            if len(buffer) == cfg["n_steps"]:
                losses = agent.update(buffer, agent.get_value(state))
                wandb.log({f"train/{k}": v for k, v in losses.items()}, step=step)

    train_time = time.time() - start
    final_score = float(np.mean(recent_returns)) if recent_returns else float("nan")

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{name}.pt")
    agent.save(model_path)

    wandb.summary["train_time_sec"] = train_time
    wandb.summary["final_mean_return_100"] = final_score
    wandb.finish()
    env.close()

    print(f"[{name}] episodes={episodes} score={final_score:.1f} time={train_time:.0f}s")
    # "/" even on Windows, so results CSVs/JSONs also work on Colab (Linux)
    return {"name": name, "score": final_score, "train_time": train_time,
            "model_path": model_path.replace(os.sep, "/")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=list(AGENTS), required=True)
    p.add_argument("--env", choices=list(ENVS), required=True)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=None, help="override total_steps")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no_wandb", action="store_true", help="run without W&B logging")
    p.add_argument("--alpha", type=float, default=None, help="override SAC alpha (entropy weight)")
    a = p.parse_args()
    train(a.algo, a.env, a.gamma, a.lr, a.steps, a.seed, use_wandb=not a.no_wandb, alpha=a.alpha)