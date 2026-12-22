"""
Record a trained agent in action using Gymnasium RecordVideo; saves to videos/.
"""

import argparse

from configs.config import ALGOS, ENVS, SEED, VIDEOS_DIR
from src.envs import make_env
from src.utils import get_device
from scripts.test import load_agent

N_EPISODES = 3


def record(algo, env_id, model_path, n_episodes=N_EPISODES, seed=SEED):
    # gamma/lr don't matter when acting: select_action only uses the loaded networks
    agent = load_agent(algo, env_id, 0.99, 1e-3, model_path, get_device())
    env = make_env(env_id, seed=seed, record=True,
                   video_folder=VIDEOS_DIR, name_prefix=f"{algo}-{env_id}")

    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            action, _, _ = agent.select_action(state, greedy=True)  # best action
            state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    env.close()  # closing flushes the videos to disk
    print(f"Saved {n_episodes} episodes to {VIDEOS_DIR}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--env", choices=list(ENVS), required=True)
    p.add_argument("--model_path", required=True)
    a = p.parse_args()
    record(a.algo, a.env, a.model_path)
