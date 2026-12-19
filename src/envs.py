"""
Environment helpers: create CartPole-v1 / Acrobot-v1 / MountainCar-v0,
and wrap them with RecordVideo when recording.
"""

import os
import gymnasium as gym
from gymnasium.wrappers import RecordVideo


def make_env(env_id, seed=None, record=False, video_folder="videos", name_prefix="agent"):
    """
    Build one environment.
    - record=False -> normal env (fast, no rendering)
    - record=True  -> renders frames and saves every episode as a video
    """
    if record:
        # RecordVideo needs frames, so we render as images
        env = gym.make(env_id, render_mode="rgb_array")
        os.makedirs(video_folder, exist_ok=True)
        env = RecordVideo(
            env,
            video_folder=video_folder,
            name_prefix=name_prefix,
            episode_trigger=lambda ep: True,  # record every episode
        )
    else:
        env = gym.make(env_id)

    if seed is not None:
        env.action_space.seed(seed)  # makes random actions repeatable

    return env


def get_env_dims(env):
    """Return (state size, number of actions). All 3 envs have discrete actions."""
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    return obs_dim, n_actions