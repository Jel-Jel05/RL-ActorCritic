"""
Train one agent (algo + env + gamma + lr) and log metrics to Weights & Biases.
"""


# TODO: add "SAC" option
#   - SAC is off-policy: store every step in ReplayBuffer, update every step after learning_starts
#   - log the same metrics to W&B as A2C/PPO (episode return, episode length, losses)
