"""
Central config: environment names, default hyperparameters per algorithm,
and the tuning grid (gamma: [0.5, 0.7, 0.9], lr: [1e-3, 1e-4, 1e-5]).
"""

# ---------- General ----------
SEED = 42
WANDB_PROJECT = "RL-ActorCritic"

MODELS_DIR = "models"
VIDEOS_DIR = "videos"
RESULTS_DIR = "results"

N_TEST_EPISODES = 100

# ---------- Environments ----------
# How many env steps to train on each environment
ENVS = {
    "CartPole-v1":    {"total_steps": 100_000},
    "Acrobot-v1":     {"total_steps": 100_000},
    "MountainCar-v0": {"total_steps": 300_000},  # hardest: sparse reward
}

ALGOS = ["A2C", "PPO", "SAC"]

# ---------- Hyperparameter tuning grid ----------
GAMMAS = [0.5, 0.7, 0.9]
LRS = [1e-3, 1e-4, 1e-5]

# ---------- Network ----------
HIDDEN_SIZE = 128

# ---------- Algorithm defaults ----------
# gamma and lr are not here: they come from the tuning grid.
A2C_CFG = {
    "n_steps": 128,        # steps collected before each update
    "value_coef": 0.5,     # weight of critic loss
    "entropy_coef": 0.01,  # small bonus to keep exploring
    "max_grad_norm": 0.5,  # gradient clipping
}

PPO_CFG = {
    "n_steps": 1024,       # rollout length before update
    "n_epochs": 10,        # passes over each rollout
    "batch_size": 64,
    "clip_eps": 0.2,       # how far the new policy may move from the old one
    "gae_lambda": 0.95,    # advantage smoothing (GAE)
    "value_coef": 0.5,
    "entropy_coef": 0.01,
    "max_grad_norm": 0.5,
}

SAC_CFG = {
    "buffer_size": 100_000,
    "batch_size": 256,
    "learning_starts": 1_000,      # random steps before training starts
    "tau": 0.005,                  # soft update speed of target Q-nets
    "alpha": 0.2,                  # entropy regularization factor (fixed, not learned)
}

ALGO_CFGS = {"A2C": A2C_CFG, "PPO": PPO_CFG, "SAC": SAC_CFG}