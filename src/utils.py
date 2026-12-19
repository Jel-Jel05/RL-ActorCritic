"""
Small helpers: random seeding, device selection, save/load model checkpoints.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed):
    """Same seed -> same random numbers -> repeatable results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Use GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_name(algo, env_id, gamma, lr):
    """One clear name per run, e.g. 'PPO_CartPole-v1_g0.9_lr0.001'."""
    return f"{algo}_{env_id}_g{gamma}_lr{lr}"


def save_model(networks, path):
    """
    Save several networks in one file.
    networks = {"actor": actor, "critic": critic}
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({name: net.state_dict() for name, net in networks.items()}, path)


def load_model(networks, path, device="cuda"):
    """Load weights back into the same networks (same names as when saved)."""
    checkpoint = torch.load(path, map_location=device)
    for name, net in networks.items():
        net.load_state_dict(checkpoint[name])