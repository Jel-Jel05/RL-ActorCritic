"""
PyTorch networks shared by all agents:
- Actor  (state -> action probabilities)
- Critic (state -> V value)  /  Q-network (state -> Q per action, for SAC)
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical

def mlp(in_dim, out_dim, hidden=128):
    """Simple 2-hidden-layer network: in -> hidden -> hidden -> out."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )

class Actor(nn.Module):
    """Policy: state -> scores (logits) for each action."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def forward(self, state):
        return self.net(state)  # logits (raw scores)

    def get_dist(self, state):
        """Turn logits into a probability distribution we can sample from."""
        return Categorical(logits=self.forward(state))

class Critic(nn.Module):
    """Value function: state -> V(s), one number = how good this state is."""

    def __init__(self, obs_dim, hidden=128):
        super().__init__()
        self.net = mlp(obs_dim, 1, hidden)

    def forward(self, state):
        return self.net(state).squeeze(-1)  # shape [batch] instead of [batch, 1]

class QNetwork(nn.Module):
    """Action value: state -> Q(s, a) for every discrete action."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def forward(self, state):
        return self.net(state)  # [batch, n_actions]
