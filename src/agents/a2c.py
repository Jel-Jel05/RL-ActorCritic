"""
A2C (Advantage Actor-Critic) - bonus.
Actor learns from advantage = return - V(s); critic learns V(s).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks import Actor, Critic
from src.utils import save_model, load_model

class A2CAgent:
    def __init__(self, obs_dim, n_actions, gamma, lr, cfg, device="cuda", hidden=128):
        self.gamma = gamma
        self.cfg = cfg
        self.device = device

        self.actor = Actor(obs_dim, n_actions, hidden).to(device)
        self.critic = Critic(obs_dim, hidden).to(device)

        # one optimizer for both networks (we add their losses together)
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

    # acting
    @torch.no_grad()
    def select_action(self, state, greedy=False):
        """
        Training: sample an action (explore).
        Testing (greedy=True): take the most likely action.
        Returns action, V(s), log_prob(action) -> stored in the buffer.
        """
        s = torch.as_tensor(np.array(state), dtype=torch.float32, device=self.device)
        dist = self.actor.get_dist(s)
        action = dist.probs.argmax() if greedy else dist.sample()
        return action.item(), self.critic(s).item(), dist.log_prob(action).item()

    @torch.no_grad()
    def get_value(self, state):
        """V(s) of the last state, so the buffer can estimate the future."""
        s = torch.as_tensor(np.array(state), dtype=torch.float32, device=self.device)
        return self.critic(s).item()

    # learning
    def update(self, buffer, last_value):
        # gae_lambda=1.0 -> plain n-step returns (classic A2C)
        buffer.compute_advantages(last_value, self.gamma, gae_lambda=1.0)
        batch = next(buffer.get())  # whole rollout, used once

        dist = self.actor.get_dist(batch["states"])
        log_probs = dist.log_prob(batch["actions"])
        values = self.critic(batch["states"])

        # actor: push up actions with positive advantage, down with negative
        policy_loss = -(log_probs * batch["advantages"]).mean()
        # critic: predict the return
        value_loss = F.mse_loss(values, batch["returns"])
        # entropy: bonus for keeping some randomness (exploration)
        entropy = dist.entropy().mean()

        loss = (policy_loss
                + self.cfg["value_coef"] * value_loss
                - self.cfg["entropy_coef"] * entropy)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.cfg["max_grad_norm"],
        )
        self.optimizer.step()
        buffer.clear()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }

    # save / load
    def save(self, path):
        save_model({"actor": self.actor, "critic": self.critic}, path)

    def load(self, path):
        load_model({"actor": self.actor, "critic": self.critic}, path, self.device)