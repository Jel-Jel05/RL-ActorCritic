"""
SAC (Soft Actor-Critic) - discrete-action version.
Off-policy, uses a replay buffer, twin Q-networks, and an entropy bonus for exploration.

alpha is a fixed entropy regularization factor (lecture 09, p.39): it trades off
reward against exploration. It is NOT learned here.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.networks import Actor, QNetwork
from src.utils import save_model, load_model


class SACAgent:
    def __init__(self, obs_dim, n_actions, gamma, lr, cfg, device="cuda", hidden=128):
        self.gamma = gamma
        self.cfg = cfg
        self.device = device
        self.alpha = cfg["alpha"]  # weight of the entropy term in target and actor loss

        self.actor = Actor(obs_dim, n_actions, hidden).to(device)
        self.q1 = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q2 = QNetwork(obs_dim, n_actions, hidden).to(device)
        # target critics: slowly updated copies -> stable bootstrap target
        self.q1_target = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q2_target = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        # flat parameter lists, matched by position, for the soft target update
        self._online_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self._target_params = list(self.q1_target.parameters()) + list(self.q2_target.parameters())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

    # acting
    @torch.no_grad()
    def select_action(self, state, greedy=False):
        """
        Sample (or argmax when testing) an action. Returns the same triple as A2C/PPO,
        but SAC never uses the value / log_prob slots, so they are None: skipping them
        saves two Q-network passes and two GPU->CPU syncs every step.
        """
        s = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device)
        dist = self.actor.get_dist(s)
        action = dist.probs.argmax() if greedy else dist.sample()
        return action.item(), None, None

    # learning
    def update(self, buffer):
        states, actions, rewards, next_states, dones = buffer.sample(self.cfg["batch_size"])

        # soft target: reward + discounted (min twin Q - alpha * log pi) at the next state
        with torch.no_grad():
            next_probs = self.actor.get_dist(next_states).probs
            next_log_probs = torch.log(next_probs + 1e-8)
            next_q = torch.min(self.q1_target(next_states), self.q2_target(next_states))
            next_v = (next_probs * (next_q - self.alpha * next_log_probs)).sum(dim=1)
            target = rewards + self.gamma * (1 - dones) * next_v

        q1 = self.q1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2 = self.q2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        probs = self.actor.get_dist(states).probs
        log_probs = torch.log(probs + 1e-8)
        with torch.no_grad():
            min_q = torch.min(self.q1(states), self.q2(states))
        # maximize Q while keeping entropy high
        actor_loss = (probs * (self.alpha * log_probs - min_q)).sum(dim=1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # soft update of both target critics: target <- target + tau * (online - target),
        # done for all parameters in one fused call instead of a Python loop
        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._online_params, self.cfg["tau"])

        entropy = -(probs * log_probs).sum(dim=1).mean()
        # detached tensors, not floats: .item() would make the CPU wait for the GPU
        # every step. train.py converts them only on the steps it logs.
        return {
            "q_loss": q_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "entropy": entropy.detach(),
        }

    # save / load
    # shortcut: target critics are rebuilt from q1/q2 on load, so resuming training
    # loses the slow-target state. Save them too if we ever resume instead of evaluating.
    def save(self, path):
        save_model({"actor": self.actor, "q1": self.q1, "q2": self.q2}, path)

    def load(self, path):
        load_model({"actor": self.actor, "q1": self.q1, "q2": self.q2}, path, self.device)
