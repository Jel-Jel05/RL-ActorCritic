"""
SAC (Soft Actor-Critic) - discrete-action version.
Off-policy, uses a replay buffer, twin Q-networks, and an entropy bonus for exploration.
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
        self.n_actions = n_actions

        self.actor = Actor(obs_dim, n_actions, hidden).to(device)
        self.q1 = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q2 = QNetwork(obs_dim, n_actions, hidden).to(device)
        # target critics: slowly updated copies -> stable bootstrap target
        self.q1_target = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q2_target = QNetwork(obs_dim, n_actions, hidden).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

        # entropy weight alpha, learned in log-space so it stays positive
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        # for discrete actions the max entropy is log(n_actions)
        self.target_entropy = -cfg["target_entropy_scale"] * np.log(1.0 / n_actions)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    # acting
    @torch.no_grad()
    def select_action(self, state, greedy=False):
        """Sample (or argmax when testing) an action. Same triple as A2C/PPO."""
        s = torch.as_tensor(np.array(state), dtype=torch.float32, device=self.device)
        dist = self.actor.get_dist(s)
        action = dist.probs.argmax() if greedy else dist.sample()
        q = torch.min(self.q1(s), self.q2(s))[action].item()
        return action.item(), q, dist.log_prob(action).item()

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
        actor_loss = (probs * (self.alpha.detach() * log_probs - min_q)).sum(dim=1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        entropy = -(probs * log_probs).sum(dim=1)
        # alpha -> target entropy: too random (H > target) lowers alpha, too deterministic raises it
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # soft update of both target critics
        tau = self.cfg["tau"]
        with torch.no_grad():
            for net, target_net in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
                for p, tp in zip(net.parameters(), target_net.parameters()):
                    tp.data.mul_(1 - tau)
                    tp.data.add_(tau * p.data)

        return {
            "q_loss": q_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
            "entropy": entropy.mean().item(),
        }

    # save / load
    def save(self, path):
        save_model({"actor": self.actor, "q1": self.q1, "q2": self.q2}, path)

    def load(self, path):
        load_model({"actor": self.actor, "q1": self.q1, "q2": self.q2}, path, self.device)
