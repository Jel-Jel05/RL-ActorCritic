"""
PPO (Proximal Policy Optimization).
Like A2C, but uses a clipped objective so each policy update stays small (stable).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.a2c import A2CAgent


class PPOAgent(A2CAgent):
    """Same networks, acting, save/load as A2C. Only the update is different."""

    def update(self, buffer, last_value):
        buffer.compute_advantages(last_value, self.gamma, self.cfg["gae_lambda"])
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        eps = self.cfg["clip_eps"]

        logs = {"policy_loss": [], "value_loss": [], "entropy": [], "clip_fraction": []}

        # reuse the same rollout for several epochs
        for _ in range(self.cfg["n_epochs"]):
            for batch in buffer.get(self.cfg["batch_size"]):
                # normalize advantages -> stable scale for every batch
                adv = batch["advantages"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                dist = self.actor.get_dist(batch["states"])
                new_log_probs = dist.log_prob(batch["actions"])
                values = self.critic(batch["states"])

                # ratio = new_prob / old_prob  (exp of log difference)
                ratio = torch.exp(new_log_probs - batch["log_probs"])

                # clipped objective: take the smaller (more careful) of the two
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(values, batch["returns"])
                entropy = dist.entropy().mean()

                loss = (policy_loss
                        + self.cfg["value_coef"] * value_loss
                        - self.cfg["entropy_coef"] * entropy)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, self.cfg["max_grad_norm"])
                self.optimizer.step()

                logs["policy_loss"].append(policy_loss.item())
                logs["value_loss"].append(value_loss.item())
                logs["entropy"].append(entropy.item())
                # how often the clip was active (too high = updates too big)
                logs["clip_fraction"].append(((ratio - 1).abs() > eps).float().mean().item())

        buffer.clear()
        return {k: float(np.mean(v)) for k, v in logs.items()}