"""
Memory for training data:
- RolloutBuffer: on-policy storage for A2C / PPO (cleared after each update)
- ReplayBuffer:  off-policy storage for SAC (sampled randomly)
"""

import numpy as np
import torch

class RolloutBuffer:
    """
    Stores one rollout (n_steps) for A2C / PPO, then computes
    advantages (GAE) and returns. Cleared after every update.
    """

    def __init__(self, device="cuda"):
        self.device = device
        self.clear()

    def clear(self):
        self.states, self.actions, self.rewards = [], [], []
        self.dones, self.values, self.log_probs = [], [], []

    def add(self, state, action, reward, done, value, log_prob):
        """done = True if the episode ended after this step."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(float(done))
        self.values.append(value)
        self.log_probs.append(log_prob)

    def __len__(self):
        return len(self.rewards)

    def compute_advantages(self, last_value, gamma, gae_lambda):
        """
        GAE: advantage = how much better the action was than the critic expected.
        last_value = V(state after the last step), used to estimate the future.
        gae_lambda=1.0 -> plain n-step returns (we use this for A2C).
        """
        n = len(self.rewards)
        self.advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]  # no future after the episode ends
            delta = self.rewards[t] + gamma * next_value * not_done - self.values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            self.advantages[t] = gae
        self.returns = self.advantages + np.array(self.values, dtype=np.float32)

    def get(self, batch_size=None):
        """
        Returns the data as tensors.
        - batch_size=None -> one full batch (A2C)
        - batch_size=k    -> shuffled mini-batches of size k (PPO)
        """
        data = {
            "states": torch.as_tensor(np.array(self.states), dtype=torch.float32),
            "actions": torch.as_tensor(self.actions, dtype=torch.long),
            "log_probs": torch.as_tensor(self.log_probs, dtype=torch.float32),
            "advantages": torch.as_tensor(self.advantages),
            "returns": torch.as_tensor(self.returns),
        }
        data = {k: v.to(self.device) for k, v in data.items()}

        n = len(self)
        if batch_size is None:
            yield data
            return
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            yield {k: v[b] for k, v in data.items()}

class ReplayBuffer:
    """
    Fixed-size off-policy memory for SAC. Keeps the most recent transitions
    and samples random batches (decorrelates consecutive steps).
    """

    def __init__(self, capacity, device="cuda"):
        self.capacity = capacity
        self.device = device
        self.pos = 0      # next slot to write (wraps around -> overwrites the oldest)
        self.size = 0
        self.states = None  # NumPy arrays, created on the first add (state size known then)

    def _allocate(self, state):
        shape = (self.capacity, *np.shape(state))
        self.states = np.zeros(shape, dtype=np.float32)
        self.next_states = np.zeros(shape, dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        if self.states is None:
            self._allocate(state)
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        # random indices (with replacement: duplicates are rare in a large buffer)
        idx = np.random.randint(0, self.size, size=batch_size)

        def t(x):
            return torch.from_numpy(x[idx]).to(self.device, non_blocking=True)

        return t(self.states), t(self.actions), t(self.rewards), t(self.next_states), t(self.dones)

    def __len__(self):
        return self.size
