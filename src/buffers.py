"""
Memory for training data:
- RolloutBuffer: on-policy storage for A2C / PPO (cleared after each update)
- ReplayBuffer:  off-policy storage for SAC (sampled randomly)
"""


# TODO: ReplayBuffer for SAC
#   - fixed size (SAC_CFG["buffer_size"]), overwrite oldest when full
#   - add(state, action, reward, next_state, done)
#   - sample(batch_size) -> random batch as torch tensors on the right device
#   - __len__ to know when learning_starts is reached
