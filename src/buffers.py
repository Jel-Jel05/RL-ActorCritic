"""
Memory for training data:
- RolloutBuffer: on-policy storage for A2C / PPO (cleared after each update)
- ReplayBuffer:  off-policy storage for SAC (sampled randomly)
"""
