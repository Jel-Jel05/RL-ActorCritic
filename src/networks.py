"""
PyTorch networks shared by all agents:
- Actor  (state -> action probabilities)
- Critic (state -> V value)  /  Q-network (state -> Q per action, for SAC)
"""


# TODO: QNetwork for SAC (discrete)
#   - input: state (obs_dim), output: one Q value per action (n_actions)
#   - same MLP style as Actor/Critic (2 hidden layers, HIDDEN_SIZE, ReLU)
#   - SAC uses two of these (twin Q) + a target copy of each
