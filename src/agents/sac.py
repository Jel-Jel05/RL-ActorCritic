"""
SAC (Soft Actor-Critic) - discrete-action version.
Off-policy, uses a replay buffer, twin Q-networks, and an entropy bonus for exploration.
"""


# TODO: implement discrete SAC agent (same interface as A2C/PPO: select_action, update, save, load)
#   - actor: Actor from networks.py (action probabilities)
#   - critics: two QNetworks + two target QNetworks (soft update with tau)
#   - alpha (entropy weight) learned automatically:
#       target_entropy = -target_entropy_scale * log(1 / n_actions)
#   - critic target: r + gamma * (1 - done) * sum_a pi(a|s') * (min(Q1_t, Q2_t)(s',a) - alpha * log pi(a|s'))
#   - actor loss:   sum_a pi(a|s) * (alpha * log pi(a|s) - min(Q1, Q2)(s,a))
#   - alpha loss:   -log_alpha * (log pi + target_entropy).detach()   (expected over pi)
#   - reference: https://spinningup.openai.com/en/latest/algorithms/sac.html
