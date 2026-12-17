# RL Actor-Critic (CMPS458 - Assignment 4)

Implement **A2C (bonus), PPO and SAC** in PyTorch, tune hyperparameters, and test them on
**CartPole-v1, Acrobot-v1, MountainCar-v0**.

## Structure
```
configs/config.py   hyperparameters + tuning grid
src/envs.py         make envs, RecordVideo wrapper
src/networks.py     actor / critic networks
src/buffers.py      rollout buffer (A2C/PPO), replay buffer (SAC)
src/agents/         a2c.py, ppo.py, sac.py
src/utils.py        seeding, device, save/load
scripts/train.py    train one run (logs to W&B)
scripts/sweep.py    grid search gamma x lr
scripts/test.py     100 test episodes + duration plot
scripts/record.py   record video of trained agent
models/ videos/ results/   outputs
report/REPORT.md    final report + answers
```

## Setup
```
pip install -r requirements.txt
wandb login
```
