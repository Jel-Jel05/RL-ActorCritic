# RL Actor-Critic: A2C, PPO and SAC (CMPS458 - Assignment 4)

**A2C (bonus), PPO and SAC** in PyTorch, tuned and tested on **CartPole-v1, Acrobot-v1 and MountainCar-v0**.

**[Full report on Weights & Biases](https://forge.coreweave.com/wandb/ahmedabdelglil21-cairo-university/RL-ActorCritic/reports/Assignment-4-Report-Revised--VmlldzoxODQ2NjE3NA?accessToken=kn5f45xhhp80x8iw9hfnx0s8gydjzd4v9x4va576mv52kkhzhthq1qs008vwzls7)**

## Contents
- [Results at a glance](#results-at-a-glance)
- [Experiment 1: CartPole-v1](#experiment-1-cartpole-v1)
- [Experiment 2: Acrobot-v1](#experiment-2-acrobot-v1)
- [Experiment 3: MountainCar-v0](#experiment-3-mountaincar-v0)
- [Experiment 4: SAC entropy weight](#experiment-4-sac-entropy-weight-α)
- [Experiment 5: γ = 0.99](#experiment-5-γ--099-outside-the-assignment-grid)
- [Setup and usage](#setup)

## Results at a glance
Mean return over 100 test episodes (higher is better):

| Environment | A2C | PPO | SAC | Best possible or "solved" score |
|---|:---:|:---:|:---:|---|
| CartPole-v1 | 421.3 | 308.9 | 364.0 | 500 (maximum) |
| Acrobot-v1 | −132.3 | −343.1 | −500.0 | −100 (solved) |
| MountainCar-v0 | −200.0 | −200.0 | −200.0 | −110 (solved) |

**How to read the tables**
- **Training score:** mean return of the last 100 training episodes, with sampled actions. It selects the best setting.
- **Test return and duration:** 100 episodes, always taking the most likely action. Duration is mean ± standard deviation.
- **Tuning:** A2C and PPO use the best of the 9 combinations γ ∈ {0.5, 0.7, 0.9} × learning rate ∈ {1e-3, 1e-4, 1e-5}.
  SAC uses a hand-picked γ and learning rate per environment, and its α was tuned (Experiment 4).
- **One seed (42) per setting,** so small differences may be noise.
- **Training times are only roughly comparable.** A2C, PPO and SAC CartPole ran on Colab. SAC on Acrobot and MountainCar
  ran 8 at a time on a laptop, and all γ = 0.99 runs ran 6 at a time on it.
- **The previews are sped up** (CartPole 2×, Acrobot 3×, MountainCar 1.5×). The mp4 links play at normal speed.

## Experiment 1: CartPole-v1
Keep the pole upright. +1 per step, 500 steps at most: **longer is better**. Trained for 100k steps.

|  | A2C | PPO | SAC |
|---|:---:|:---:|:---:|
| **Video (episode 1)** | ![A2C on CartPole-v1](videos/gifs/A2C-CartPole-v1.gif) | ![PPO on CartPole-v1](videos/gifs/PPO-CartPole-v1.gif) | ![SAC on CartPole-v1](videos/gifs/SAC-CartPole-v1.gif) |
| **γ** | 0.9 | 0.9 | 0.9 |
| **Learning rate** | 1e-3 | 1e-4 | 1e-5 |
| **α (entropy)** | – | – | 0.1 |
| **Training score** | 290.1 | 381.5 | 378.8 |
| **Test return** | **421.3** | **308.9** | **364.0** |
| **Test duration (steps)** | 421.3 ± 60.9 | 308.9 ± 49.9 | 364.0 ± 74.2 |
| **Training time** | 2.2 min | 3.2 min | 10.8 min |
| **Length of the episode shown** | 412 steps | 374 steps | 500 steps |
| **Full videos (mp4)** | [1](videos/A2C-CartPole-v1-episode-0.mp4) · [2](videos/A2C-CartPole-v1-episode-1.mp4) · [3](videos/A2C-CartPole-v1-episode-2.mp4) | [1](videos/PPO-CartPole-v1-episode-0.mp4) · [2](videos/PPO-CartPole-v1-episode-1.mp4) · [3](videos/PPO-CartPole-v1-episode-2.mp4) | [1](videos/SAC-CartPole-v1-episode-0.mp4) · [2](videos/SAC-CartPole-v1-episode-1.mp4) · [3](videos/SAC-CartPole-v1-episode-2.mp4) |

![CartPole test durations](results/test_compare_CartPole-v1.png)

## Experiment 2: Acrobot-v1
Swing the arm above the line. −1 per step, 500 steps at most: **shorter is better**. Trained for 100k steps.

|  | A2C | PPO | SAC |
|---|:---:|:---:|:---:|
| **Video (episode 1)** | ![A2C on Acrobot-v1](videos/gifs/A2C-Acrobot-v1.gif) | ![PPO on Acrobot-v1](videos/gifs/PPO-Acrobot-v1.gif) | ![SAC on Acrobot-v1](videos/gifs/SAC-Acrobot-v1.gif) |
| **γ** | 0.7 | 0.9 | 0.9 |
| **Learning rate** | 1e-3 | 1e-3 | 1e-4 |
| **α (entropy)** | – | – | 0.05 |
| **Training score** | −390.8 | −196.8 | −500.0 |
| **Test return** | **−132.3** | **−343.1** | **−500.0** |
| **Test duration (steps)** | 133.3 ± 27.8 | 343.5 ± 177.6 | 500.0 ± 0.0 |
| **Training time** | 2.3 min | 3.4 min | 36.5 min |
| **Length of the episode shown** | 198 steps | 500 steps | 500 steps |
| **Full videos (mp4)** | [1](videos/A2C-Acrobot-v1-episode-0.mp4) · [2](videos/A2C-Acrobot-v1-episode-1.mp4) · [3](videos/A2C-Acrobot-v1-episode-2.mp4) | [1](videos/PPO-Acrobot-v1-episode-0.mp4) · [2](videos/PPO-Acrobot-v1-episode-1.mp4) · [3](videos/PPO-Acrobot-v1-episode-2.mp4) | [1](videos/SAC-Acrobot-v1-episode-0.mp4) · [2](videos/SAC-Acrobot-v1-episode-1.mp4) · [3](videos/SAC-Acrobot-v1-episode-2.mp4) |

PPO's preview shows an episode that ran out of time. Its third video shows a successful one (148 steps).
SAC scored −500 with every α, so its α here is only a tie-break.

![Acrobot test durations](results/test_compare_Acrobot-v1.png)

## Experiment 3: MountainCar-v0
Drive an underpowered car up the hill. −1 per step, 200 steps at most: **shorter is better**. Trained for 300k steps.

|  | A2C | PPO | SAC |
|---|:---:|:---:|:---:|
| **Video (episode 1)** | ![A2C on MountainCar-v0](videos/gifs/A2C-MountainCar-v0.gif) | ![PPO on MountainCar-v0](videos/gifs/PPO-MountainCar-v0.gif) | ![SAC on MountainCar-v0](videos/gifs/SAC-MountainCar-v0.gif) |
| **γ** | 0.5 | 0.5 | 0.9 |
| **Learning rate** | 1e-3 | 1e-3 | 1e-3 |
| **α (entropy)** | – | – | 0.5 |
| **Training score** | −200.0 | −200.0 | −200.0 |
| **Test return** | **−200.0** | **−200.0** | **−200.0** |
| **Test duration (steps)** | 200.0 ± 0.0 | 200.0 ± 0.0 | 200.0 ± 0.0 |
| **Training time** | 6.7 min | 10.0 min | 78.2 min |
| **Length of the episode shown** | 200 steps | 200 steps | 200 steps |
| **Full videos (mp4)** | [1](videos/A2C-MountainCar-v0-episode-0.mp4) · [2](videos/A2C-MountainCar-v0-episode-1.mp4) · [3](videos/A2C-MountainCar-v0-episode-2.mp4) | [1](videos/PPO-MountainCar-v0-episode-0.mp4) · [2](videos/PPO-MountainCar-v0-episode-1.mp4) · [3](videos/PPO-MountainCar-v0-episode-2.mp4) | [1](videos/SAC-MountainCar-v0-episode-0.mp4) · [2](videos/SAC-MountainCar-v0-episode-1.mp4) · [3](videos/SAC-MountainCar-v0-episode-2.mp4) |

No algorithm reached the flag. Every setting scored −200, so the parameters shown are tie-breaks, not tuned values.
The reward gives no signal until the flag is reached, and random exploration almost never reaches it.

![MountainCar test durations](results/test_compare_MountainCar-v0.png)

## Experiment 4: SAC entropy weight (α)
Only α changes. γ and learning rate are fixed per environment: CartPole 0.9 and 1e-5, Acrobot 0.9 and 1e-4,
MountainCar 0.9 and 1e-3. Each cell is **training score / test return**.

| α | CartPole-v1 | Acrobot-v1 | MountainCar-v0 |
|:---:|:---:|:---:|:---:|
| 0.05 | 264.3 / 259.9 | −500.0 / −500.0 | −200.0 / −200.0 |
| 0.1 | 378.8 / 364.0 | −500.0 / −500.0 | −200.0 / −200.0 |
| 0.2 | 333.1 / 354.9 | −500.0 / −500.0 | −200.0 / −200.0 |
| 0.5 | 361.9 / 465.4 | −500.0 / −500.0 | −200.0 / −200.0 |

On CartPole, α = 0.1 had the best training score and was selected, although α = 0.5 did better in the test.

![SAC learning curves per alpha](results/figures/learning_curves_alpha_SAC.png)

## Experiment 5: γ = 0.99 (outside the assignment grid)
The assignment's grid stops at γ = 0.9, while published setups use 0.98-0.99. Here γ is set to 0.99, and each algorithm
keeps the learning rate and α of its best setting above.

| Test return | Best of the main experiments | γ = 0.99 |
|---|:---:|:---:|
| A2C CartPole-v1 | 421.3 (γ = 0.9) | **500.0** |
| PPO CartPole-v1 | 308.9 (γ = 0.9) | **500.0** |
| SAC CartPole-v1 | 364.0 (γ = 0.9) | **408.7** |
| A2C Acrobot-v1 | −132.3 (γ = 0.7) | **−500.0** |
| PPO Acrobot-v1 | −343.1 (γ = 0.9) | **−85.5** |
| SAC Acrobot-v1 | −500.0 (γ = 0.9) | **−500.0** |

**PPO solves both environments with γ = 0.99, and A2C solves CartPole.** A2C and SAC still fail on Acrobot.

### CartPole-v1, γ = 0.99
|  | A2C | PPO | SAC |
|---|:---:|:---:|:---:|
| **Video (episode 1)** | ![A2C on CartPole-v1](videos/gifs/A2C-CartPole-v1-g0.99.gif) | ![PPO on CartPole-v1](videos/gifs/PPO-CartPole-v1-g0.99.gif) | ![SAC on CartPole-v1](videos/gifs/SAC-CartPole-v1-g0.99.gif) |
| **γ** | 0.99 | 0.99 | 0.99 |
| **Learning rate** | 1e-3 | 1e-4 | 1e-5 |
| **α (entropy)** | – | – | 0.1 |
| **Training score** | 423.4 | 499.7 | 356.3 |
| **Test return** | **500.0** | **500.0** | **408.7** |
| **Test duration (steps)** | 500.0 ± 0.0 | 500.0 ± 0.0 | 408.7 ± 76.8 |
| **Training time** | 7.6 min | 10.9 min | 23.9 min |
| **Length of the episode shown** | 500 steps | 500 steps | 500 steps |
| **Full videos (mp4)** | [1](videos/gamma0.99/A2C-CartPole-v1-episode-0.mp4) · [2](videos/gamma0.99/A2C-CartPole-v1-episode-1.mp4) · [3](videos/gamma0.99/A2C-CartPole-v1-episode-2.mp4) | [1](videos/gamma0.99/PPO-CartPole-v1-episode-0.mp4) · [2](videos/gamma0.99/PPO-CartPole-v1-episode-1.mp4) · [3](videos/gamma0.99/PPO-CartPole-v1-episode-2.mp4) | [1](videos/gamma0.99/SAC-CartPole-v1-episode-0.mp4) · [2](videos/gamma0.99/SAC-CartPole-v1-episode-1.mp4) · [3](videos/gamma0.99/SAC-CartPole-v1-episode-2.mp4) |

### Acrobot-v1, γ = 0.99
|  | A2C | PPO | SAC |
|---|:---:|:---:|:---:|
| **Video (episode 1)** | ![A2C on Acrobot-v1](videos/gifs/A2C-Acrobot-v1-g0.99.gif) | ![PPO on Acrobot-v1](videos/gifs/PPO-Acrobot-v1-g0.99.gif) | ![SAC on Acrobot-v1](videos/gifs/SAC-Acrobot-v1-g0.99.gif) |
| **γ** | 0.99 | 0.99 | 0.99 |
| **Learning rate** | 1e-3 | 1e-3 | 1e-4 |
| **α (entropy)** | – | – | 0.05 |
| **Training score** | −499.2 | −87.6 | −500.0 |
| **Test return** | **−500.0** | **−85.5** | **−500.0** |
| **Test duration (steps)** | 500.0 ± 0.0 | 86.5 ± 17.0 | 500.0 ± 0.0 |
| **Training time** | 7.8 min | 11.2 min | 23.9 min |
| **Length of the episode shown** | 500 steps | 72 steps | 500 steps |
| **Full videos (mp4)** | [1](videos/gamma0.99/A2C-Acrobot-v1-episode-0.mp4) · [2](videos/gamma0.99/A2C-Acrobot-v1-episode-1.mp4) · [3](videos/gamma0.99/A2C-Acrobot-v1-episode-2.mp4) | [1](videos/gamma0.99/PPO-Acrobot-v1-episode-0.mp4) · [2](videos/gamma0.99/PPO-Acrobot-v1-episode-1.mp4) · [3](videos/gamma0.99/PPO-Acrobot-v1-episode-2.mp4) | [1](videos/gamma0.99/SAC-Acrobot-v1-episode-0.mp4) · [2](videos/gamma0.99/SAC-Acrobot-v1-episode-1.mp4) · [3](videos/gamma0.99/SAC-Acrobot-v1-episode-2.mp4) |

![Acrobot test durations with gamma 0.99](results/extra_gamma/test_compare_Acrobot-v1.png)

A2C and SAC overlap at 500 steps in this figure.

## Tuning results
Training score for every γ × learning rate combination (A2C and PPO):

![Tuning heatmaps](results/figures/tuning_heatmaps.png)

## Structure
```
configs/config.py        hyperparameters + tuning grid
src/envs.py              make envs, RecordVideo wrapper
src/networks.py          actor / critic networks
src/buffers.py           rollout buffer (A2C/PPO), replay buffer (SAC)
src/agents/              a2c.py, ppo.py, sac.py
src/utils.py             seeding, device, save/load
scripts/train.py         train one run (logs to W&B)
scripts/sweep.py         grid search gamma x lr
scripts/alpha_sweep.py   SAC alpha study at a fixed gamma and lr
scripts/extra_gamma.py   gamma = 0.99 experiment
scripts/test.py          100 test episodes + duration plots
scripts/plots.py         report figures
scripts/record.py        record videos of a trained agent
notebooks/               notebook that runs everything (Colab or local)
models/ videos/ results/ outputs (model files are not in git)
report/                  placeholder (the report is the W&B link above)
```

## Setup
```
pip install -r requirements.txt
wandb login
```

## Usage
```
python -m scripts.sweep --algos A2C PPO
python -m scripts.alpha_sweep --env CartPole-v1 --gamma 0.9 --lr 1e-5 --alphas 0.05 0.1 0.2 0.5
python -m scripts.test
python -m scripts.extra_gamma --algo PPO --env CartPole-v1
python -m scripts.extra_gamma --test
python -m scripts.plots
```
Add `--no_wandb` to any of these except `scripts.plots` to run without W&B.
