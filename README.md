# PI-HLSAC：PINN-Driven RL for Load Frequency Control

This repository contains the official implementation of **PI-HLSAC** (Physics-Informed Hierarchical LSTM Attention Soft Actor–Critic), a safety-aware deep reinforcement learning framework for transient stability control in multi‑machine power systems. The method integrates a Swing‑Equation Physics‑Informed Neural Network (PINN) as a safety critic into the Hierarchical LSTM Attention SAC algorithm. The code also includes baseline implementations of SAC, PPO, and DDPG using Stable‑Baselines3 for comparison.

## Key Features

- **Physics‑Informed Safety Network**: A PINN trained on the swing equation predicts a safety margin for each state–action pair. The safety margin is used to guide exploration and to augment the reward signal.
- **Hierarchical LSTM with Multi‑Head Attention**: Encodes heterogeneous physical signals (frequencies, angles, voltages, power flows) into a compact latent representation.
- **Layered Safety Constraints (LASBF)**: Implements immediate safety bounds (action limits and ramp‑rate limits) directly in the environment.
- **Dynamic Safety Threshold**: The safety threshold can be adapted during training to balance performance and safety.
- **Extensible Framework**: All algorithms (PI‑HLSAC, SAC, PPO, DDPG) share the same environment wrapper and evaluation pipelines.

## Algorithm Overview

PI‑HLSAC consists of three main components:

1. **Swing‑Equation PINN**  
   - Input: current state `s` and action `a`.  
   - Output: safety margin `σ(s,a) ∈ [-1,1]`.  
   - Training: minimises a combined loss of supervised safety labels, physics‑based frequency prediction, consistency on the decision boundary, and a Lipschitz gradient penalty.

2. **Hierarchical LSTM Attention Encoder**  
   - Separately encodes frequency, angle, power, and voltage sequences.  
   - A multi‑head attention layer fuses the encoded features into a high‑level state representation.

3. **Soft Actor–Critic (SAC)**  
   - Stochastic policy with automatic entropy tuning.  
   - The safety margin from the PINN provides an additional penalty (`σ < threshold`) or bonus (`σ > threshold`) in the reward, guiding the agent toward safer actions.

## Environment

The environment is built on `andes` (a Python‑based power system simulation tool) and models an IEEE 14‑bus system with:
- 4 synchronous generators (GENROU models)
- 1 grid‑following VSG (REGCV2)
- 1 grid‑forming converter (REGF2)
- Load disturbances and line trips as random events

The observation space (30‑dimensional) includes frequencies, COI angle, relative angles, electromagnetic powers, load voltages, and accumulated energy imbalance. The action space is 5‑dimensional (mechanical power adjustments for the 4 synchronous generators and the VSG).

## Requirements

- Python 3.8+
- PyTorch 1.9+
- Stable‑Baselines3 2.0+
- ANDES (andes‑py)
- Gymnasium, NumPy, Pandas, Matplotlib

Install dependencies:

```bash
pip install torch gymnasium stable-baselines3 andes pandas numpy matplotlib scipy
```

## Usage
### Repository Structure

```bash
├── algo_PIHLSAC.py         # Main training/testing script (PI-HLSAC + SB3 baselines)
├── env_andes.py           # Custom Gym environment based on ANDES
├── ieee14_andes1.xlsx        # ANDES case file 
├── train/                    # Created during training 
└── test/                     # Created during testing
```

### Train all algorithms 
 --python algo_PIHLSAC.py train

### Test trained models 
 --python algo_PIHLSAC.py test

## License

No license. All rights reserved. The code is provided for viewing purposes only and may not be reused without permission.

## Acknowledgments
ANDES (https://github.com/cuihantao/andes) for the power system simulation engine.
Stable‑Baselines3 (https://github.com/DLR-RM/stable-baselines3) for the RL baseline implementations.
