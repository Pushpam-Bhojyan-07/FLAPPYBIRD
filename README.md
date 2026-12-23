# Flappy Bird AI using Deep Q-Network (DQN)

## Overview
This project implements a Reinforcement Learning agent that learns to play Flappy Bird using Deep Q-Network (DQN).

The agent learns through trial and error by interacting with the game environment, receiving rewards, and improving its action-selection strategy.

## Technologies Used
- Python
- PyTorch
- Gymnasium
- Flappy Bird Gymnasium
- Reinforcement Learning
- Deep Q-Learning

## Project Structure

```text
FLAPPYBIRD/
├── agent.py
├── dqn.py
├── experience_replay.py
├── game.py
├── parameters.yaml
├── README.md
└── .gitignore
```

## Key Concepts Implemented
- Deep Q-Network (DQN)
- Experience Replay
- Target Network
- Epsilon-Greedy Exploration
- Bellman Equation
- Mini-batch Training
- Adam Optimizer

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd FLAPPYBIRD
```

### 2. Install dependencies

```bash
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```

### 3. Train the agent

```bash
python agent.py default --train
```

Replace `default` with the configuration name defined in `parameters.yaml`.

### 4. Test the trained agent

```bash
python agent.py default
```

## Training
The agent learns through repeated interactions with the Flappy Bird environment. Its best-performing model is saved in the `runs/` directory.

## Author
Your Name