# Reinforcement Learning for Energy-Efficient Ground Station Selection in LEO Satellite Communication

## 1. Overview

This project applies reinforcement learning (DQN) to the ground station selection problem in LEO satellite communication systems.

The objective is to design a decision-making framework that considers multiple operational factors such as data freshness (Age of Information, AoI), queue dynamics, and energy consumption under real-world constraints.

This work was conducted as a first-author research project and presented at the KICS Winter Conference.


## 2. Problem Formulation

The problem is modeled as a sequential decision-making task:

- At each timestep (1-minute resolution), the satellite selects a ground station or takes no action.
- Only one ground station can be selected per timestep.
- The environment includes:
  - Satellite-to-ground visibility constraints
  - Distance-based transmission cost (energy consumption)
  - Limited queue capacity (satellite and ground stations)

### Objective

Rather than optimizing a single metric, the goal is to learn a policy that balances multiple competing objectives:

- Data freshness (AoI)
- Queue utilization and imbalance
- Energy efficiency

This reflects real-world trade-offs in satellite communication systems.


## 3. Environment Design

A custom OpenAI Gym environment (`OCO2Env`) was implemented to simulate realistic satellite communication.

Key features:

- 1-minute timestep simulation with daily episodes (1440 steps per episode)
- Orbital positions and visibility precomputed over 16 days, corresponding to the satellite’s revisit cycle
- Real satellite orbit modeled using TLE data (OCO-2)
- 10 ground stations based on NASA NSN coordinates
- Visibility (Line-of-Sight) computed dynamically
- Distance-based energy consumption modeling (Friis equation)
- Queue and AoI dynamics for both satellite and ground stations

Additionally, future visibility information is optionally included as a precomputed feature based on orbital dynamics to support learning in a highly dynamic environment.


## 4. RL Formulation

### State
- AoI (satellite and ground stations)
- Queue sizes
- Visibility map
- Distance to each ground station
- Energy level
- (Optional) future visibility based on orbital prediction

### Action
- Select one ground station (or no action)
- In training, discrete action indices are mapped to single-station transmission decisions

### Reward

A composite reward function was designed to reflect multiple operational objectives:

- Encourage lower AoI (fresher data)
- Penalize queue imbalance and overflow
- Penalize excessive energy consumption
- Penalize invalid or inefficient actions

The agent learns to balance these objectives through reward shaping rather than optimizing each metric independently.


## 5. Model

An advanced DQN-based agent was implemented:

- Deep Q-Network (MLP)
- Target network for training stability
- Epsilon-greedy exploration
- Prioritized Experience Replay (PER)
- N-step learning

This architecture is designed to stabilize learning and handle complex state dynamics.


## 6. Baseline Policies

For comparison, two baseline policies were implemented:

- Random Policy: randomly selects a visible ground station
- Heuristic Policy: selects the nearest visible ground station

These provide reference strategies for analyzing the behavior of the RL agent.


## 7. Training Outcome

Through training, the DQN agent was able to learn stable policies that maximize the designed reward signal.

While explicit quantitative improvements (e.g., AoI reduction or queue imbalance metrics) were not fully measured, the results confirm that:

- Reinforcement learning can be applied to this problem formulation
- The agent can learn decision policies under complex system constraints
- Multi-objective trade-offs can be incorporated via reward design

This demonstrates the feasibility of applying RL to ground station selection problems.


## 8. How to Run

```bash
pip install -r requirements.txt
python main_all.py