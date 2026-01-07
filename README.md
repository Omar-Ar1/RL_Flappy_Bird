# Flappy Bird Reinforcement Learning Framework

![Project Banner](docs/images/banner.png)

A modular, best-practice implementation of Reinforcement Learning agents for the **Text-Flappy-Bird-Gym** environment. This project demonstrates the transition from research-oriented Jupyter Notebooks to a production-ready, configurable Python framework.

## 🚀 Key Features

- **Modular Agent Architecture**: Swap between different RL algorithms using a unified interface.
- **Classic RL Implementation**: Custom first-principles implementation of **Monte Carlo Control** and **SARSA(λ)** with eligibility traces.
- **YAML Configuration**: Hyperparameters and environment settings are fully decoupled from logic.
- **Rich Visualizations**: Automated generation of 3D value function surfaces and action map policies.
- **Clean Code Standards**: Production-grade project structure with type hints, docstrings, and standard CLI tools.

## 📁 Project Structure

```text
flappy_bird/
|-- config/               # Configuration YAML files
|-- docs/                 # Documentation and assets
|-- models/               # Saved agent checkpoints (PKL)
|-- results/              # Output plots and metrics
|-- src/                  # Core source code
|   |-- agents/           # RL Algorithm implementations
|   |-- utils/            # Shared utilities (visualization)
|   `-- environment.py    # Environment initialization logic
|-- train.py              # Main training entry point
|-- evaluate.py           # Model evaluation script
`-- requirements.txt      # Project dependencies
```

## 🧠 Training Insights (Visualizations)

The agent develops its "intuition" through thousands of interactions. Below are the visual representations of the learned value function and the resulting policy.

### 1. Value Function Surface V(s)
This 3D plot visualizes the expected long-term rewards (Value) for every state coordinate. A smoother surface indicate better convergence.
![Value Function](docs/images/mc_value_function.png)

### 2. Optimal Action Map
The action map shows the policy learned by the agent. It dictates whether the bird should **FLAP (1)** or **IDLE (0)** at any given point in the state space.
![Action Map](docs/images/mc_action_map.png)

### 3. Learning Curves
Tracking the total rewards and score over episodes confirms that the agent is successfully learning to navigate the pipes.
![Metrics](docs/images/mc_metrics.png)

## 🛠️ Installation & Usage

### Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Training an Agent
Run the training script with the default configuration (Monte Carlo):
```bash
python train.py --config config/default_config.yaml
```

### Evaluation
Evaluate a trained model's performance:
```bash
python evaluate.py --model models/agent.pkl
```

---

*This project was developed to showcase the intersection of Reinforcement Learning fundamentals and robust Software Engineering practices.*
