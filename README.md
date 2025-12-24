### `README.md`
```markdown
# AI-Powered Ambulance Dispatch System

An intelligent emergency medical service dispatch system using machine learning and reinforcement learning to optimize ambulance routing and resource allocation.

## Features

- **Severity Classification**: ML-based emergency triage
- **Traffic Prediction**: LSTM-based travel time estimation
- **Intelligent Dispatch**: RL agents (DQN/PPO) for optimal ambulance selection
- **Dynamic Routing**: Real-time route optimization
- **Hospital Selection**: Smart destination assignment based on capacity and specialties

## Installation

### Prerequisites
- Python 3.9+
- CUDA 11.8+ (for GPU training)
- Docker (optional)

### Setup

```bash
# Clone repository
git clone https://github.com/chim-2025/AI-ambulance-dispatch-system.git
cd AI-ambulance-dispatch-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Docker Setup

```bash
docker-compose up -d
```

## Quick Start

### 1. Generate Synthetic Data
```bash
python data/synthetic/generate_synthetic_data.py
```

### 2. Train Severity Classifier
```bash
python training/train_severity_model.py --config config/model_config.yaml
```

### 3. Train RL Agent
```bash
python training/train_dqn_agent.py --episodes 1000
```

### 4. Run API Server
```bash
python api/app.py
```

## Project Structure

- `src/ml_models/`: Machine learning models (severity, traffic)
- `src/rl_agents/`: Reinforcement learning agents (DQN, PPO)
- `src/environment/`: Simulation environment
- `src/routing/`: Route optimization algorithms
- `training/`: Training scripts
- `api/`: REST API for deployment

## Usage Examples

### Train a Model
```python
from src.ml_models.severity_classifier import SeverityClassifier
from src.preprocessing.data_loader import load_emergency_data

# Load data
X_train, y_train = load_emergency_data('data/processed/training.csv')

# Train model
classifier = SeverityClassifier()
classifier.train(X_train, y_train)
classifier.save('models/saved_models/severity_model.pkl')
```

### Run RL Training
```python
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.rl_agents.ppo_agent import PPOAgent
from training.train_utils import train_agent

# Create environment and agent
env = AmbulanceDispatchEnvironment(num_ambulances=10)
agent = PPOAgent(state_dim=100, action_dim=10)

# Train
train_agent(env, agent, episodes=1000)
```

## Research Contributions

This project contributes to emergency medical services research through:

1. **Multi-objective RL formulation** for ambulance dispatch
2. **Fairness-aware routing** to ensure equitable service
3. **Real-time adaptability** with online learning
4. **Comprehensive benchmarking** against traditional methods

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ambulance_dispatch_2025,
  title={AI-Powered Ambulance Dispatch: A Deep Reinforcement Learning Approach},
  author={Chimenka Goodluck},
  journal={Still in Preparation},
  year={2025}
}
```

## License

MIT License - see LICENSE file for details

## Contact

Chimenka Goodluck - chimenkagoodluck@gmail.com
Project Link: https://github.com/chim-2025/AI-ambulance-dispatch-system
```