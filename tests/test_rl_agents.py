# ============================================================
# FILE: tests/test_rl_agents.py
# ============================================================

import pytest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl_agents.dqn_agent import DQNAgent
from src.rl_agents.ppo_agent import PPOAgent


def test_dqn_initialization():
    """Test DQN agent initialization"""
    agent = DQNAgent(state_dim=50, action_dim=10)
    
    assert agent.state_dim == 50
    assert agent.action_dim == 10
    assert agent.policy_net is not None
    assert agent.target_net is not None


def test_dqn_action_selection():
    """Test DQN action selection"""
    agent = DQNAgent(state_dim=50, action_dim=10)
    state = np.random.randn(50)
    
    # With exploration
    action = agent.select_action(state, explore=True)
    assert 0 <= action < 10
    
    # Without exploration
    action = agent.select_action(state, explore=False)
    assert 0 <= action < 10


def test_ppo_initialization():
    """Test PPO agent initialization"""
    agent = PPOAgent(state_dim=50, action_dim=10)
    
    assert agent.state_dim == 50
    assert agent.action_dim == 10
    assert agent.policy is not None


def test_ppo_action_selection():
    """Test PPO action selection"""
    agent = PPOAgent(state_dim=50, action_dim=10)
    state = np.random.randn(50)
    
    action, log_prob, value = agent.select_action(state)
    
    assert 0 <= action < 10
    assert log_prob is not None
    assert value is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

