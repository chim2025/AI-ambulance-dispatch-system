# ============================================================
# FILE: tests/test_environment.py
# ============================================================

import pytest
import sys
from pathlib import Path
import networkx as nx

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.environment.city_graph import create_city_graph


def test_environment_initialization():
    """Test environment initialization"""
    graph = create_city_graph(num_nodes=25)
    env = AmbulanceDispatchEnvironment(graph, config={'num_ambulances': 5})
    
    assert len(env.ambulances) == 5
    assert env.current_time == 0
    assert len(env.active_emergencies) == 0


def test_environment_reset():
    """Test environment reset"""
    graph = create_city_graph(num_nodes=25)
    env = AmbulanceDispatchEnvironment(graph)
    
    # Generate some emergencies
    env.generate_emergency()
    env.generate_emergency()
    
    # Reset
    state = env.reset()
    
    assert len(env.active_emergencies) == 0
    assert env.current_time == 0
    assert len(state) > 0


def test_emergency_generation():
    """Test emergency generation"""
    graph = create_city_graph(num_nodes=25)
    env = AmbulanceDispatchEnvironment(graph)
    
    emergency = env.generate_emergency()
    
    assert 'location' in emergency
    assert 'severity' in emergency
    assert emergency['severity'] in [0, 1, 2, 3]


def test_environment_step():
    """Test environment step function"""
    graph = create_city_graph(num_nodes=25)
    env = AmbulanceDispatchEnvironment(graph, config={'num_ambulances': 5})
    
    # Generate emergency
    env.generate_emergency()
    
    # Take step
    state = env.get_state()
    next_state, reward, done, info = env.step(0)
    
    assert len(next_state) == len(state)
    assert isinstance(reward, (int, float))
    assert isinstance(done, bool)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

