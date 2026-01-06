# ============================================================
# FILE: src/__init__.py
# ============================================================

"""
AI-Powered Ambulance Dispatch System

A comprehensive system using machine learning and reinforcement learning
for intelligent emergency medical service dispatch and routing.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import key classes for easier access
from src.ml_models.severity_classifier import SeverityClassifier
from src.ml_models.traffic_predictor import TrafficPredictor
from src.rl_agents.dqn_agent import DQNAgent
from src.rl_agents.ppo_agent import PPOAgent
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.routing.route_optimizer import RouteOptimizer

__all__ = [
    'SeverityClassifier',
    'TrafficPredictor',
    'DQNAgent',
    'PPOAgent',
    'AmbulanceDispatchEnvironment',
    'RouteOptimizer'
]

