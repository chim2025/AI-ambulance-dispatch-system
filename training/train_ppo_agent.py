# ============================================================
# FILE: training/train_ppo_agent.py
# ============================================================

import sys
import argparse
import yaml
import numpy as np
import torch
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl_agents.ppo_agent import PPOAgent
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.environment.city_graph import create_city_graph
from src.utils.logger import setup_logger
from src.utils.metrics import MetricsTracker
from src.utils.visualization import plot_training_metrics

logger = logging.getLogger(__name__)


def train_ppo(config_path='config/training_config.yaml'):
    """Train PPO agent for ambulance dispatch"""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    ppo_config = config['ppo']
    training_config = config['training']
    
    # Setup logging
    setup_logger('logs/training_ppo.log')
    logger.info("Starting PPO training...")
    
    # Create environment
    city_graph = create_city_graph()
    env = AmbulanceDispatchEnvironment(city_graph)
    
    # Create agent
    state_dim = ppo_config['state_dim']
    action_dim = ppo_config['action_dim']
    agent = PPOAgent(state_dim, action_dim, ppo_config)
    
    # Metrics tracker
    metrics = MetricsTracker()
    
    # Training loop
    episodes = training_config['episodes']
    eval_freq = training_config['eval_frequency']
    save_freq = training_config['save_frequency']
    
    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        # Generate initial emergencies
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            # Periodic emergency generation
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            # Select action
            action, log_prob, value = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            agent.store_transition(state, action, log_prob, reward, value, done)
            
            episode_reward += reward
            state = next_state
        
        # Update policy
        loss = agent.update()
        
        # Log metrics
        env_stats = env.get_statistics()
        metrics.add_episode_metrics(
            episode=episode,
            reward=episode_reward,
            loss=loss if loss is not None else 0,
            epsilon=0,  # PPO doesn't use epsilon
            avg_response_time=env_stats['avg_response_time'],
            completed_dispatches=env_stats['completed_dispatches']
        )
        
        # Periodic logging
        if episode % 10 == 0:
            logger.info(
                f"Episode {episode}/{episodes} | "
                f"Reward: {episode_reward:.2f} | "
                f"Avg Response Time: {env_stats['avg_response_time']:.2f}s | "
                f"Loss: {loss if loss else 0:.4f}"
            )
        
        # Evaluation
        if episode % eval_freq == 0 and episode > 0:
            eval_reward, eval_response_time = evaluate_agent(agent, env, num_episodes=5)
            metrics.add_eval_metrics(episode, eval_reward, eval_response_time)
            logger.info(f"Evaluation | Reward: {eval_reward:.2f} | Response Time: {eval_response_time:.2f}s")
        
        # Save checkpoint
        if episode % save_freq == 0 and episode > 0:
            agent.save(f'models/checkpoints/ppo_episode_{episode}.pth')
    
    # Save final model
    agent.save('models/saved_models/ppo_final.pth')
    
    # Plot and save metrics
    plot_training_metrics(metrics, 'logs/ppo_training_metrics.png')
    metrics.save('logs/ppo_metrics.json')
    
    logger.info("Training completed!")


def evaluate_agent(agent, env, num_episodes=5):
    """Evaluate agent performance"""
    total_reward = 0
    total_response_time = 0
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            action, _, _ = agent.select_action(state)
            state, reward, done, info = env.step(action)
            episode_reward += reward
        
        stats = env.get_statistics()
        total_reward += episode_reward
        total_response_time += stats['avg_response_time']
    
    return total_reward / num_episodes, total_response_time / num_episodes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train PPO agent')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    train_ppo(args.config)
